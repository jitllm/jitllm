package engine

import (
	"slices"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// kvHalfRow is the floats one call of the binary16 conversion forms converts
// per row. The conversion is elementwise and its tail is staged, so it sets the
// call's width, not the answer; the value is this code's choice, unmeasured.
const kvHalfRow = 256

// partsPlan is what the instance's parts are placed from (nn.PartsPlan),
// each as the model states it: the head's and the samplers' graphs (graph.Head
// over the mix of the residual's streams where it holds several -- a
// prediction block's own mix where the instance runs one -- the norm, the
// projection and what follows it; a step's rows' at cpuRowsCap; a label
// pick's over the picked rows alone; the greedy token's and a top-k draw's),
// an embedding model's readout at the segment's rows, the entry of the
// prediction block a draft instance starts at, the input rows' (the token
// rows' and an embedding span's given rows', the streams they expand into
// among them), each rotary's table (a tower's grid table
// turns a picture's rows in one call) and a binary16 or quantized history's
// conversions (a binary16 history's halves in rows of kvHalfRow floats, a q8
// or block history's rows one a head width its layers hold).
func (s *Instance) partsPlan() *nn.PartsPlan {
	fg := s.m.FrontGraphs()
	p := &nn.PartsPlan{D: s.c.NEmbd, NVocab: s.c.NVocab, TopLog: model.MaxTopLogprobs,
		HeadNorm: fg.OutNorm != nil, HeadW: nn.PartWeights{Block: -1, Of: s.ws.tensors(-1, nil)},
		Planes: s.c.Streams(), InPlanes: s.inPlanes(fg.CpuEmbed)}
	part := func(g *graph.Graph, rows int) nn.PartPlan { return s.partPlan(g, rows, nil) }
	if s.inRun() {
		// A run's call reads its input rows and its rotary tables alone.
		for i := range p.Head {
			p.Head[i] = nn.PartPlan{Skip: true}
		}
		s.inputsPlan(p)
		return p
	}
	head, hidden, li := s.ownHead()
	if li >= 0 {
		p.HeadW = nn.PartWeights{Block: li, Of: &blockOver{block: s.ws.tensors(li, s.layer(li)), rest: s.ws.tensors(-1, nil)}}
	}
	p.Head[0] = part(head, 1)
	p.Head[1] = part(hidden, 1)
	p.Head[2] = part(hidden, cpuRowsCap)
	p.Head[3] = part(fg.PickHead, 1)
	for i, g := range []*graph.Graph{fg.CpuSample, fg.CpuWalk, fg.CpuRow, fg.CpuCut, fg.CpuWalkProb, fg.CpuCutProb,
		fg.CpuCutK, fg.CpuCutKProb} {
		p.Head[4+i] = part(g, 1)
	}
	p.Head[12] = nn.PartPlan{Skip: true}
	if fg.OutNorm != nil {
		p.Head[12] = part(fg.OutNorm, cpuRowsCap)
	}
	p.Head[13] = part(fg.CpuLogprobs, 1)
	p.Head[14] = part(fg.CpuMask, 1)
	p.Head[15] = nn.PartPlan{Skip: true}
	if fg.CpuDecide != nil {
		p.Head[15] = part(fg.CpuDecide, 1)
	}
	for i, g := range []*graph.Graph{fg.CpuCutTyp, fg.CpuCutTypProb, fg.CpuCutKTyp, fg.CpuCutKTypProb} {
		p.Head[16+i] = part(g, 1)
	}
	p.Head[20], p.Head[21] = part(fg.CpuMiro, 1), part(fg.CpuMiroV1, 1)
	p.Head[22], p.Infill = part(fg.CpuWalkInfill, 1), fg.Infill
	p.Head[23] = part(fg.CpuAdaptive, 1)
	p.Head[24] = part(fg.CpuStage, 1)
	p.Head[25] = part(fg.CpuLogprobsRow, 1)
	p.Head[26] = part(fg.CpuKeep, 1)

	if g := fg.Pool; g != nil {
		p.Pool, p.PoolPart, p.PoolW = true, part(g, s.maxSeq), nn.PartWeights{Block: -1, Of: s.ws.tensors(-1, nil)}
		p.PoolRows, p.PoolWidth, p.PoolRaw = s.maxSeq, s.poolWidth(), len(g.Out) > 1
		p.PoolNorm = slices.ContainsFunc(g.In, func(v graph.ValueID) bool { return g.Values[v].Name == "embed.norm" })
	}

	if i := s.lo - s.c.NLayer; i >= 0 && i < len(fg.MtpEntry) {
		g := fg.MtpEntry[i]
		p.Entry, p.EntryWidth = true, s.c.ResidW()
		p.EntryParts = [2]nn.PartPlan{part(g, 1), part(g, cpuRowsCap)}
		p.EntryW = nn.PartWeights{Block: s.lo, Of: s.ws.tensors(s.lo, s.layer(s.lo))}
	}

	s.inputsPlan(p)

	for f := nn.KVF16; int(f) < nn.KVFormats; f++ {
		narrow, widen, at := kvConvOps(f)
		widths := []int{kvHalfRow}
		if f.Quantized() {
			widths = nil
			for li := s.lo; li < s.hi; li++ {
				if hd := s.kvlAt(li).headDim; !slices.Contains(widths, hd) {
					widths = append(widths, hd)
				}
			}
		}
		for _, fw := range widths {
			c := nn.KVConvPlan{FW: fw, HW: kvRowWords(f, fw)}
			nb := graph.New()
			nb.Out(nb.Emit(narrow, []graph.ValueID{nb.In("kv.f", c.FW)},
				[]graph.Result{{Name: "kv.h", Width: c.HW, Elem: graph.ElemU32}}, nil, at, nil, nil)...)
			c.Narrow = part(nb.G, cpuRowsCap)
			wb := graph.New()
			h := wb.In("kv.h", c.HW)
			wb.G.Values[h].Elem = graph.ElemU32
			wb.Out(wb.Emit(widen, []graph.ValueID{h}, []graph.Result{{Name: "kv.f", Width: c.FW}}, nil, at, nil, nil)...)
			c.Widen = part(wb.G, cpuRowsCap)
			p.KV[f] = append(p.KV[f], c)
		}
	}
	p.KVFmt = s.kvl.fmt
	return p
}

// inputsPlan states p's input rows' parts and its rotary tables': the token
// rows' and an embedding span's given rows' (a run's rows are its entry's,
// copied in), and each rotary's table, one row's and a call's rows'.
func (s *Instance) inputsPlan(p *nn.PartsPlan) {
	fg := s.m.FrontGraphs()
	p.Inputs[0] = s.partPlan(fg.CpuEmbed, 1, nil)
	p.Inputs[1] = s.partPlan(fg.CpuEmbed, cpuRowsCap, nil)
	p.Inputs[2], p.Inputs[3] = nn.PartPlan{Skip: true}, nn.PartPlan{Skip: true}
	// A run's rows are its entry's: the model's given rows' graph (a
	// position row, per-layer inputs) is not theirs, and run over them it
	// wrote the model's rows in their place.
	given := fg.Given
	if s.inRun() {
		given = nil
	}
	if given != nil {
		p.Inputs[2] = s.partPlan(given, 1, nil)
		p.Inputs[3] = s.partPlan(given, cpuRowsCap, nil)
	}
	p.PleW = s.inputSideW()
	p.Given, p.WritesX = given != nil, given != nil && (len(given.Out) > 1 || p.PleW == 0)
	p.InputsW = nn.PartWeights{Block: cpuInputRows, Of: s.ws.tensors(cpuInputRows, nil)}

	tabs := s.tableGraphs()
	p.TableWidths = s.tabW[:]
	p.Tables = make([]nn.TablePlan, len(tabs))
	for i, g := range tabs {
		// The tables are the model's rotaries; a call whose blocks turn by
		// none composes none.
		if i < len(p.TableWidths) && p.TableWidths[i] == 0 {
			p.Tables[i] = nn.TablePlan{One: nn.PartPlan{Skip: true}, Many: nn.PartPlan{Skip: true}}
			continue
		}
		rows := cpuRowsCap
		if s.inRun() {
			rows = s.maxSeq
		}
		p.Tables[i] = nn.TablePlan{One: s.tablePlan(g, 1), Many: s.tablePlan(g, rows)}
	}
	p.TablePlanes = make([][]float32, len(tabs))
	for i := range tabs {
		p.TablePlanes[i] = s.tablePlanes(i)
	}
	p.TablesW = nn.PartWeights{Block: cpuTablesBlock, Of: s.ws.tensors(cpuTablesBlock, nil)}
}

// tablePlan is rotary table graph g as a part at rows rows, the most marks a
// sequence holds the instance's.
func (s *Instance) tablePlan(g *graph.Graph, rows int) nn.PartPlan {
	if g == nil {
		return nn.PartPlan{Skip: true}
	}
	return nn.PartPlan{Graph: g, Rows: rows, Seqs: 1, Marks: s.marksCap(), ActWindow: s.m.ActWindow}
}

// placeParts makes the instance's parts on the CPU device from partsPlan.
// Its parts over rows are placed with them the first time, and kept: their
// forms and scratch are the instance's for its life. Each run's call is
// placed its own input rows and rotary tables the same first time: the
// call's frame reads them (callParts).
func (s *Instance) placeParts() {
	p := s.partsPlan()
	first := s.ownsRuns() && len(s.rowParts) == 0
	if first {
		p.Rows = s.rowsPlans()
	}
	pl := s.places[routeLanes].(nn.PartsPlacer)
	pp := pl.PlaceParts(p)
	if first {
		for k := range s.rowParts {
			if k < len(pp.RowsErr) {
				s.rowParts[k].err = pp.RowsErr[k]
			}
		}
		for i := range s.encoders {
			if tr := s.encoders[i].run; tr != nil {
				tr.cpuRows = pp.Rows
				s.callParts(tr, pl)
			}
		}
	}
	s.kvConv, s.kvConvs = nil, [nn.KVFormats]nn.KVConvDevice{}
	if pp.Head == nil {
		return
	}
	s.heads, s.inputs, s.tables = pp.Head, pp.Inputs, pp.Tables
	if pp.Pool != nil {
		s.readout = pp.Pool
	}
	if pp.Entry != nil {
		s.entry = pp.Entry
	}
	s.kvConvs = pp.KVConv
	s.kvConv = pp.KVConv[s.kvl.fmt]
}

// callParts places run tr's call its own input rows and rotary tables on
// pl, planned in its frame (partsPlan): the frame reads them in place of
// the instance's.
func (s *Instance) callParts(tr *runState, pl nn.PartsPlacer) {
	if tr.frame.hi <= tr.frame.lo {
		return
	}
	s.enterCall(tr)
	p := s.partsPlan()
	s.leaveCall(tr)
	pp := pl.PlaceParts(p)
	tr.frame.inputs, tr.frame.tables = pp.Inputs, pp.Tables
}

// ownsRuns says the instance runs its model's runs (the encoders): the
// model's own configuration, not a run's.
func (s *Instance) ownsRuns() bool { return s.c == s.m.Cfg && len(s.m.Runs) > 0 }

// inPlanes is the residual planes input rows' graph g writes: its leading
// outputs a residual row wide, before any side rows, at most the residual's
// planes.
func (s *Instance) inPlanes(g *graph.Graph) int {
	if g == nil {
		return 1
	}
	n := 0
	for _, o := range g.Out[:min(len(g.Out), s.c.Streams())] {
		if g.Values[o].Width != s.c.NEmbd {
			break
		}
		n++
	}
	return max(n, 1)
}

// blockOver is a block's tensors over the model's: a part reading a
// prediction block's own mix of the streams and the model's head.
type blockOver struct {
	block, rest nn.Tensors
}

func (t *blockOver) Bytes(r jlm.Role) ([]byte, *nn.Packed, int) {
	if b, p, n := t.block.Bytes(r); b != nil || p != nil {
		return b, p, n
	}
	return t.rest.Bytes(r)
}

func (t *blockOver) Floats(r jlm.Role) []float32 {
	if v := t.block.Floats(r); len(v) != 0 {
		return v
	}
	return t.rest.Floats(r)
}
