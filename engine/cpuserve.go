package engine

import (
	"fmt"
	"runtime"
	"slices"
	"unsafe"

	"github.com/jitllm/jitllm/nn/history"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// The CPU is a device like a card: a block placed on it runs what the
// composer forms for it from the block's graph (Model.Composing), through
// the one keyed cache, on the instance's own buffers -- the residual, the
// block's weights and vectors by role, its rotary table and its history in
// the host's KV pages (history.Arena) -- each kernel mapped once for the model and
// called through the trampoline, the calls of a kernel over heads spread
// over the instance's pool. Every block step on the CPU is counted served or
// declined by name (CPUBlockSteps), as the tier counts a card's.

// cpuHeadRefused is the composer's decline of the head on the CPU as the
// step's error, as blockRefusal is a block's.
func cpuHeadRefused(why nn.Decline) error {
	return fmt.Errorf("model: the composer does not serve the head on the CPU: %s", nn.DeclineName(int(why)))
}

// cpuRowsCap is the rows the CPU's parts of several rows (the head, the
// inputs, the conversions) are composed for (cpudev.RowsCap); a block's form
// of several rows is cpudev.BlockRows wide.
const cpuRowsCap = cpudev.RowsCap

// CPUForm is how the composer forms this host's CPU device
// (composer.CPUForm).
func CPUForm() string {
	return composer.CPUForm(cpudev.Target(cpu.Probe().ISA(), 1), runtime.GOARCH == "arm64")
}

// rowsOf is rows [a, b) of a step's rows' tokens, nil for a step of none.
func rowsOf(tok []int32, a, b int) []int32 {
	if tok == nil {
		return nil
	}
	return tok[a:b]
}

// chunkRows is the sequences and positions of a chunk's n rows of slot
// from position p0, in the instance's own rows.
func (s *Instance) chunkRows(slot, p0, n int) (seq, pos []int) {
	if cap(s.promptPos) < n {
		s.promptSeq, s.promptPos = make([]int, n), make([]int, n)
	}
	seq, pos = s.promptSeq[:n], s.promptPos[:n]
	for i := range n {
		seq[i], pos[i] = slot, p0+i
	}
	return seq, pos
}

// addr is x's first element's address, nil for a nil slice.
func addr[T any](x []T) unsafe.Pointer { return unsafe.Pointer(unsafe.SliceData(x)) }

// unmapOwn lets the instance's execution on the CPU device go, as a card's
// session view goes (nn.Session): its own buffers and its row table's
// view held off the heap, its workers among what it made.
func (s *Instance) unmapOwn() {
	if d, ok := s.places[routeLanes].(nn.Session); ok {
		d.Detach()
	}
}

// placeLanes composes a new instance's blocks on the CPU: each block of the
// instance's range no device holds, once, at its placement (cpuCompose).
func (s *Instance) placeLanes() {
	// A run's blocks are past the text model's in the one block space.
	n := max(s.c.NLayer, s.hi, s.heldLo+len(s.layers))
	var planes [nn.MaxRopeTables][]float32
	for i := range len(s.tableGraphs()) {
		planes[i] = s.tablePlanes(i)
	}
	s.lease = blockLease{m: s.m, fr: s.fr, mu: &s.bind, hold: &s.expHold, res: s.res, hot: s.hot, layers: s.layers,
		lo: s.heldLo, trace: &s.opt.tracer, cut: &s.cutPlans}
	s.places[routeLanes].(nn.LanePlacer).PlaceLanes(n, &s.lease, planes, s.c.NExpert, s.prof)
	s.bindLanes(s.Session)
	for i := range s.encoders {
		if tr := s.encoders[i].run; tr != nil {
			s.bindLanes(tr.sess)
		}
	}
	switch {
	case s.prepLater:
	case !s.listed(routeLanes):
		// A CPU the caller did not list runs only what no device takes:
		// that is prepared once the devices have made their offers.
		s.markUnprepped()
		// Taken once: an instance made from this one's settings places its
		// parts itself.
		if s.opt.partsBeside {
			s.opt.partsBeside = false
			if f, ok := s.places[routeLanes].(nn.PartsAheadFormer); ok {
				s.partsWait = f.FormPartsAhead(s.partsPlan())
				return
			}
		}
	default:
		// The parts' forms compose beside the blocks': neither reads the
		// other's.
		wait := func() {}
		if f, ok := s.places[routeLanes].(nn.PartsAheadFormer); ok {
			wait = f.FormPartsAhead(s.partsPlan())
		}
		s.prepFrames()
		wait()
	}
	s.placeParts()
}

// markUnprepped records every block prepFrames would have prepared as not
// prepared yet (prepLeft).
func (s *Instance) markUnprepped() {
	n := max(s.c.NLayer, s.hi, s.heldLo+len(s.layers))
	if len(s.unprepped) < n {
		s.unprepped = make([]bool, n)
	}
	for _, rr := range s.placedRanges() {
		for li := rr[0]; li < min(rr[1], n); li++ {
			if r := s.slotAt(li); r != slotNone && s.fromFrames[r] {
				s.unprepped[li] = true
			}
		}
	}
}

// placedRanges is the blocks the instance places: its call's, then each
// of its runs'.
func (s *Instance) placedRanges() [][2]int {
	return append([][2]int{{s.lo, s.hi}}, s.runSpans...)
}

// prepLeft prepares, on its route's device, each block markUnprepped left
// that is still there.
func (s *Instance) prepLeft() {
	var lis [len(s.places)][]int
	for li, u := range s.unprepped {
		if !u {
			continue
		}
		s.unprepped[li] = false
		if r := s.slotAt(li); r != slotNone && s.fromFrames[r] {
			lis[r] = append(lis[r], li)
		}
	}
	for r := range lis {
		s.prepOn(r, lis[r])
	}
}

// prepFrames prepares each block on its route's device where that device runs
// it from the frames; one with a copy of its own took it at its offer. A
// device that keeps a block's code (nn.CodeKeeper) composes every block of
// the range, wherever it runs, so a block moving there composes nothing.
func (s *Instance) prepFrames() {
	n := max(s.c.NLayer, s.hi, s.heldLo+len(s.layers))
	var lis [len(s.places)][]int
	for _, rr := range s.placedRanges() {
		for li := rr[0]; li < min(rr[1], n); li++ {
			r := s.slotAt(li)
			if r == slotNone {
				continue
			}
			for q := range s.places {
				if q == int(r) && s.fromFrames[q] || q != int(r) && s.keepsAll(q) {
					lis[q] = append(lis[q], li)
				}
			}
		}
	}
	for r := range lis {
		s.prepOn(r, lis[r])
	}
}

// keepsAll says route r's device composes every block of the range: it runs
// blocks from the frames, keeps their code (nn.CodeKeeper) and is listed.
func (s *Instance) keepsAll(r int) bool {
	_, keeps := s.places[r].(nn.CodeKeeper)
	return keeps && s.fromFrames[r] && s.listed(r)
}

// prepOn prepares blocks lis on route r's device: in one call where the
// device composes several blocks at once (nn.BlockSetPlacer), one by one
// where it does not.
func (s *Instance) prepOn(r int, lis []int) {
	if len(lis) == 0 {
		return
	}
	// A run's blocks are prepared in its call: their plans read its frame
	// and its history's layout.
	own := lis
	for i := range s.encoders {
		tr := s.encoders[i].run
		if tr == nil || tr.frame == s.callFrame {
			continue
		}
		var in []int
		own, in = splitIn(own, tr.frame.lo, tr.frame.hi)
		if len(in) > 0 {
			s.enterCall(tr)
			s.prepHere(r, in)
			s.leaveCall(tr)
		}
	}
	s.prepHere(r, own)
}

// splitIn is lis outside [lo, hi), then those inside it.
func splitIn(lis []int, lo, hi int) (out, in []int) {
	for _, li := range lis {
		if li >= lo && li < hi {
			in = append(in, li)
		} else {
			out = append(out, li)
		}
	}
	return out, in
}

// prepHere is prepOn in the call the instance runs.
func (s *Instance) prepHere(r int, lis []int) {
	if len(lis) == 0 {
		return
	}
	d, ok := s.places[r].(nn.BlockSetPlacer)
	if !ok {
		for _, li := range lis {
			s.places[r].PrepLayer(li, s.planFor(li), nil)
		}
		return
	}
	ps := make([]*nn.LayerPlan, len(lis))
	for i, li := range lis {
		ps[i] = s.planFor(li)
	}
	d.PrepLayers(lis, ps)
}

// sideAtBinding moves the offset of every slice of gr's side input (its
// input past its residual streams) into the input's binding: where each
// slice reads from one offset, the slices read from 0 and the offset is
// returned for the call to bind the input at. A graph whose slices of the
// side differ, or that reads it otherwise, keeps its offsets (0).
func sideAtBinding(gr *graph.Graph) int {
	if len(gr.In) != len(gr.Out)+1 {
		return 0
	}
	side := gr.In[len(gr.Out)]
	off := -1
	for _, o := range gr.Ops {
		if !slices.Contains(o.In, side) {
			continue
		}
		if o.Kind != graph.OpSlice || o.Attr.HeadDim != 0 || off >= 0 && o.Attr.Offset != off {
			return 0
		}
		off = o.Attr.Offset
	}
	if off <= 0 {
		return 0
	}
	gr.Ops = slices.Clone(gr.Ops)
	for i := range gr.Ops {
		if slices.Contains(gr.Ops[i].In, side) {
			gr.Ops[i].Attr.Offset = 0
		}
	}
	return off
}

// blockSpec is what block li is composed from (nn.BlockSpec): the graph its
// front end states, the formats its weights are read in, their strides, the
// step's history geometry and the instance's rotaries -- or what keeps the
// block off the composer's CPU path before it is asked (cpuWhy).
func (s *Instance) blockSpec(li int) nn.BlockSpec {
	return s.specOf(li, s.m.Composing().BlockGraph(li))
}

// specOf is blockSpec over g: block li's graph, or a half of it cut at its
// routed experts (cutBlock).
func (s *Instance) specOf(li int, g *graph.Graph) nn.BlockSpec {
	p := nn.BlockSpec{Rec: s.c.LayerKind(li).Recurrent()}
	// The history's pool, which a card's pages hold too whether or not the
	// CPU device composes the block.
	p.F32 = s.kvl.fmt != nn.KVF16
	if s.kvl.fmt.Quantized() {
		p.KVRow, p.KVBlock = s.kvlAt(li).headDim, s.kvl.fmt.Block()
	}
	p.KVBF16 = s.kvl.fmt == nn.KVBF16
	p.Why, p.Err = s.blockErr(li)
	if p.Why != nn.DeclineServes {
		return p
	}
	gr := *g
	gr.Block = 0
	p.Source, p.Graph, p.SideOff = g, &gr, sideAtBinding(&gr)
	formats := map[jlm.Role]jlm.Type{}
	f := s.m.Composing()
	if li >= s.m.RunBase() {
		formats = s.m.RunFormats(g)
	}
	for _, o := range g.Ops {
		if li >= s.m.RunBase() {
			break
		}
		for _, w := range o.Weight {
			if e, ok := f.Find(w.Role, jlm.DenseBlock, -1); ok && s.m.Container.RowTable(e) {
				formats[w.Role] = e.Type
				// A table with no row size has no view, which the device
				// names when its form binds it.
				if rb, err := jlm.RowBytes(e); err == nil && !slices.ContainsFunc(p.Tables, func(t nn.RowTable) bool { return t.Entry == e }) {
					p.Tables = append(p.Tables, nn.RowTable{Entry: e, RowBytes: int(rb)})
				}
			} else if e, ok := f.Find(w.Role, int32(s.m.Container.PageOf(li)), -1); ok {
				formats[w.Role] = e.Type
				// A table the block lays out as float32 at load is read so.
				if t := s.ws.matrix(li, s.layer(li), w.Role); w.Rows > 0 && t != nil && t.E == nil && t.Typ == quant.F32 {
					formats[w.Role] = jlm.TypeF32
				}
			} else if w.Rows == 0 {
				// A vector a restatement adds is held as every vector is.
				formats[w.Role] = jlm.TypeF32
			}
		}
	}
	pg := &s.kv.layers[s.histSrc(li)]
	page := max(pg.p, 1)
	p.Formats, p.Strides = formats, s.m.CpuStrides(s.fr, li, g)
	p.Page, p.Keys, p.ActWindow, p.Seqs = page, max(pg.arenaSlots(), 1)*page, s.m.ActWindow, 1
	p.ValuesInKeys = pg.latent
	p.Hists = s.m.Composing().BlockGraph(s.histSrc(li)).KeptHistories()
	p.Bound = s.boundHistories(li)
	// A block turns by the rotary its rope ops state, of the
	// instance's (rotaries): each its own table, bound by instance.
	p.Rotaries = s.rotaries()
	// A non-causal model's recurrent block reads both ways too: its
	// convolution is centred over the whole run.
	k := s.c.LayerKind(li)
	p.Bidir = k.Attends() && !s.m.Composing().BlockGraph(li).AttendNoRuns() || k.Recurrent() && s.c.NonCausal
	if k.Recurrent() && s.c.NonCausal {
		p.Run = s.maxSeq
	}
	p.Windowed = g.ReadsRowWindows()
	return p
}

// arena is the table of the layer's arena, nil for a layer with none (or no
// layer).
// kvAddrs is where history pg's keys and values are read, nil for none.
func kvAddrs(pg *kvPages) (keys, values unsafe.Pointer) {
	if t := pg.arena(); t != nil {
		return addr(t.Arena().Keys()), addr(t.Arena().Values())
	}
	return nil, nil
}

func (s *kvPages) arena() *history.Table {
	if s == nil || s.mem == nil {
		return nil
	}
	return s.mem.Table()
}

// arenaSlots is how many pages the layer's arena holds, 0 for none.
func (s *kvPages) arenaSlots() int {
	if t := s.arena(); t != nil {
		return t.Slots()
	}
	return 0
}

// blockErr is what keeps block li off the composer's CPU path before it is
// asked, as the model and its history state it, nil where nothing does: no
// graph, an input the device is handed none of, a bank with no expert pages
// (the forms read a bank as one view of its experts in the frames' expert
// pages, jlm.Frames.BankView), a recurrent block with no state -- each the
// instance's statement broken, named -- or a paged history with no arena,
// one with no room for its pages (DeclineNoRoom).
func (s *Instance) blockErr(li int) (nn.Decline, error) {
	c := s.c
	g := s.m.Composing().BlockGraph(li)
	// A block sharing another's history reads its source's pages.
	pg := &s.kv.layers[s.histSrc(li)]
	l := &s.m.Layers[li]
	switch {
	case g == nil:
		return nn.DeclineNotFormed, fmt.Errorf("block %d: the front end states no graph for it", li)
	case len(g.Out) != c.Streams() || len(g.In) > len(g.Out)+1 || len(g.In) > len(g.Out) && c.SideWidth() == 0:
		return nn.DeclineNotFormed, fmt.Errorf("block %d: its graph reads %d inputs and writes %d streams, the model %d streams and a side input %d wide",
			li, len(g.In), len(g.Out), c.Streams(), c.SideWidth())
	case c.MoEAt(li) && (s.m.Container == nil ||
		!s.places[routeLanes].(nn.BankViewer).BankViews(li, len(s.m.Layers), [3]*jlm.Entry{l.Gate.E, l.Up.E, l.Down.E}) || l.Up.E == nil || l.Down.E == nil):
		return nn.DeclineNotFormed, fmt.Errorf("block %d: its expert banks have no view in the frames' expert pages", li)
	case c.LayerKind(li).Recurrent() && !s.keepsRec(li) && keepsState(g):
		return nn.DeclineNotFormed, fmt.Errorf("block %d: a recurrent block whose state the instance keeps none of", li)
	case pg.p > 0 && pg.arena() == nil:
		// A paged history with no arena is one with no room for its pages.
		return nn.DeclineNoRoom, nil
	}
	if li < len(s.histMore) {
		for _, r := range s.histMore[li] {
			if r.Hist != 0 {
				continue
			}
			// A form reads every history of rows it binds at its own
			// history's page and capacity.
			if o := &s.kv.layers[r.Block]; o.p != pg.p || o.arenaSlots() != pg.arenaSlots() {
				return nn.DeclineNotFormed, fmt.Errorf("block %d reads block %d's history of %d positions a page in %d, beside its history's %d in %d",
					li, r.Block, o.p, o.arenaSlots(), pg.p, pg.arenaSlots())
			}
		}
	}
	return nn.DeclineServes, nil
}

// boundHistories is every other block's history block li reads past its
// history block's (Instance.histMore), each as its block keeps it.
func (s *Instance) boundHistories(li int) []graph.KeptHistory {
	if li < 0 || li >= len(s.histMore) || len(s.histMore[li]) == 0 {
		return nil
	}
	out := make([]graph.KeptHistory, 0, len(s.histMore[li]))
	for _, r := range s.histMore[li] {
		k := graph.KeptHistory{Hist: r.Hist, Width: s.c.KVRowAt(r.Block)}
		if r.Hist > 0 {
			for _, h := range s.m.Composing().BlockGraph(r.Block).KeptHistories() {
				if h.Hist == r.Hist {
					k = h
				}
			}
		}
		out = append(out, k)
	}
	return out
}

// keepsState says g keeps a recurrent state.
func keepsState(g *graph.Graph) bool {
	conv, state := g.RecurrentState()
	return conv > 0 || state > 0
}
