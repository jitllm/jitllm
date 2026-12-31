package convert

import (
	"fmt"
	"slices"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// stated is the container's source with the conversion's staging written
// into it: the ONE place the blocks and programs a picture, a clip or a
// denoiser runs join the token blocks' one block space. Each staged run's
// blocks follow the token blocks with a record of their own (jlm.Geom), their
// pages after the token blocks' pages and their tensors under the block
// roles; its programs go in the front table, each beginning with the op
// that states its input and ending with the op that states where its rows go.
// The staged source is left as it was, so stating it twice states the same.
func (s *source) stated() (*jlm.Source, error) {
	if s.Config == nil {
		return s.Source, nil
	}
	out, err := oneBlockSpace(s.Source, stagedRuns(s.front))
	if err != nil {
		return nil, fmt.Errorf("convert: %w", err)
	}
	return out, nil
}

// stagedRuns is the staged runs in the order their blocks follow the token
// blocks, each beginning where the one before it ended.
func stagedRuns(v *vision) []blockRun {
	if v == nil {
		return nil
	}
	var out []blockRun
	at := uint32(0)
	add := func(b blockRun, blocks, embd, ffn, outw uint32, st *inputStatement) {
		b.Stated = st
		b.First, b.Blocks, b.NEmbd, b.NFFN, b.Out = at, blocks, embd, ffn, outw
		out = append(out, b)
		at += blocks
	}
	if v.NLayer > 0 || v.Statement != nil {
		add(v.Blocks, v.NLayer, v.NEmbd, v.NFFN, v.ProjDim, v.Statement)
	}
	if a := v.Audio; a != nil {
		add(blockRun{Graphs: a.Graphs}, a.NLayer, a.NEmbd, a.NFFN, a.ProjDim, a.Statement)
	}
	if mo := v.Motion; mo != nil {
		add(blockRun{Graphs: mo.Graphs}, uint32(mo.StepBlocks()), mo.NEmbd, mo.NFFN, mo.Dim, mo.Statement)
	}
	return out
}

func oneBlockSpace(src *jlm.Source, runs []blockRun) (*jlm.Source, error) {
	c := *src.Config
	out := &jlm.Source{Config: &c, Vocab: src.Vocab, Origin: src.Origin, JournalEvery: src.JournalEvery}
	tokenBlocks := max(src.Config.HistoryBlocks(), int(c.NLayer+c.HeadBlocks()))
	tokenPages, otherPages := 0, 0
	for i := range src.Tensors {
		t := &src.Tensors[i]
		switch {
		case t.Block < 0:
		case ownerOf(t.Role) == ownOther:
			otherPages = max(otherPages, int(t.Block)+1)
		default:
			tokenPages = max(tokenPages, int(t.Block)+1)
		}
	}
	others := 0
	for _, r := range runs {
		others += int(r.Blocks)
	}
	if otherPages > others {
		return nil, fmt.Errorf("a staged run's tensor is in block %d of %d", otherPages-1, others)
	}
	// The token blocks' pages are theirs whether or not a tensor sits in
	// each: one a block, or the pages their statement names.
	if len(src.Config.WeightsOf) == 0 {
		if tokenPages > tokenBlocks {
			return nil, fmt.Errorf("%d token blocks read %d pages", tokenBlocks, tokenPages)
		}
		tokenPages = tokenBlocks
	} else {
		for _, p := range src.Config.WeightsOf {
			tokenPages = max(tokenPages, int(p)+1)
		}
	}
	pageOf := func(b int32) int32 { return int32(tokenPages) + b }
	blockOf := func(b int32) int32 { return int32(tokenBlocks) + b }

	// Every block's record: the token blocks' the model's own widths with
	// the four a block may state differently, then each run's.
	c.Geoms = make([]jlm.Geom, 0, tokenBlocks+others)
	for b := range tokenBlocks {
		g, own := c.ModelGeom(), src.Config.GeomAt(b)
		g.NKVHead, g.HeadDim, g.NRot, g.NFFN = own.NKVHead, own.HeadDim, own.NRot, own.NFFN
		c.Geoms = append(c.Geoms, g)
	}
	c.Rotaries = nil
	for _, r := range runs {
		rotary := uint32(0)
		if len(r.Rope.Runs) > 0 {
			c.Rotaries = append(c.Rotaries, r.Rope)
			rotary = uint32(len(c.Rotaries))
		}
		for j := range r.Blocks {
			if st := r.Stated; st != nil && len(st.Chain) > 0 {
				cb := st.Chain[j]
				g := jlm.Geom{NEmbd: uint32(cb.Width), Rows: cb.Rows, NonCausal: true}
				for _, f := range cb.From {
					g.From = append(g.From, runSource(f, int32(r.First), blockOf))
				}
				c.Geoms = append(c.Geoms, g)
				continue
			}
			nrot := uint32(0)
			for _, run := range r.Rope.Runs {
				nrot += 2 * uint32(run.Pairs)
			}
			c.Geoms = append(c.Geoms, jlm.Geom{NEmbd: r.NEmbd, NHead: r.NHead, NKVHead: r.NKVHead, HeadDim: r.HeadDim,
				NRot: nrot, NFFN: r.NFFN, Norm: r.Norm, Eps: r.Eps, AttnScale: r.AttnScale, Act: r.Act, Rotary: rotary,
				Window: r.Window, Whole: slices.Contains(r.Full, int32(j)), VNorm: r.VNorm, NonCausal: true})
		}
	}

	// The pages: a run's block j reads the page after the token blocks'.
	if len(src.Config.WeightsOf) != 0 && others > 0 {
		c.WeightsOf = slices.Clone(src.Config.WeightsOf)
		for b := range others {
			c.WeightsOf = append(c.WeightsOf, uint32(pageOf(int32(b))))
		}
	}

	// The tensors, each under the role it is and at its page.
	type at struct {
		r     jlm.Role
		b, ix int32
	}
	seen := map[at]bool{}
	out.Tensors = make([]jlm.Tensor, len(src.Tensors))
	for i := range src.Tensors {
		t := src.Tensors[i]
		if ownerOf(t.Role) == ownOther {
			if t.Block >= 0 {
				t.Block = pageOf(t.Block)
			} else if t.Index >= 0 {
				t.Index = blockOf(t.Index)
			}
			t.Role = blockRole(t.Role)
		}
		k := at{t.Role, t.Block, t.Index}
		if seen[k] {
			return nil, fmt.Errorf("%s and another tensor are both %s at page %d, index %d", t.Name, t.Role, t.Block, t.Index)
		}
		seen[k] = true
		out.Tensors[i] = t
	}

	// The graphs: the runs' blocks after the token blocks', and their
	// programs in the front table.
	c.Blocks = jlm.BlockGraphs{Graphs: slices.Clone(src.Config.Blocks.Graphs), Of: slices.Clone(src.Config.Blocks.Of)}
	c.Front = jlm.FrontGraphs{Names: slices.Clone(src.Config.Front.Names), Graphs: slices.Clone(src.Config.Front.Graphs)}
	if others > 0 && len(c.Blocks.Of) != tokenBlocks {
		return nil, fmt.Errorf("%d token blocks state %d graphs", tokenBlocks, len(c.Blocks.Of))
	}
	for _, r := range runs {
		if err := stateRun(&c, r, blockOf); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// runSource is the block a staged run's source f names, counted in the one
// block space; jlm.ChainBounds names itself.
func runSource(f, first int32, blockOf func(int32) int32) int32 {
	if f == jlm.ChainBounds {
		return f
	}
	return blockOf(first + f)
}

// stateRun writes run r's blocks' graphs after the blocks before it and its
// programs into the front table.
func stateRun(c *jlm.Config, r blockRun, blockOf func(int32) int32) error {
	gs, st := r.Graphs, r.Stated
	if r.Blocks > 0 && (gs == nil || len(gs.Of) < int(r.Blocks)) {
		return fmt.Errorf("the run of %d blocks states graphs for fewer", r.Blocks)
	}
	for j := range r.Blocks {
		g, err := blockRoles(gs.Block(int(j)))
		if err != nil {
			return fmt.Errorf("block %d of the run: %w", j, err)
		}
		c.Blocks.SetBlock(int(blockOf(int32(r.First+j))), g)
	}
	if st == nil || gs == nil {
		return nil
	}
	if err := st.Valid(); err != nil {
		return err
	}
	first, last := blockOf(int32(r.First)), blockOf(int32(r.First+r.Blocks)-1)
	if r.Blocks == 0 {
		return fmt.Errorf("a run of no blocks states its input")
	}
	var in graph.Op
	name := ""
	switch r.decodes() {
	case readsPixels:
		name = jlm.FrontInputPixels
		in = graph.Op{Kind: graph.OpPicture, Attr: graph.Attrs{Input: &graph.Input{Steps: st.Pre, Side: int(st.Side), Geometry: st.Geometry, Video: st.Video}}}
	case readsSamples:
		name = jlm.FrontInputSamples
		in = graph.Op{Kind: graph.OpSound, Attr: graph.Attrs{Input: &graph.Input{Rate: int(st.Rate), Hop: int(st.Hop), MostSamples: int(st.MostSamples), EntryDrop: int(st.EntryDrop)}}}
	case readsRows:
		name = jlm.FrontInputRows
		in = graph.Op{Kind: graph.OpRowsIn, Attr: graph.Attrs{Input: &graph.Input{Asks: st.Asks, CondWidth: int(st.CondWidth), CondRows: int(st.CondRows)}}}
	default:
		return fmt.Errorf("the run of %d blocks reads nothing a request brings", r.Blocks)
	}
	add := func(name, stored string, in *graph.Op, w graph.Output) error {
		g, err := program(stored, in, w)
		if err != nil {
			return fmt.Errorf("its %s program: %w", name, err)
		}
		c.Front.Names = append(c.Front.Names, name)
		c.Front.Graphs = append(c.Front.Graphs, g)
		return nil
	}
	if gs.Entry() == "" {
		return fmt.Errorf("the run of %d blocks states no program its input enters by", r.Blocks)
	}
	if err := add(name, gs.Entry(), &in, graph.Output{To: graph.WriteBlock, Of: int(first), Group: int(st.ChainGroup)}); err != nil {
		return err
	}
	if v := gs.Video(); v != "" {
		frames := graph.Op{Kind: graph.OpPicture, Attr: graph.Attrs{Input: &graph.Input{Video: st.Video}}}
		if err := add(jlm.FrontInputFrames, v, &frames, graph.Output{To: graph.WriteBlock, Of: int(first)}); err != nil {
			return err
		}
	}
	if h := gs.Head(); h != "" {
		span, shape := st.Span, st.Shape
		from := []int32{last}
		for _, f := range st.HeadFrom {
			from = append(from, runSource(f, int32(r.First), blockOf))
		}
		if err := add(jlm.FrontRows, h, nil, graph.Output{To: graph.WritePrompt, From: from, Prompt: &span, Shape: shape}); err != nil {
			return err
		}
	}
	if ro := gs.Readout(); ro != "" {
		if err := add(jlm.FrontReadout, ro, nil, graph.Output{To: graph.WriteOut, Of: int(last), ReadoutRows: int(st.ReadoutRows), RowParts: int(st.RowParts)}); err != nil {
			return err
		}
	}
	for i, tp := range st.Taps {
		tap := gs.Tap(i)
		if tap == "" {
			return fmt.Errorf("the run states tap %d and no program for it", i)
		}
		if err := add(jlm.FrontTap, tap, nil, graph.Output{To: graph.WriteAdd, Of: i, From: []int32{blockOf(int32(r.First) + tp.Block)}}); err != nil {
			return err
		}
	}
	return nil
}

// program is stored, a staged program, as the front table holds it: its
// bindings under the block roles, the op stating its input first where in
// is one, and the op stating where its rows go last.
func program(stored string, in *graph.Op, w graph.Output) (string, error) {
	g, err := graph.DecodeUnverified([]byte(stored), -1)
	if err != nil {
		return "", err
	}
	mapRoles(g)
	if len(g.Out) != 1 {
		return "", fmt.Errorf("a program of %d results", len(g.Out))
	}
	if len(w.From) != 0 && len(w.From) != len(g.In) {
		return "", fmt.Errorf("a program of %d inputs reads %d blocks' rows", len(g.In), len(w.From))
	}
	ops := make([]graph.Op, 0, len(g.Ops)+2)
	if in != nil {
		ops = append(ops, *in)
	}
	ops = append(ops, g.Ops...)
	ops = append(ops, graph.Op{Kind: graph.OpWrite, In: []graph.ValueID{g.Out[0]}, Attr: graph.Attrs{Output: &w}})
	g.Ops = ops
	if err := graph.ProgramValid(g); err != nil {
		return "", err
	}
	b, err := graph.Encode(g)
	if err != nil {
		return "", err
	}
	return string(b), nil
}

// blockRoles is stored, a staged block's graph, binding the block roles.
func blockRoles(stored string) (string, error) {
	if stored == "" {
		return "", nil
	}
	g, err := graph.DecodeUnverified([]byte(stored), -1)
	if err != nil {
		return "", err
	}
	if !mapRoles(g) {
		return stored, nil
	}
	b, err := graph.Encode(g)
	if err != nil {
		return "", err
	}
	return string(b), nil
}

// mapRoles rewrites g's bindings of staging roles to the roles they are, and
// says whether any was.
func mapRoles(g *graph.Graph) bool {
	moved := false
	for i := range g.Ops {
		for j := range g.Ops[i].Weight {
			w := &g.Ops[i].Weight[j]
			if r := blockRole(w.Role); r != w.Role {
				w.Role, moved = r, true
			}
		}
	}
	return moved
}
