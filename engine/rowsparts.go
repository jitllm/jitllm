package engine

import (
	"fmt"
	"maps"
	"slices"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// An instance's parts over rows -- an entry over an input's words and its
// bands, a head and each tap over the rows a block leaves, a block that runs
// as one form over its own rows -- are parts of its one parts plan
// (nn.PartsPlan.Rows), composed on the CPU device with its other parts. Each
// goes with the block it feeds, reads or is: on a device that runs rows
// apart from a block's step (nn.RowsRunner) it is formed on the card
// holding that block when the instance's blocks are placed or moved, its
// tensors read by the card from the file; a part the card does not form is
// declined there by name and runs on the CPU device, as every part does
// while its block is on the CPU device.

// rowsCard is one of the instance's parts over rows as a card runs it: the
// input of the model it is one of, the block it feeds, reads or is (self
// when it is that block, blockAt the part that block is where it runs as
// one, -1 otherwise), its graph, its rows and the tensors it reads, the
// fewest rows a call of it takes where they vary (nn.RowsPart.First), its
// tap (1+j for tap j, 0 otherwise), whether it is an input's head, for an
// entry or a band the class it is of, its key (an entry's sample format, a
// band's form) and whether it is a band, why the CPU device did not compose
// it, and its part on the card at the card named at where that card formed
// it.
type rowsCard struct {
	input   int
	block   int
	self    bool
	blockAt int
	graph   *graph.Graph
	rows    int
	of      *model.Layer
	first   int
	tap     int
	head    bool
	class   int
	key     uint8
	band    bool
	err     error
	on      nn.RowsRunner
	part    *nn.RowsPart
	at      string
}

// rowsPlans is every part over rows of the instance's model, in order
// (nn.RowsPlan), with what a card forms each from in s.rowParts, each
// naming the input and the role it has there: each class's entries and
// bands, which feed its first block; the blocks that run as forms over
// their own rows, each its own; the head, which reads its last block; and
// each tap, which reads its tapped block.
func (s *Instance) rowsPlans() []nn.RowsPlan {
	var out []nn.RowsPlan
	s.rowParts = s.rowParts[:0]
	add := func(p nn.RowsPlan, c rowsCard) {
		c.block, c.blockAt, c.graph, c.rows = p.Block, -1, p.Part.Graph, p.Part.Rows
		out, s.rowParts = append(out, p), append(s.rowParts, c)
	}
	for i := range s.inputCount() {
		r := s.m.Inputs[i]
		tg := r
		if tg == nil {
			continue
		}
		dense, base, last := &s.dense.ProgramDense, r.First, r.First+len(tg.Blocks)-1
		// The classes in the input ops' order: the parts' class indices.
		classes := append(append(tg.Classes[:len(tg.Classes):len(tg.Classes)], tg.Videos...), tg.Stages...)
		if tg.Vips != nil {
			classes = append(classes, *tg.Vips)
		}
		for c, cl := range classes {
			sc := bandScratch(cl.Pic, cl.Rows, len(cl.Band) > 0)
			for _, px := range slices.Sorted(maps.Keys(cl.Entry)) {
				add(nn.RowsPlan{Part: s.partPlan(cl.Entry[px], cl.Rows, nil), Block: base, Of: dense, Scratch: sc},
					rowsCard{input: i, of: &s.m.ProgramDense, class: c, key: px})
			}
			for _, key := range slices.Sorted(maps.Keys(cl.Band)) {
				add(nn.RowsPlan{Part: s.partPlan(cl.Band[key], cl.Rows, nil), Block: base, Of: dense, Scratch: sc},
					rowsCard{input: i, of: &s.m.ProgramDense, class: c, key: key, band: true})
			}
		}
		// A head and taps over the blocks' rows take a picture's rows, from
		// the smallest class's up; a head bound per class takes its class's
		// rows, its buffers made at its first call as the head's are.
		first := 0
		for _, cl := range classes {
			if cl.Rows > 0 && (first == 0 || cl.Rows < first) {
				first = cl.Rows
			}
		}
		headN, headFirst := tg.Rows, first
		if tg.Chain {
			headFirst = 0
			headN = tg.Head.Values[tg.Head.In[0]].Rows
			for j, g := range tg.Blocks {
				li := base + j
				add(nn.RowsPlan{Part: s.partPlan(g, g.Values[g.In[0]].Rows, s.m.Formats(g)), Block: li},
					rowsCard{input: i, self: true, of: &s.m.Layers[li]})
			}
		}
		if len(tg.ClassHeads) > 0 {
			for c, h := range tg.ClassHeads {
				add(nn.RowsPlan{Part: s.partPlan(h, classes[c].Rows, nil), Block: last, Of: dense},
					rowsCard{input: i, of: &s.m.ProgramDense, head: true, class: c, first: classes[c].Rows})
			}
		} else {
			add(nn.RowsPlan{Part: s.partPlan(tg.Head, headN, nil), Block: last, Of: dense},
				rowsCard{input: i, of: &s.m.ProgramDense, head: true, class: -1, first: headFirst})
		}
		for j, g := range tg.Taps {
			add(nn.RowsPlan{Part: s.partPlan(g, tg.Rows, s.m.TapFormats(int32(tg.First+tg.TapBlocks[j]), g)),
				Block: base + tg.TapBlocks[j], Of: &s.dense.TapTensors[j]}, rowsCard{input: i, of: &s.m.TapTensors[j], tap: 1 + j, first: first})
		}
	}
	for k := range s.rowParts {
		if !s.rowParts[k].self {
			s.rowParts[k].blockAt = s.formOf(s.rowParts[k].block)
		}
	}
	return out
}

// inputEntryPart is input i's class class's entry for samples of format px
// among the instance's parts over rows, -1 where it has none; bandPart its
// band form key, headPart its rows program at class class (any class's for
// class -1) and tapPart its tap j.
func (s *Instance) inputEntryPart(i, class int, px uint8) int {
	return s.rowsPart(func(c *rowsCard) bool {
		return c.input == i && !c.self && !c.head && c.tap == 0 && !c.band && c.class == class && c.key == px
	})
}

func (s *Instance) bandPart(i, class int, key uint8) int {
	return s.rowsPart(func(c *rowsCard) bool { return c.input == i && c.band && c.class == class && c.key == key })
}

func (s *Instance) headPart(i, class int) int {
	return s.rowsPart(func(c *rowsCard) bool {
		return c.input == i && c.head && (c.class < 0 || class < 0 || c.class == class)
	})
}

func (s *Instance) tapPart(i, j int) int {
	return s.rowsPart(func(c *rowsCard) bool { return c.input == i && c.tap == 1+j })
}

// rowsPart is the first of the instance's parts over rows that is, -1 for
// none.
func (s *Instance) rowsPart(is func(c *rowsCard) bool) int {
	for k := range s.rowParts {
		if is(&s.rowParts[k]) {
			return k
		}
	}
	return -1
}

// placeRows puts each of the instance's parts over rows on the card holding
// the block it feeds or reads, where that card forms it: each the card
// declines is left to the CPU device by name, and each a card holds whose
// block has left it is let go. A part that is its block is placed with the
// blocks (offerForm).
func (s *Instance) placeRows() {
	rd, _ := s.ld.(nn.RowsRunner)
	s.askRows(rd)
	for k := range s.rowParts {
		c := &s.rowParts[k]
		if c.self {
			continue
		}
		at, on := s.cardAt(c)
		if on && rd != nil && c.on == rd && c.at == at {
			continue
		}
		s.releaseRows(k)
		if on && rd != nil && c.err == nil {
			s.formRows(k, rd, at)
		}
	}
}

// askRows asks rd's device for the forms of every part placeRows is about to
// form, side by side, where the device composes ahead (nn.RowsAsker): formed
// one at a time, each part's composition waited on the one before.
func (s *Instance) askRows(rd nn.RowsRunner) {
	ra, ok := s.ld.(nn.RowsAsker)
	if !ok || rd == nil {
		return
	}
	var ps []*nn.RowsPart
	for k := range s.rowParts {
		c := &s.rowParts[k]
		if c.self || c.err != nil {
			continue
		}
		at, on := s.cardAt(c)
		if !on || (c.on == rd && c.at == at) {
			continue
		}
		if p, why := s.rowsPartAt(k, at); why == "" {
			ps = append(ps, p)
		}
	}
	if len(ps) > 1 {
		ra.AskRows(ps)
	}
}

// rowsToWarm is each part over rows placeRows would form on the card once
// the blocks of [li, hi) are placed there: those whose block is of them and
// that the card does not hold already where that block is.
func (s *Instance) rowsToWarm(li, hi int) []*nn.RowsPart {
	rd, ok := s.ld.(nn.RowsRunner)
	if !ok {
		return nil
	}
	var ps []*nn.RowsPart
	for k := range s.rowParts {
		c := &s.rowParts[k]
		if c.self || c.err != nil || c.blockAt >= 0 || c.block < li || c.block >= hi {
			continue
		}
		if at, on := s.cardAt(c); on && c.on == rd && c.at == at {
			continue
		}
		if p, why := s.rowsPartAt(k, ""); why == "" {
			ps = append(ps, p)
		}
	}
	return ps
}

// cardAt is where the block part c feeds, reads or is runs on the
// instance's card: that card's name ("" where the device names none) and
// true, or false where it runs on the CPU device. A block that runs as one
// form over its rows is on the card where its form is.
func (s *Instance) cardAt(c *rowsCard) (string, bool) {
	if c.blockAt >= 0 {
		b := &s.rowParts[c.blockAt]
		return b.at, b.part != nil
	}
	return s.DeviceOf(c.block)
}

// name is what c is in a decline: the block it is, or the role it has over
// the rows of the block it feeds or reads.
func (c *rowsCard) name() string {
	switch {
	case c.self:
		return fmt.Sprintf("block %d's form over its rows", c.block)
	case c.head:
		return fmt.Sprintf("the head over the rows of block %d", c.block)
	case c.tap > 0:
		return fmt.Sprintf("tap %d over the rows of block %d", c.tap-1, c.block)
	}
	return fmt.Sprintf("the part over rows feeding block %d", c.block)
}

// rowsPartAt is part k as the device forms it on the card named at; nil and
// why where the model does not hold a tensor it binds.
func (s *Instance) rowsPartAt(k int, at string) (*nn.RowsPart, string) {
	c := &s.rowParts[k]
	p, why := rowsPartOf(s.m.Container, c.of, c.graph, c.rows)
	if p != nil {
		p.On, p.Block, p.Tap, p.First = at, c.block, c.tap, c.first
	}
	return p, why
}

// formRows forms part k on rd's card named at ("" for the card holding its
// block), and notes why where the card does not.
func (s *Instance) formRows(k int, rd nn.RowsRunner, at string) bool {
	c := &s.rowParts[k]
	p, why := s.rowsPartAt(k, at)
	if why == "" && !rd.PrepRows(p) {
		why = "the device does not form it"
		if er, ok := s.ld.(nn.ErrReporter); ok && er.Err() != "" {
			why = er.Err()
		}
	}
	if why != "" {
		s.noteDecline(fmt.Sprintf("%s runs on the CPU device: %s", c.name(), why))
		return false
	}
	// A form is on the card it was formed on; a part feeding or reading a
	// block is where the instance says that block is (cardAt).
	c.on, c.part, c.at = rd, p, at
	if c.self {
		c.at = p.On
	}
	return true
}

// offerForm offers block li, which runs as one form over its own rows, to
// device d where the placement offers every block: formed there where d
// runs rows apart from a block's step and forms it, the device's reason
// noted where it does not. It says whether d took it.
func (s *Instance) offerForm(li int, d nn.LayerDevice) bool {
	if c := &s.rowParts[s.formOf(li)]; c.part != nil {
		return true
	}
	return s.formOn(li, d, "")
}

// formOn forms block li, which runs as one form over its own rows, on d's
// card named at ("" for the card the device chooses), letting its form go
// on the card it leaves once the new one is formed; where d does not form
// it, the block stays where it was and the device's reason is noted.
func (s *Instance) formOn(li int, d nn.LayerDevice, at string) bool {
	k := s.formOf(li)
	c := &s.rowParts[k]
	if c.err != nil {
		return false
	}
	rd, ok := d.(nn.RowsRunner)
	if !ok {
		s.noteDecline(fmt.Sprintf("the device runs no rows apart from a block's step, so block %d runs on the CPU device", li))
		return false
	}
	was := *c
	if !s.formRows(k, rd, at) {
		return false
	}
	if was.part != nil {
		was.on.ReleaseRows(was.part)
	}
	return true
}

// formOf is the part block li is where it runs as one form over its own
// rows, -1 for a block a device prepares (PrepLayer).
func (s *Instance) formOf(li int) int {
	for k := range s.rowParts {
		if s.rowParts[k].self && s.rowParts[k].block == li {
			return k
		}
	}
	return -1
}

// formsFrom is the first block of [lo, hi) that runs as one form over its
// own rows, hi where none does.
func (s *Instance) formsFrom(lo, hi int) int {
	for k := range s.rowParts {
		if c := &s.rowParts[k]; c.self && c.block >= lo && c.block < hi {
			hi = c.block
		}
	}
	return hi
}

// releaseRows lets part k go on the card that formed it.
func (s *Instance) releaseRows(k int) {
	c := &s.rowParts[k]
	if c.part != nil {
		c.on.ReleaseRows(c.part)
	}
	c.on, c.part, c.at = nil, nil, ""
}

// releaseAllRows lets every part over rows go on its card.
func (s *Instance) releaseAllRows() {
	for k := range s.rowParts {
		s.releaseRows(k)
	}
}

// rowsCardOf is part k as the card holding its block formed it, nil where it
// runs on the CPU device: none formed, or its block not on that card now.
func (s *Instance) rowsCardOf(k int) *rowsCard {
	if k < 0 || k >= len(s.rowParts) {
		return nil
	}
	c := &s.rowParts[k]
	switch {
	case c.part == nil:
		return nil
	case c.self:
		return c
	}
	if at, on := s.cardAt(c); on && at == c.at {
		return c
	}
	return nil
}

// runRows runs part k over n rows -- in its graph's input rows, out its
// output, of which a card's call writes the first o words (all of it for o
// 0), its tensors block li's w where the part is that block (li -1
// otherwise), its request and positions the frame's (inputOps) -- on the
// card holding its block where that card formed it, else, or where the card
// declines the call (counted there), on the CPU device. A part over n rows
// on a card reads the call's rows to n.
func (s *Instance) runRows(k, li, n int, w nn.Tensors, pic []uint32, out []float32, o int, in [][]float32) error {
	ops := &s.ops
	if c := s.rowsCardOf(k); c != nil {
		pos := ops.posTab
		if len(pos) > n+1 {
			pos = pos[:n+1]
		}
		at := out
		if o > 0 {
			at = out[:o]
		}
		if c.on.RunRows(c.part, n, ops.req[:ops.blockReq], pos, nil, at, in...) {
			return nil
		}
		if c.self {
			return fmt.Errorf("model: block %d did not run on its device", li)
		}
	}
	ops.io = append(ops.io[:0], in...)
	if len(out) > 0 {
		ops.io = append(ops.io, out)
	}
	return s.rowsRunner.RunPart(k, li, n, w, ops.req, ops.posTab, pic, ops.io)
}

// runPart runs part k, a head or a tap, over the n rows in leaves into out,
// whose first o words are its square's (runRows).
func (s *Instance) runPart(k, n int, in, out []float32, o int) error {
	if k < 0 {
		return fmt.Errorf("model: the input has no part to read its blocks' rows")
	}
	ops := &s.ops
	ops.partIn[0] = in
	if c := s.rowsCardOf(k); c != nil {
		ops.partIn[0] = in[:n*c.graph.Values[c.graph.In[0]].Width]
	}
	return s.runRows(k, -1, n, nil, nil, out, o, ops.partIn[:])
}

// rowsPartOf is graph g over rows rows, its weights l's, as a part of a
// device of its own: its matrices the container's entries, which the device
// reads into frames of its own, and its vectors; nil and why where l does
// not hold one it binds.
func rowsPartOf(f *jlm.File, l *model.Layer, g *graph.Graph, rows int) (*nn.RowsPart, string) {
	p := &nn.RowsPart{Graph: g, Rows: rows, Weights: map[jlm.Role]nn.Weight{}, Vectors: map[jlm.Role][]float32{}, File: f}
	for _, o := range g.Ops {
		for _, b := range o.Weight {
			if v := l.Vector(b.Role); len(v) > 0 {
				p.Vectors[b.Role] = v
				continue
			}
			st := l.Matrix(b.Role)
			if st == nil || st.E == nil {
				return nil, fmt.Sprintf("it binds %v, which the model does not hold", b.Role)
			}
			p.Weights[b.Role] = model.Wt(*st)
		}
	}
	return p, ""
}
