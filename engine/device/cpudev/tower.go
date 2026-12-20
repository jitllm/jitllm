package cpudev

import (
	"fmt"
	"unsafe"

	"github.com/jitllm/jitllm/nn"
)

// Statement is a vision tower's parts on the CPU device, apart from its blocks
// (nn.StatedParts): each picture class's entry forms, one a sample format,
// the head's and each tap's, composed once when the instance is made, their
// weights -- the tower's tensors, which no page holds -- bound at each run,
// and the call record their runs read.
type Statement struct {
	x     *Exec
	entry []map[uint8]*Form
	// band is each class's band forms (graph.Attrs.PicPass), need each
	// class's scratch, acc the bands' accumulators (a video pair's second
	// frame the second) and bandOut a band form's own value, held from the
	// first run of a class that needs them (fit); Bands counts the band runs.
	band     []map[uint8]*Form
	need     []nn.BandScratch
	acc      [2][]uint32
	hacc     [2][]uint32
	bandOut  []float32
	outWords []uint32
	Bands    int
	head     *Form
	taps     []*Form
	dense    Tensors
	tapsW    []Tensors
	bound    Bound
	// places is the calls' IO, held from one to the next.
	places places
	// chain is a chained tower's blocks' forms (nn.ChainedParts), chainN the
	// rows each runs over, headN the rows of the head's first input, and
	// io a chained head's call's buffers.
	chain  []*Form
	chainN []int
	headN  int
	io     [][]float32
}

// NewTower composes p's parts on x, their weights read in dense and each
// tap's in taps.
func NewTower(x *Exec, p PartPlans, dense Tensors, taps []Tensors) (*Statement, error) {
	t := &Statement{x: x, dense: dense, tapsW: taps}
	for _, cl := range p.Entry {
		forms := map[uint8]*Form{}
		for px, pp := range cl {
			f, err := x.FormGraph(pp)
			if err != nil {
				return nil, fmt.Errorf("the tower's entry: %w", err)
			}
			forms[px] = f
		}
		t.entry = append(t.entry, forms)
	}
	for _, cl := range p.Band {
		var forms map[uint8]*Form
		for px, pp := range cl {
			f, err := x.FormGraph(pp)
			if err != nil {
				return nil, fmt.Errorf("the tower's entry band: %w", err)
			}
			if forms == nil {
				forms = map[uint8]*Form{}
			}
			forms[px] = f
		}
		t.band = append(t.band, forms)
	}
	if len(p.Scratch) != len(t.band) {
		return nil, fmt.Errorf("the tower's %d classes state %d classes' band scratch", len(t.band), len(p.Scratch))
	}
	t.need = p.Scratch
	f, err := x.FormGraph(p.Head)
	if err != nil {
		return nil, fmt.Errorf("the tower's head: %w", err)
	}
	t.head = f
	for j, pp := range p.Taps {
		f, err := x.FormGraph(pp)
		if err != nil {
			return nil, fmt.Errorf("the tower's tap %d: %w", j, err)
		}
		t.taps = append(t.taps, f)
	}
	if len(t.taps) != len(taps) {
		return nil, fmt.Errorf("the tower's %d taps read %d tensors", len(t.taps), len(taps))
	}
	for i, pp := range p.Chain {
		f, err := x.FormGraph(pp)
		if err != nil {
			return nil, fmt.Errorf("the tower's block %d: %w", i, err)
		}
		t.chain, t.chainN = append(t.chain, f), append(t.chainN, pp.Rows)
	}
	t.headN = p.Head.Rows
	return t, nil
}

// run runs f over n rows at request req and positions pos, its weights read
// in w (block li's, or no block's for li -1), its picture's words pic, its
// graph's inputs and outputs io.
func (t *Statement) run(f *Form, li int, w Tensors, n int, req, pos, pic []uint32, io ...[]float32) error {
	ws, why := t.x.Bindings().Bind(f, li, w)
	if why != nn.DeclineServes {
		return fmt.Errorf("its weights: %w", t.x.Bindings().Err())
	}
	b := &t.bound
	*b = Bound{Li: li, Own: t.x.Device().Own(f), N: n, Req: req, Pos: pos, Pic: pic, Acc: t.acc[0], Acc1: t.acc[1], HAcc: t.hacc[0], HAcc1: t.hacc[1], Weights: ws,
		IO: t.places.of(f.Places)}
	for i, x := range io {
		b.IO[i] = unsafe.Pointer(&x[0])
	}
	t.x.Runner().Run(b, f)
	return nil
}

// fit holds class's band scratch: the device's own words, replacing smaller
// ones at the first run of a class that needs more.
func (t *Statement) fit(class int) {
	n, d := t.need[class], t.x.Device()
	if len(t.acc[0]) < n.Acc {
		for i := range t.acc {
			d.dropWords(t.acc[i])
			t.acc[i] = d.ownWords(n.Acc)
		}
	}
	if len(t.hacc[0]) < n.HAcc {
		for i := range t.hacc {
			d.dropWords(t.hacc[i])
			t.hacc[i] = d.ownWords(n.HAcc)
		}
	}
	if len(t.bandOut) < n.BandOut {
		d.dropWords(t.outWords)
		t.outWords = d.ownWords(n.BandOut)
		t.bandOut = unsafe.Slice((*float32)(unsafe.Pointer(&t.outWords[0])), n.BandOut)
	}
}

// ScratchWords is the words of band scratch t holds.
func (t *Statement) ScratchWords() int {
	return len(t.acc[0]) + len(t.acc[1]) + len(t.hacc[0]) + len(t.hacc[1]) + len(t.bandOut)
}

// Entry runs picture class class's entry of sample format px over the
// picture's words pic into a square's n patch rows (nn.StatedParts).
func (t *Statement) Entry(class int, px uint8, pic, req, pos []uint32, n int, rows []float32) error {
	if class < 0 || class >= len(t.entry) || t.entry[class][px] == nil {
		return fmt.Errorf("the tower's entry has no form for class %d's samples of format %d", class, px)
	}
	t.fit(class)
	if err := t.run(t.entry[class][px], -1, t.dense, n, req, pos, pic, rows); err != nil {
		return fmt.Errorf("the tower's entry: %w", err)
	}
	return nil
}

// Band runs picture class class's band form key over the band req names
// into its accumulator (nn.StatedParts).
func (t *Statement) Band(class int, key uint8, pic, req, pos []uint32, n int) error {
	if class < 0 || class >= len(t.band) || t.band[class][key] == nil {
		return fmt.Errorf("the tower's entry has no band form %d for class %d", key, class)
	}
	t.fit(class)
	if err := t.run(t.band[class][key], -1, t.dense, n, req, pos, pic, t.bandOut); err != nil {
		return fmt.Errorf("the tower's entry band: %w", err)
	}
	t.Bands++
	return nil
}

// Head runs the tower's head over a square's n rows the last block left in
// in, into out (nn.StatedParts).
func (t *Statement) Head(n int, req, pos []uint32, in, out []float32) error {
	if err := t.run(t.head, -1, t.dense, n, req, pos, nil, in, out); err != nil {
		return fmt.Errorf("the tower's head: %w", err)
	}
	return nil
}

// Tap runs tap j over the n rows its block left in in, into out
// (nn.StatedParts).
func (t *Statement) Tap(j, n int, req, pos []uint32, in, out []float32) error {
	if j < 0 || j >= len(t.taps) {
		return fmt.Errorf("the tower has no tap %d", j)
	}
	if err := t.run(t.taps[j], -1, t.tapsW[j], n, req, pos, nil, in, out); err != nil {
		return fmt.Errorf("the tower's tap %d: %w", j, err)
	}
	return nil
}

// ChainBlock runs a chained tower's block i over in -- the rows the block
// before it left, then the earlier blocks' and the grouping bounds it reads
// beside them -- into out, its weights block li's tensors w
// (nn.ChainedParts).
func (t *Statement) ChainBlock(i, li int, w Tensors, req, pos []uint32, in [][]float32, out []float32) error {
	if i < 0 || i >= len(t.chain) {
		return fmt.Errorf("the tower has no chained block %d", i)
	}
	t.io = append(append(t.io[:0], in...), out)
	if err := t.run(t.chain[i], li, w, t.chainN[i], req, pos, nil, t.io...); err != nil {
		return fmt.Errorf("the tower's block %d: %w", i, err)
	}
	return nil
}

// ChainHead runs a chained tower's head over the last block's rows and the
// earlier blocks' it reads, in, into out, its picture's words pic
// (nn.ChainedParts).
func (t *Statement) ChainHead(req, pos, pic []uint32, in [][]float32, out []float32) error {
	t.io = append(append(t.io[:0], in...), out)
	if err := t.run(t.head, -1, t.dense, t.headN, req, pos, pic, t.io...); err != nil {
		return fmt.Errorf("the tower's head: %w", err)
	}
	return nil
}

// ChainForms is a chained tower's blocks' forms, block i's at i.
func (t *Statement) ChainForms() []*Form { return t.chain }
