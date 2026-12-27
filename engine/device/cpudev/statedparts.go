package cpudev

import (
	"fmt"
	"unsafe"

	"github.com/jitllm/jitllm/engine/device"
)

// Statement is a vision tower's parts on the CPU device, apart from its blocks
// (*Statement): each picture class's entry forms, one a sample format,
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
	need     []device.BandScratch
	acc      [2][]uint32
	hacc     [2][]uint32
	bandOut  []float32
	outWords []uint32
	Bands    int
	head     *Form
	taps     []*Form
	dense    device.Tensors
	tapsW    []device.Tensors
	bound    Bound
	// places is the calls' IO, held from one to the next.
	places places
	// chain is a chained tower's blocks' forms (*Statement), chainN the
	// rows each runs over, headN the rows of the head's first input, and
	// io a chained head's call's buffers.
	chain  []*Form
	chainN []int
	headN  int
	io     [][]float32
}

// NewTower composes p's parts on x, their weights read in dense and each
// tap's in taps.
func NewTower(x *Exec, p device.PartPlans, dense device.Tensors, taps []device.Tensors) (*Statement, error) {
	st := &Statement{x: x, dense: dense, tapsW: taps}
	for _, cl := range p.Entry {
		forms := map[uint8]*Form{}
		for px, pp := range cl {
			f, err := x.FormGraph(pp)
			if err != nil {
				return nil, fmt.Errorf("the tower's entry: %w", err)
			}
			forms[px] = f
		}
		st.entry = append(st.entry, forms)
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
		st.band = append(st.band, forms)
	}
	if len(p.Scratch) != len(st.band) {
		return nil, fmt.Errorf("the tower's %d classes state %d classes' band scratch", len(st.band), len(p.Scratch))
	}
	st.need = p.Scratch
	f, err := x.FormGraph(p.Head)
	if err != nil {
		return nil, fmt.Errorf("the tower's head: %w", err)
	}
	st.head = f
	for j, pp := range p.Taps {
		f, err := x.FormGraph(pp)
		if err != nil {
			return nil, fmt.Errorf("the tower's tap %d: %w", j, err)
		}
		st.taps = append(st.taps, f)
	}
	if len(st.taps) != len(taps) {
		return nil, fmt.Errorf("the tower's %d taps read %d tensors", len(st.taps), len(taps))
	}
	for i, pp := range p.Chain {
		f, err := x.FormGraph(pp)
		if err != nil {
			return nil, fmt.Errorf("the tower's block %d: %w", i, err)
		}
		st.chain, st.chainN = append(st.chain, f), append(st.chainN, pp.Rows)
	}
	st.headN = p.Head.Rows
	return st, nil
}

// run runs f over n rows at request req and positions pos, its weights read
// in w (block li's, or no block's for li -1), its picture's words pic, its
// graph's inputs and outputs io.
func (st *Statement) run(f *Form, li int, w device.Tensors, n int, req, pos, pic []uint32, io ...[]float32) error {
	ws, why := st.x.Bindings().Bind(f, li, w)
	if why != device.DeclineServes {
		return fmt.Errorf("its weights: %w", st.x.Bindings().Err())
	}
	b := &st.bound
	*b = Bound{Li: li, Own: st.x.Device().Own(f), N: n, Req: req, Pos: pos, Pic: pic, Acc: st.acc[0], Acc1: st.acc[1], HAcc: st.hacc[0], HAcc1: st.hacc[1], Weights: ws,
		IO: st.places.of(f.Places)}
	for i, x := range io {
		b.IO[i] = unsafe.Pointer(&x[0])
	}
	st.x.Runner().Run(b, f)
	return nil
}

// fit holds class's band scratch: the device's own words, replacing smaller
// ones at the first run of a class that needs more.
func (st *Statement) fit(class int) {
	n, d := st.need[class], st.x.Device()
	if len(st.acc[0]) < n.Acc {
		for i := range st.acc {
			d.dropWords(st.acc[i])
			st.acc[i] = d.ownWords(n.Acc)
		}
	}
	if len(st.hacc[0]) < n.HAcc {
		for i := range st.hacc {
			d.dropWords(st.hacc[i])
			st.hacc[i] = d.ownWords(n.HAcc)
		}
	}
	if len(st.bandOut) < n.BandOut {
		d.dropWords(st.outWords)
		st.outWords = d.ownWords(n.BandOut)
		st.bandOut = unsafe.Slice((*float32)(unsafe.Pointer(&st.outWords[0])), n.BandOut)
	}
}

// ScratchWords is the words of band scratch st holds.
func (st *Statement) ScratchWords() int {
	return len(st.acc[0]) + len(st.acc[1]) + len(st.hacc[0]) + len(st.hacc[1]) + len(st.bandOut)
}

// Entry runs picture class class's entry of sample format px over the
// picture's words pic into a square's n patch rows (*Statement).
func (st *Statement) Entry(class int, px uint8, pic, req, pos []uint32, n int, rows []float32) error {
	if class < 0 || class >= len(st.entry) || st.entry[class][px] == nil {
		return fmt.Errorf("the tower's entry has no form for class %d's samples of format %d", class, px)
	}
	st.fit(class)
	if err := st.run(st.entry[class][px], -1, st.dense, n, req, pos, pic, rows); err != nil {
		return fmt.Errorf("the tower's entry: %w", err)
	}
	return nil
}

// Band runs picture class class's band form key over the band req names
// into its accumulator (*Statement).
func (st *Statement) Band(class int, key uint8, pic, req, pos []uint32, n int) error {
	if class < 0 || class >= len(st.band) || st.band[class][key] == nil {
		return fmt.Errorf("the tower's entry has no band form %d for class %d", key, class)
	}
	st.fit(class)
	if err := st.run(st.band[class][key], -1, st.dense, n, req, pos, pic, st.bandOut); err != nil {
		return fmt.Errorf("the tower's entry band: %w", err)
	}
	st.Bands++
	return nil
}

// Head runs the tower's head over a square's n rows the last block left in
// in, into out (*Statement).
func (st *Statement) Head(n int, req, pos []uint32, in, out []float32) error {
	if err := st.run(st.head, -1, st.dense, n, req, pos, nil, in, out); err != nil {
		return fmt.Errorf("the tower's head: %w", err)
	}
	return nil
}

// Tap runs tap j over the n rows its block left in in, into out
// (*Statement).
func (st *Statement) Tap(j, n int, req, pos []uint32, in, out []float32) error {
	if j < 0 || j >= len(st.taps) {
		return fmt.Errorf("the tower has no tap %d", j)
	}
	if err := st.run(st.taps[j], -1, st.tapsW[j], n, req, pos, nil, in, out); err != nil {
		return fmt.Errorf("the tower's tap %d: %w", j, err)
	}
	return nil
}

// ChainBlock runs a chained tower's block i over in -- the rows the block
// before it left, then the earlier blocks' and the grouping bounds it reads
// beside them -- into out, its weights block li's tensors w
// (*Statement).
func (st *Statement) ChainBlock(i, li int, w device.Tensors, req, pos []uint32, in [][]float32, out []float32) error {
	if i < 0 || i >= len(st.chain) {
		return fmt.Errorf("the tower has no chained block %d", i)
	}
	st.io = append(append(st.io[:0], in...), out)
	if err := st.run(st.chain[i], li, w, st.chainN[i], req, pos, nil, st.io...); err != nil {
		return fmt.Errorf("the tower's block %d: %w", i, err)
	}
	return nil
}

// ChainHead runs a chained tower's head over the last block's rows and the
// earlier blocks' it reads, in, into out, its picture's words pic
// (*Statement).
func (st *Statement) ChainHead(req, pos, pic []uint32, in [][]float32, out []float32) error {
	st.io = append(append(st.io[:0], in...), out)
	if err := st.run(st.head, -1, st.dense, st.headN, req, pos, pic, st.io...); err != nil {
		return fmt.Errorf("the tower's head: %w", err)
	}
	return nil
}

// ChainForms is a chained tower's blocks' forms, block i's at i.
func (st *Statement) ChainForms() []*Form { return st.chain }
