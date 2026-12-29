package cpudev

import (
	"fmt"
	"unsafe"

	"github.com/jitllm/jitllm/nn"
)

// RowParts is a plan's parts over rows on the CPU device (nn.RowsParts):
// each part's form, composed once when the instance is made, the tensors it
// reads where it is no block's, the scratch its runs need -- held from the
// first run of a part that needs more, not from placement, since a video's
// frames need far more than a picture's -- and the call record their runs
// read. Bands counts the runs of the parts that write into the scratch
// (nn.BandScratch.BandOut).
type RowParts struct {
	x        *Exec
	forms    []*Form
	errs     []error
	of       []Tensors
	need     []nn.BandScratch
	acc      [2][]uint32
	hacc     [2][]uint32
	bandOut  []float32
	outWords []uint32
	Bands    int
	bound    Bound
	// places is the calls' IO and band a band run's own output, held from
	// one run to the next.
	places places
	band   [1][]float32
}

// newRowParts composes each of plans' parts on x, errs[k] why part k did not
// compose.
func newRowParts(x *Exec, plans []RowsPlan) (*RowParts, []error) {
	rp := &RowParts{x: x, forms: make([]*Form, len(plans)), errs: make([]error, len(plans)),
		of: make([]Tensors, len(plans)), need: make([]nn.BandScratch, len(plans))}
	for k, p := range plans {
		rp.of[k], rp.need[k] = p.Of, p.Scratch
		f, err := x.FormGraph(p.Part)
		if err != nil {
			rp.errs[k] = fmt.Errorf("the part over rows of block %d: %w", p.Block, err)
			continue
		}
		rp.forms[k] = f
	}
	return rp, rp.errs
}

// RunPart runs part k over n rows (nn.RowsParts): its weights its own
// tensors, or block li's w for a part that is a block. A part whose
// scratch states a band's own output writes it there, io holding none.
func (rp *RowParts) RunPart(k, li, n int, w Tensors, req, pos, pic []uint32, io [][]float32) error {
	if k < 0 || k >= len(rp.forms) {
		return fmt.Errorf("the CPU device has no part over rows %d of %d", k, len(rp.forms))
	}
	f := rp.forms[k]
	if f == nil {
		return rp.errs[k]
	}
	if w == nil {
		w, li = rp.of[k], -1
	}
	rp.fit(k)
	if rp.need[k].BandOut > 0 && len(io) == 0 {
		rp.band[0] = rp.bandOut[:rp.need[k].BandOut]
		io = rp.band[:]
		rp.Bands++
	}
	ws, why := rp.x.Bindings().Bind(f, li, w)
	if why != nn.DeclineServes {
		return fmt.Errorf("the part over rows %d's weights: %w", k, rp.x.Bindings().Err())
	}
	b := &rp.bound
	*b = Bound{Li: li, Own: rp.x.Device().Own(f), N: n, Req: req, Pos: pos, Pic: pic, Acc: rp.acc[0], Acc1: rp.acc[1],
		HAcc: rp.hacc[0], HAcc1: rp.hacc[1], Weights: ws, IO: rp.places.of(f.Places)}
	for i, x := range io {
		b.IO[i] = unsafe.Pointer(&x[0])
	}
	rp.x.Runner().Run(b, f)
	return nil
}

// fit holds part k's scratch: the device's own words, replacing smaller ones
// at the first run of a part that needs more.
func (rp *RowParts) fit(k int) {
	n, d := rp.need[k], rp.x.Device()
	if len(rp.acc[0]) < n.Acc {
		for i := range rp.acc {
			d.dropWords(rp.acc[i])
			rp.acc[i] = d.ownWords(n.Acc)
		}
	}
	if len(rp.hacc[0]) < n.HAcc {
		for i := range rp.hacc {
			d.dropWords(rp.hacc[i])
			rp.hacc[i] = d.ownWords(n.HAcc)
		}
	}
	if len(rp.bandOut) < n.BandOut {
		d.dropWords(rp.outWords)
		rp.outWords = d.ownWords(n.BandOut)
		rp.bandOut = unsafe.Slice((*float32)(unsafe.Pointer(&rp.outWords[0])), n.BandOut)
	}
}

// ScratchWords is the words of scratch rp holds.
func (rp *RowParts) ScratchWords() int {
	return len(rp.acc[0]) + len(rp.acc[1]) + len(rp.hacc[0]) + len(rp.hacc[1]) + len(rp.bandOut)
}

// Form is part k's form, nil where it did not compose.
func (rp *RowParts) Form(k int) *Form {
	if k < 0 || k >= len(rp.forms) {
		return nil
	}
	return rp.forms[k]
}
