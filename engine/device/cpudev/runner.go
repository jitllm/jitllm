package cpudev

import (
	"fmt"
	"slices"
	"unsafe"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/nn"
)

// Bound is a block call's record: what its form's codes bind, every one an
// address or a span the caller made ready -- the block's weights bound at its
// frame, its residual rows and their stride, its rotary tables, its history's
// keys, values and page table, its session's recurrent state and window, the
// call's rows, positions and tokens.
type Bound struct {
	// Prompt says the call's row is a prompt's run alone (Row.Prompt).
	Prompt  bool
	Li      int
	Weights []unsafe.Pointer
	Own     [][]uint32
	CS      nn.RopeTables
	X       []float32
	// Stride is the elements from one residual stream of X to the next.
	Stride int
	Rows   []uint32
	N      int
	// Keys and Values are the call's history's, where it has one; Pages its
	// page table.
	Keys, Values unsafe.Pointer
	Pages        []uint32
	// Hists are its histories past its rows' (the composer's tables of
	// history h at Hists[h-1]), where the block keeps any.
	Hists []HistTable
	// RopeRows and RopeMarks are a rotary table's call's rows and its
	// session's marks.
	RopeRows, RopeMarks []uint32
	// RecLi is the block whose recurrent states a linear block's step binds,
	// RecState and RecConv where its session holds them, RecRows one row's
	// descriptor (one row, the slot it reads and the slot it writes).
	RecLi             int
	RecState, RecConv unsafe.Pointer
	RecRows           [3]uint32
	// Rec, where set, is the call's run descriptor in place of RecRows; its
	// windows are written apart (Runner.ConvOut) and copied over the runs'
	// slots after the call.
	Rec []uint32
	// Side is the bound rows' per-layer inputs, a row each.
	Side []float32
	// IO is the buffers of a graph apart from its residual, its inputs' then
	// its outputs'.
	IO []unsafe.Pointer
	// Req is the step's request words, Pos its live rows then a row's
	// position, Tok its tokens.
	Req, Pos, Tok []uint32
	// Planes, where set, is the rotary planes a table's call reads in place
	// of the model's.
	Planes []float32
	// Pic is the step's picture, its decoded samples' words.
	Pic []uint32
	// Acc is a banded resize's accumulator, Acc1 a video pair's second
	// frame's; HAcc and HAcc1 their horizontal sums over column bands.
	Acc, Acc1   []uint32
	HAcc, HAcc1 []uint32
}

// Resources is what a block's call reads that the caller pages in during
// it: the routed experts its selection picks (count says the step counts
// them as used), held until ReleaseExperts, and each row table's rows its
// hash names, held until DropRows.
type Resources interface {
	Experts(li int, sel []int32, count bool) error
	ReleaseExperts()
	Rows(role jlm.Role, own []uint32) error
	DropRows()
}

// Runner runs a block's forms on the CPU device: a call record bound to a
// form's codes, the experts its selection picks made resident between the
// router's codes and the experts', the row table's rows between the hash's
// and the gathers'. It holds the call's words and scratch.
type Runner struct {
	dev *Device
	res Resources
	// planes is each rotary's planes as its composed table reads them.
	planes  [nn.MaxRopeTables][]float32
	nExpert int
	call    [4]uint32
	recRows [3]uint32
	zero    []uint32
	convOut []float32
	bind    Call
	// sel is a call's experts as the pager's fault path takes them, picked
	// marking those already in it, by expert.
	sel    []int32
	picked []bool
	stash  []uint32
	// FaultPicks gives a call's first row another row's picks, FaultExpert
	// makes another expert resident than the first the kernels read, and
	// FaultWeight weighs each row's first pick by zero: a gate's violations.
	FaultPicks, FaultExpert, FaultWeight bool
	// Picks is the next decode call's selection, given in place of the one
	// its codes before the banks compute (Form.Picks), which must be Want:
	// a device that ran some of the selection elsewhere hands the rest
	// here, and a selection of the form's own that differs from the one
	// the other device made is ErrPicksDiffer.
	Picks, Want []uint32
	// Route, where set, is called with each call's selection as its
	// experts are paged in (nn.ExecutionSetup.Route).
	Route  func(*nn.Routed)
	routed nn.Routed
	// routeIn and routeOut are the call's router rows as Form.RouteAt
	// found them.
	routeIn, routeOut []float32
}

// NewRunner is a runner of forms on dev, paging through res, its rotary
// tables' planes planes, over a mixture of nExpert experts.
func NewRunner(dev *Device, res Resources, planes [nn.MaxRopeTables][]float32, nExpert int) *Runner {
	return &Runner{dev: dev, res: res, planes: planes, nExpert: nExpert, zero: make([]uint32, 4)}
}

// SetPlanes makes planes the rotary tables' planes the forms read.
func (r *Runner) SetPlanes(planes [nn.MaxRopeTables][]float32) { r.planes = planes }

// GrowZero gives the calls n zero words to bind.
func (r *Runner) GrowZero(n int) {
	if len(r.zero) < n {
		r.zero = make([]uint32, n)
	}
}

// ConvOut is the window rows a call of n window floats writes apart.
func (r *Runner) ConvOut(n int) []float32 {
	if len(r.convOut) < n {
		r.convOut = make([]float32, n)
	}
	return r.convOut
}

// CallOf is form f's codes' binding of b.
func (r *Runner) CallOf(b *Bound, f *Form) *Call {
	c := &r.bind
	c.Own, c.X, c.Stride, c.N, c.IO, c.Hists = b.Own, b.X, b.Stride, b.N, b.IO, b.Hists
	for i := range c.Rope {
		c.Rope[i], c.Planes[i] = ptr(b.CS[i]), ptr(r.planes[i])
		if b.Planes != nil {
			c.Planes[i] = ptr(b.Planes)
		}
	}
	r.call[0] = uint32(b.N)
	r.recRows = b.RecRows
	a := &c.At
	*a = [NumSrc]unsafe.Pointer{}
	a[SrcSide] = ptr(b.Side)
	a[SrcRopeRows], a[SrcRopeMarks] = ptr(b.RopeRows), ptr(b.RopeMarks)
	a[SrcKeys], a[SrcValues] = b.Keys, b.Values
	a[SrcPages], a[SrcRows], a[SrcCall] = ptr(b.Pages), ptr(b.Rows), unsafe.Pointer(&r.call[0])
	if b.RecState != nil {
		a[SrcRecState], a[SrcRecConv] = b.RecState, b.RecConv
		a[SrcRecConvOut] = a[SrcRecConv]
	}
	a[SrcRecRows] = unsafe.Pointer(&r.recRows[0])
	if b.Rec != nil {
		a[SrcRecConvOut], a[SrcRecRows] = ptr(r.convOut), ptr(b.Rec)
	}
	a[SrcZero] = ptr(r.zero)
	a[SrcRequest], a[SrcTokens], a[SrcPos] = ptr(b.Req), ptr(b.Tok), ptr(b.Pos)
	a[SrcPicture] = ptr(b.Pic)
	a[SrcPicAcc] = ptr(b.Acc)
	a[SrcPicAcc1] = ptr(b.Acc1)
	a[SrcPicHAcc] = ptr(b.HAcc)
	a[SrcPicHAcc1] = ptr(b.HAcc1)
	c.Weights = b.Weights
	return c
}

// Run runs form f's codes over b, in order.
func (r *Runner) Run(b *Bound, f *Form) {
	c := r.CallOf(b, f)
	for i := range f.Codes {
		r.dev.Call(c, &f.Codes[i])
	}
}

// Form runs form f of block li over a decode step's b: its codes in order,
// for a form over a row table the table's rows its hash names read in, and
// for a form over banks the selection's experts made resident and counted.
func (r *Runner) Form(b *Bound, f *Form, li int) error {
	c := r.CallOf(b, f)
	lo := 0
	if f.RowSplit > 0 {
		r.dev.Calls(c, f.Codes[:f.RowSplit])
		defer r.res.DropRows()
		if err := r.rows(b, f, b.N); err != nil {
			return err
		}
		lo = f.RowSplit
	}
	if f.Split <= 0 {
		r.dev.Calls(c, f.Codes[lo:])
		return nil
	}
	if at := f.RouteAt; r.Route != nil && at >= lo && at <= f.Split {
		r.dev.Calls(c, f.Codes[lo:at])
		r.routeRows(b, f, 1)
		r.dev.Calls(c, f.Codes[at:f.Split])
	} else {
		r.dev.Calls(c, f.Codes[lo:f.Split])
	}
	if r.Picks != nil {
		k := f.SelN / max(f.Rows, 1)
		if !f.Picks || len(r.Picks) != k || len(r.Want) != k {
			return fmt.Errorf("cpudev: block %d's form takes no selection of %d given in place of its own", li, len(r.Picks))
		}
		if !slices.Equal(b.Own[f.Sel][:k], r.Want) {
			return ErrPicksDiffer
		}
		copy(b.Own[f.Sel][:k], r.Picks)
	}
	err := r.experts(b, f, li, 1, true)
	defer r.res.ReleaseExperts()
	if err != nil {
		return err
	}
	r.dev.Calls(c, f.Codes[f.Split:])
	return nil
}

// Codes runs form f's codes [lo, hi) of block li over b's k rows, a phase's
// kernels together where [lo, hi) holds the whole phase (Form.joinPhases),
// the row table's rows and the selection's experts paged in where the form
// reaches them and handed back after.
func (r *Runner) Codes(b *Bound, f *Form, li, lo, hi, k int) error {
	c := r.CallOf(b, f)
	for i := lo; i < hi; i++ {
		if i == f.RowSplit && f.RowSplit > 0 {
			if err := r.rows(b, f, k); err != nil {
				r.res.DropRows()
				return err
			}
		}
		if i == f.RouteAt && r.Route != nil {
			r.routeRows(b, f, k)
		}
		if i == f.Split && f.Split > 0 {
			if err := r.experts(b, f, li, k, false); err != nil {
				r.res.ReleaseExperts()
				r.dropRows(f)
				return err
			}
		}
		j := i + 1 + max(f.Codes[i].join, f.Codes[i].chain)
		if j > hi {
			j = i + 1
		}
		if r.FaultWeight && slices.ContainsFunc(f.WReads, func(w int) bool { return w >= i && w < j }) {
			// Each row's first pick weighted by zero where a kernel reads
			// the weights.
			w := f.SelN / f.Rows
			for row := range k {
				b.Own[f.WSel][row*w] = 0
			}
		}
		if j == i+1 {
			r.dev.Call(c, &f.Codes[i])
			continue
		}
		r.dev.Calls(c, f.Codes[i:j])
		i = j - 1
	}
	r.res.ReleaseExperts()
	r.dropRows(f)
	return nil
}

// rows makes resident the rows k rows of b name of each row table form f
// gathers from.
func (r *Runner) rows(b *Bound, f *Form, k int) error {
	for _, t := range f.RowSels {
		if err := r.res.Rows(t.Role, b.Own[t.Own][:k*t.N]); err != nil {
			return err
		}
	}
	return nil
}

func (r *Runner) dropRows(f *Form) {
	if f.RowSplit > 0 {
		r.res.DropRows()
	}
}

// experts makes resident the experts n rows of b's selection pick, each once
// however many rows pick it -- the pager's fault path takes them so.
func (r *Runner) experts(b *Bound, f *Form, li, n int, count bool) error {
	k := f.SelN / max(f.Rows, 1)
	picks := b.Own[f.Sel][:n*k]
	ne := r.nExpert
	if r.FaultPicks && n > 1 {
		// The first row given another row's picks, with its own weights: the
		// first row whose picks differ, or the fault would change nothing.
		for j := 1; j < n; j++ {
			if !slices.Equal(picks[:k], picks[j*k:(j+1)*k]) {
				copy(picks[:k], picks[j*k:(j+1)*k])
				break
			}
		}
	}
	if r.Route != nil {
		r.route(b, f, li, n, k, picks, count && !b.Prompt)
	}
	if len(r.picked) < ne {
		r.picked = make([]bool, ne)
	}
	r.sel = slices.Grow(r.sel[:0], len(picks))
	for _, x := range picks {
		if int(x) >= ne {
			// No page: the pager names it.
			r.sel = append(r.sel, int32(x))
		} else if !r.picked[x] {
			r.picked[x] = true
			r.sel = append(r.sel, int32(x))
		}
	}
	other := int32(-1)
	if r.FaultExpert {
		// Another expert's page made resident and held than the first the
		// kernels read: one no row picks, where there is one.
		e := r.sel[0]
		for j := 1; j < ne && other < 0; j++ {
			if x := (e + int32(j)) % int32(ne); !r.picked[x] {
				other = x
			}
		}
	}
	for _, x := range r.sel {
		if int(x) < ne {
			r.picked[x] = false
		}
	}
	switch {
	case other >= 0:
		r.sel[0] = other
	case r.FaultExpert && len(r.sel) > 1:
		// Every expert is picked: the first is left out of what is held
		// resident, so the kernels read its sheet where the pager holds
		// nothing of it, or holds it evicted.
		r.sel = r.sel[1:]
	}
	return r.res.Experts(li, r.sel, count)
}

// routeRows copies the router's input rows and product of b's n rows out
// of its own buffers, where form f holds them (Form.RouteAt); nil where not.
func (r *Runner) routeRows(b *Bound, f *Form, n int) {
	rows := func(dst []float32, i, w int) []float32 {
		if i < 0 || w <= 0 || len(b.Own[i]) < n*w {
			return nil
		}
		src := unsafe.Slice((*float32)(unsafe.Pointer(unsafe.SliceData(b.Own[i]))), n*w)
		return append(dst[:0], src...)
	}
	r.routeIn = rows(r.routeIn, f.RouteIn, f.RouteW)
	r.routeOut = rows(r.routeOut, f.RouteOut, f.RouteE)
}

// route hands Route block li's call over n rows: their positions and picks,
// and the router's rows routeRows copied.
func (r *Runner) route(b *Bound, f *Form, li, n, k int, picks []uint32, step bool) {
	rt := &r.routed
	*rt = nn.Routed{Li: li, N: n, K: k, Step: step, Picks: picks}
	if len(b.Pos) >= 1+n {
		rt.Pos = b.Pos[1 : 1+n]
	}
	if f.RouteAt >= 0 {
		if len(r.routeIn) == n*f.RouteW {
			rt.In, rt.Width = r.routeIn, f.RouteW
		}
		if len(r.routeOut) == n*f.RouteE {
			rt.Out, rt.E = r.routeOut, f.RouteE
		}
	}
	r.routeIn, r.routeOut = r.routeIn[:0], r.routeOut[:0]
	r.Route(rt)
}

// Stash saves (save) or loads the values crossing form f's last history
// write of call c's rows, own the call's, between a bidirectional run's two
// passes.
func (r *Runner) Stash(f *Form, own [][]uint32, c int, save bool) {
	at := 0
	for _, i := range f.Cross {
		at += len(own[i]) * c
	}
	for _, i := range f.Cross {
		n := len(own[i])
		if end := at + n; len(r.stash) < end {
			r.stash = append(r.stash, make([]uint32, end-len(r.stash))...)
		}
		if save {
			copy(r.stash[at:at+n], own[i])
		} else {
			copy(own[i], r.stash[at:at+n])
		}
		at += n
	}
}

func containsInt(s []int, v int) bool {
	for _, x := range s {
		if x == v {
			return true
		}
	}
	return false
}

// picksDiffer is ErrPicksDiffer's type.
type picksDiffer string

func (e picksDiffer) Error() string { return string(e) }

// ErrPicksDiffer is Runner.Form's error where the selection a block's codes
// make differs from Runner.Want: the selection given in its place was made
// over other numbers, and splitting it would count an expert twice or not
// at all.
const ErrPicksDiffer picksDiffer = "cpudev: the block's selection differs from the one given in place of it"
