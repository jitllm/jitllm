package composer

import (
	"fmt"
	"slices"
	"sync"
	"time"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// Request is what a runtime call site asks the composer to form: a slice of
// a block's graph, its weights' storage formats, the rotaries its tables are
// named from, the step's shape and the device.
type Request struct {
	Graph    *graph.Graph
	Part     PartKind
	Formats  map[jlm.Role]jlm.Type
	Rotaries []graph.Rotary
	Step     Step
	Device   Device
	// History is the layout of the pools the slice's history ops write and
	// read: the call site's, addressed as it is.
	History History
	// More is the layout of the block's other histories, history h at
	// More[h-1] (graph.StateRef.Hist).
	More []History
	// Bound is the layout of the histories of other blocks the block reads
	// past those it binds at their indices (graph.Graph.ReadsMore): read j
	// at Bound[j], its tables at instance 1+len(More)+j.
	Bound []History
	// Paged is each bank the call site holds in pages: the sheets it holds of
	// it, reached through the step's table "experts", one word an expert
	// naming the sheet that holds it. A bank it does not name is held whole.
	Paged map[jlm.Role]int
	// Strides is each bank whose sheets lie further apart than they pack:
	// the words from one sheet's start to the next's, the same in every
	// plane (a bank in the host's expert pages, a page apart).
	Strides map[jlm.Role]int
	// Tables is each weight the call site holds as a row table: its rows
	// are read in for the indices the launches before its first reader
	// wrote, between those launches.
	Tables []jlm.Role
	// Apart says the graph's inputs and outputs are buffers of their own,
	// each the caller's: no output takes another value's storage, and no
	// value an input's. A block's residual is one buffer, its input's and
	// its output's.
	Apart bool
}

// Form is req's kernels in launch order, and the Key they are cached under:
// the slice decomposed, generated, passed and lowered as a model's part is
// (Kernels, Lower), once per Key. What it cannot form is an error naming the
// op and the slice's shape, remembered as the kernels are. The codes are
// shared by every request of the Key and are not the caller's to change.
// Requests of different Keys form side by side; one whose Key another call
// is forming waits for that call.
func (r *Registry) Form(req Request) (Key, []Code, error) {
	if req.Graph == nil {
		return 0, nil, fmt.Errorf("jit: a request with no graph")
	}
	key, words, err := r.keyOf(req)
	if err != nil {
		return 0, nil, err
	}
	c := r.cache
	if c == nil {
		codes, err := r.form(req)
		return key, codes, err
	}
	c.mu.Lock()
	if f, ok := c.m[key]; ok {
		c.mu.Unlock()
		if !slices.Equal(f.words, words) {
			return 0, nil, fmt.Errorf("jit: two requests share the key %#x", key)
		}
		<-f.done
		return key, f.codes, f.err
	}
	f := &formed{words: words, done: make(chan struct{}), err: fmt.Errorf("jit: the formation of key %#x did not finish", key)}
	c.m[key] = f
	c.n++
	c.mu.Unlock()
	if r.here != nil {
		r.here.Add(1)
	}
	defer close(f.done)
	c.enter()
	defer c.leave()
	t0 := time.Now()
	f.codes, f.err = r.form(req)
	c.forming.Add(int64(time.Since(t0)))
	return key, f.codes, f.err
}

// Forget drops the formations of keys from r's cache, each one that has
// finished: a later request of one forms it afresh. A formation still
// under way stays.
func (r *Registry) Forget(keys ...Key) {
	if r.cache == nil {
		return
	}
	r.cache.mu.Lock()
	defer r.cache.mu.Unlock()
	for _, k := range keys {
		f, ok := r.cache.m[k]
		if !ok {
			continue
		}
		select {
		case <-f.done:
			delete(r.cache.m, k)
		default:
		}
	}
}

// Formed is the requests r and the registries sharing its cache formed
// afresh rather than found: the composer's runs. A phase that must compose
// nothing holds it unchanged.
// Cached is the forms r's cache holds, those under way among them.
func (r *Registry) Cached() int {
	if r.cache == nil {
		return 0
	}
	r.cache.mu.Lock()
	defer r.cache.mu.Unlock()
	return len(r.cache.m)
}

func (r *Registry) Formed() int64 {
	if r.cache == nil {
		return 0
	}
	r.cache.mu.Lock()
	defer r.cache.mu.Unlock()
	return r.cache.n
}

func (r *Registry) form(req Request) ([]Code, error) {
	ks, codes, err := r.formRagged(req)
	if err != nil {
		return nil, err
	}
	if alternated(req) {
		bs, err := r.bands(ks, req)
		if err != nil {
			return nil, err
		}
		// Each band forms on its own, side by side; their codes join in
		// band order.
		bands := make([][]PartCode, len(bs))
		errs := make([]error, len(bs))
		formed := make([]bool, len(bs))
		var wg sync.WaitGroup
		for i, b := range bs {
			if b.vec == 0 && req.Device.Tile.Rows > 0 {
				continue // the caller's tile is the matrix unit's at every call
			}
			br := req
			if b.vec > 0 {
				br.Device.SplitRows = b.upto
				if i > 0 {
					br.Device.SplitPast = bs[i-1].upto
				}
				br.Device.Matrix, br.Device.Tile, br.Device.RowTile, br.Device.OutTile = [3]int{}, MatrixTile{}, b.vec, b.out
			} else {
				br.Device.Tile = b.tile
			}
			formed[i] = true
			wg.Go(func() { _, bands[i], errs[i] = r.formRagged(br) })
		}
		wg.Wait()
		for i := len(bs) - 1; i >= 0; i-- {
			if errs[i] != nil {
				return nil, errs[i]
			}
			if formed[i] {
				codes = alternatives(bands[i], codes, bs[i].upto)
			}
		}
	}
	out := make([]Code, len(codes))
	for i, c := range codes {
		out[i] = c.Code
	}
	return out, nil
}

// raggedRows is the fewest rows a step of a sequence a row carries: two
// sessions' tokens, the least a joint step steps together.
const raggedRows = 2

// formRagged is req's codes formed one way, and on a card at a step of a
// sequence a row wider than raggedRows, its split ranges' partitions sized
// for raggedRows at calls of at most that many rows (Device.SplitRows): a
// joint step of few sessions fills the card rather than running the
// capacity's partitions in order.
// The two forms are formed side by side.
func (r *Registry) formRagged(req Request) ([]*Kernel, []PartCode, error) {
	if req.Device.Kind != DeviceGPU || req.Step.Seqs != 0 || req.Step.Rows <= raggedRows ||
		req.Device.SplitRows > 0 && req.Device.SplitRows <= raggedRows {
		return r.formCodes(req)
	}
	br := req
	br.Device.SplitRows, br.Device.SplitPast = raggedRows, 0
	var bc []PartCode
	var berr error
	var wg sync.WaitGroup
	wg.Go(func() { _, bc, berr = r.formCodes(br) })
	ks, codes, err := r.formCodes(req)
	wg.Wait()
	if err != nil {
		return ks, codes, err
	}
	if berr != nil {
		return nil, nil, berr
	}
	return ks, alternatives(bc, codes, raggedRows), nil
}

// formCodes is req's codes formed one way, and the kernels they lower.
func (r *Registry) formCodes(req Request) ([]*Kernel, []PartCode, error) {
	prof, ok := r.profiles[req.Device.Kind]
	if !ok {
		return nil, nil, fmt.Errorf("jit: no profile for %s", req.Device.Kind)
	}
	prof = prof.on(req.Device)
	var pre []*Kernel
	ks, err := r.formAgain(req, prof, nil, nil, &pre)
	if err != nil {
		return nil, nil, err
	}
	t0 := time.Now()
	codes, err := r.Lower(ks, req.Device)
	r.cache.clock("lower", time.Since(t0))
	if err == nil {
		r.callWork(ks, codes, req)
		var induced map[KernelAt]bool
		ks, codes, induced = r.induced(req, prof, pre, ks, codes)
		codes, err = r.untailed(req, prof, ks, codes, induced)
	}
	return ks, codes, err
}

// induced is ks and codes, their lowering, with each kernel that kept a
// scalar loop's iteration in a general register and spilled formed again
// carrying it as a vector word (Kernel.Induced) where that spills less,
// and the kernels formed so: an iteration a general register holds leaves
// the kernel's other words one register fewer. The choice is each kernel's
// own, so no kernel spills more than the form that carries every iteration.
// pre is ks before the passes from Induction on (Profile.fromInduction):
// where it is, only the spilled kernels walk those passes again, each run
// of them alone, and are spliced in where they spill less; elsewhere the
// request is formed again.
func (r *Registry) induced(req Request, prof Profile, pre, ks []*Kernel, codes []PartCode) ([]*Kernel, []PartCode, map[KernelAt]bool) {
	if len(codes) != len(ks) {
		return ks, codes, nil
	}
	spilled := map[KernelAt]bool{}
	for i, k := range ks {
		if k.Kept && codes[i].Code.Regs.Stack > 0 {
			spilled[k.at()] = true
		}
	}
	if len(spilled) == 0 {
		return ks, codes, nil
	}
	if _, tail, ok := prof.fromInduction(); ok && pre != nil {
		if ks2, codes2, less, ok := r.rewalked(req, tail, pre, ks, codes, spilled); ok {
			if len(less) > 0 {
				r.callWork(ks2, codes2, req)
			}
			return ks2, codes2, less
		}
	}
	ks2, codes2, ok := r.lowerAgain(req, prof, spilled)
	if !ok {
		return ks, codes, nil
	}
	kept, again := stacksAt(ks, codes, spilled), stacksAt(ks2, codes2, spilled)
	less := map[KernelAt]bool{}
	for at := range spilled {
		if again[at] < kept[at] {
			less[at] = true
		}
	}
	switch len(less) {
	case 0:
		return ks, codes, nil
	case len(spilled):
	default:
		if ks2, codes2, ok = r.lowerAgain(req, prof, less); !ok {
			return ks, codes, nil
		}
	}
	r.callWork(ks2, codes2, req)
	return ks2, codes2, less
}

// rewalked is ks and codes with the kernels at spilled walked again from
// pre, ks before tail's passes, carrying their iterations (Kernel.Induced),
// lowered, and spliced in at each place whose kernels spill less so, and
// those places; false where a place's runs of kernels in pre and in ks do
// not pair up, or a walk or a lowering fails. Each run walks alone: the
// kernels tail makes of a run are the run's place's, in order.
func (r *Registry) rewalked(req Request, tail Profile, pre, ks []*Kernel, codes []PartCode, spilled map[KernelAt]bool) ([]*Kernel, []PartCode, map[KernelAt]bool, bool) {
	from, to := placeRuns(pre, spilled), placeRuns(ks, spilled)
	if len(from) != len(to) {
		return nil, nil, nil, false
	}
	walkedKs := make([][]*Kernel, len(from))
	walkedCodes := make([][]PartCode, len(from))
	again := map[KernelAt]int{}
	for i, run := range from {
		if run.at != to[i].at {
			return nil, nil, nil, false
		}
		var in []*Kernel
		for _, k := range pre[run.lo:run.hi] {
			c := k.clone()
			c.Induced = true
			in = append(in, c)
		}
		out, err := tail.counted(in, req.Device, r.cache, r.fan)
		if err != nil {
			return nil, nil, nil, false
		}
		t0 := time.Now()
		cs, err := r.Lower(out, req.Device)
		r.cache.clock("lower", time.Since(t0))
		if err != nil || len(cs) != len(out) {
			return nil, nil, nil, false
		}
		walkedKs[i], walkedCodes[i] = out, cs
		for _, c := range cs {
			again[run.at] += c.Code.Regs.Stack
		}
	}
	kept := stacksAt(ks, codes, spilled)
	less := map[KernelAt]bool{}
	for at := range spilled {
		if again[at] < kept[at] {
			less[at] = true
		}
	}
	if len(less) == 0 {
		return ks, codes, nil, true
	}
	var ks2 []*Kernel
	var codes2 []PartCode
	at := 0
	for i, run := range to {
		if !less[run.at] {
			continue
		}
		ks2, codes2 = append(ks2, ks[at:run.lo]...), append(codes2, codes[at:run.lo]...)
		ks2, codes2 = append(ks2, walkedKs[i]...), append(codes2, walkedCodes[i]...)
		at = run.hi
	}
	ks2, codes2 = append(ks2, ks[at:]...), append(codes2, codes[at:]...)
	return ks2, codes2, less, true
}

// placeRun is a run of consecutive kernels at one place, ks[lo:hi].
type placeRun struct {
	at     KernelAt
	lo, hi int
}

// placeRuns is ks's runs of consecutive kernels at a place of at, in order.
func placeRuns(ks []*Kernel, at map[KernelAt]bool) []placeRun {
	var runs []placeRun
	for i, k := range ks {
		a := k.at()
		if !at[a] {
			continue
		}
		if n := len(runs); n > 0 && runs[n-1].at == a && runs[n-1].hi == i {
			runs[n-1].hi = i + 1
			continue
		}
		runs = append(runs, placeRun{at: a, lo: i, hi: i + 1})
	}
	return runs
}

// lowerAgain is req formed again with the kernels at induced carrying their
// scalar loops' iterations (Kernel.Induced), and its lowering.
func (r *Registry) lowerAgain(req Request, prof Profile, induced map[KernelAt]bool) ([]*Kernel, []PartCode, bool) {
	ks, err := r.formAgain(req, prof, nil, induced, nil)
	if err != nil {
		return nil, nil, false
	}
	t0 := time.Now()
	codes, err := r.Lower(ks, req.Device)
	r.cache.clock("lower", time.Since(t0))
	return ks, codes, err == nil && len(codes) == len(ks)
}

// stacksAt is the stack operands of codes, the lowering of ks, summed by
// the place of each kernel in at.
func stacksAt(ks []*Kernel, codes []PartCode, at map[KernelAt]bool) map[KernelAt]int {
	n := map[KernelAt]int{}
	for i, k := range ks {
		if a := k.at(); at[a] {
			n[a] += codes[i].Code.Regs.Stack
		}
	}
	return n
}

// callWork marks codes, the lowering of ks, with their calls' work at
// req's step and whether that makes them long on req's device.
func (r *Registry) callWork(ks []*Kernel, codes []PartCode, req Request) {
	if r.CallWork == nil || len(codes) != len(ks) {
		return
	}
	t0 := time.Now()
	for i, k := range ks {
		c := &codes[i].Code
		if c.Lowered.CPU == nil {
			continue
		}
		c.CallWork = r.CallWork(k, req.Step, req.Device)
		c.Long = req.Device.LongCall > 0 && c.CallWork >= req.Device.LongCall
	}
	r.cache.clock("callwork", time.Since(t0))
}

// FormKernels is req's final IR beside its codes, code i kernel i's
// lowering, formed afresh: what a measurement of the codes divides by what
// the kernels count.
func (r *Registry) FormKernels(req Request) ([]*Kernel, []Code, error) {
	if req.Graph == nil {
		return nil, nil, fmt.Errorf("jit: a request with no graph")
	}
	ks, err := r.formKernels(req)
	if err != nil {
		return nil, nil, err
	}
	codes, err := r.Lower(ks, req.Device)
	if err != nil {
		return nil, nil, err
	}
	if len(codes) != len(ks) {
		return nil, nil, fmt.Errorf("jit: %d kernels lowered to %d codes", len(ks), len(codes))
	}
	out := make([]Code, len(codes))
	for i, c := range codes {
		out[i] = c.Code
	}
	return ks, out, nil
}

// formKernels is a request's final IR: its ops decomposed and generated, the
// device's passes run.
func (r *Registry) formKernels(req Request) ([]*Kernel, error) {
	prof, ok := r.profiles[req.Device.Kind]
	if !ok {
		return nil, fmt.Errorf("jit: no profile for %s", req.Device.Kind)
	}
	return r.formWith(req, prof.on(req.Device), nil)
}

// untailed is codes, the lowering of ks, or the request formed again with
// its tailed kernels' tail accesses counting (Kernel.Tailed), whichever
// spills less: a base taken past the tails holds a register through the
// loop around, which pays where it keeps the walk off the stack and costs
// where the loop had no register to spare.
func (r *Registry) untailed(req Request, prof Profile, ks []*Kernel, codes []PartCode, induced map[KernelAt]bool) ([]PartCode, error) {
	tailed := map[KernelAt]bool{}
	for _, k := range ks {
		if k.Tailed {
			tailed[k.at()] = true
		}
	}
	if len(tailed) == 0 || stackRefs(codes) == 0 {
		return codes, nil
	}
	ks2, err := r.formAgain(req, prof, tailed, induced, nil)
	if err != nil {
		return codes, nil
	}
	t0 := time.Now()
	codes2, err := r.Lower(ks2, req.Device)
	r.cache.clock("lower", time.Since(t0))
	if err != nil || stackRefs(codes2) >= stackRefs(codes) {
		return codes, nil
	}
	r.callWork(ks2, codes2, req)
	return codes2, nil
}

// stackRefs is the spills of codes, every stack operand of every code.
func stackRefs(codes []PartCode) int {
	n := 0
	for _, c := range codes {
		n += c.Code.Regs.Stack
	}
	return n
}

// formWith is formKernels through the passes of prof, the kernels at
// untailed formed with their tail accesses counting (Kernel.Untailed).
func (r *Registry) formWith(req Request, prof Profile, untailed map[KernelAt]bool) ([]*Kernel, error) {
	return r.formAgain(req, prof, untailed, nil, nil)
}

// formAgain is formWith with the kernels at induced formed carrying their
// scalar loops' iterations as vector words (Kernel.Induced). Where pre is
// set and prof's passes from Induction on each walk a kernel alone, *pre is
// a copy of the kernels before those passes (Registry.induced).
func (r *Registry) formAgain(req Request, prof Profile, untailed, induced map[KernelAt]bool, pre *[]*Kernel) ([]*Kernel, error) {
	head, tail, split := prof.fromInduction()
	split = split && pre != nil
	sp := newExprSplit()
	for at := range untailed {
		sp.untailed[at] = true
	}
	var ks []*Kernel
	for {
		c := r.context(req.Graph, req.Part, req.Formats, req.Rotaries, req.Step, req.Device)
		c.History, c.More, c.Bound, c.split, c.Paged, c.Strides, c.Tables = req.History, req.More, req.Bound, sp, req.Paged, req.Strides, req.Tables
		prims, err := r.decomposeOps(c, 0)
		if err != nil {
			return nil, fmt.Errorf("jit: cannot form %s at %d rows on %s: %w", slice(req.Graph), req.Step.Rows, req.Device.Kind, err)
		}
		ks = nil
		for _, p := range prims {
			k, err := generate(p)
			if err != nil {
				return nil, fmt.Errorf("jit: cannot form %s: %w", slice(req.Graph), err)
			}
			k.Part, k.Unfused, k.Unjam, k.Unpaired, k.Unwide, k.Uncursored, k.Unstreamed, k.Unsplit = req.Part, sp.unfused[k.Of], sp.unjammed[k.Of], sp.unpaired[k.Of], sp.unwide[k.at()], sp.uncursored[k.Of], sp.unstreamed[k.at()], sp.unsplit[k.Of]
			k.Crowded, k.Folds, k.Unvector, k.Uninit = sp.crowded[k.at()], foldsAPass(p), sp.unvector[k.Of], sp.uninit[k.at()]
			k.Sweep, k.Op = p.Sweep, p.Op
			k.Unrolls, k.Uninduced = sp.unrolls[k.at()], sp.uninduced[k.at()]
			k.Copied, k.Untailed, k.Induced = sp.copied[k.at()], sp.untailed[k.at()], induced[k.at()]
			k.Apart = req.Apart
			k.Own = k.ownWrites()
			k.Capacity = liveOf(p, req.Step, req.Graph)
			ks = append(ks, k)
		}
		if split {
			ks, err = head.counted(ks, req.Device, r.cache, r.fan)
			if err == nil {
				*pre = make([]*Kernel, len(ks))
				for i, k := range ks {
					(*pre)[i] = k.clone()
				}
				ks, err = tail.counted(ks, req.Device, r.cache, r.fan)
			}
		} else {
			ks, err = prof.counted(ks, req.Device, r.cache, r.fan)
		}
		if sp.splitRefused(err) {
			continue
		}
		if err != nil {
			return nil, err
		}
		return ks, nil
	}
}

// slice names a request's graph by its ops, for an error.
func slice(g *graph.Graph) string {
	s := ""
	for i, o := range g.Ops {
		if i > 0 {
			s += "+"
		}
		s += o.Kind.String()
	}
	return s
}

// liveOf is the capacity in rows a primitive of a step of several rows is
// formed for, its leading axis the step's rows or a grid of them: a call
// runs the rows its table states (tableCall), at most these
// (Kernel.Capacity) -- a GPU's launch held to them (CallRows), a CPU's calls
// (RowCalls) -- and a grid's live rows are the call's in proportion. 0 for a
// one-row step's, whose form is decode's, for a scan's, whose launch is its
// state rows and whose trips are the step's rows, and for one whose leading
// axis only measures as many (Facts.Whole).
func liveOf(p Prim, s Step, g *graph.Graph) int {
	if s.Rows < 2 || len(p.Shape) == 0 || p.Kind == PrimScan || p.Facts.Whole {
		return 0
	}
	if p.Shape[0] == s.Rows || rowGrid(p, s.Rows, g) {
		return s.Rows
	}
	return 0
}

// rowGrid says p's leading axis is a value's own rows (graph.Value.Rows)
// that a strided op made of the step's, each of several of them -- a fold's,
// a regroup's, a pool's -- so a call's live rows reach its rows in
// proportion. A value of one row, or of rows that do not divide the step's
// (a dropped class row's), keeps every row.
func rowGrid(p Prim, rows int, g *graph.Graph) bool {
	r := p.Shape[0]
	if g == nil || r < 2 || r >= rows || rows%r != 0 {
		return false
	}
	for _, o := range append([]Operand{p.Out}, p.In...) {
		if o.Kind == OperandValue && int(o.Value) < len(g.Values) && g.Values[o.Value].Rows == r {
			return true
		}
	}
	for _, v := range p.Facts.From {
		if int(v) < len(g.Values) && g.Values[v].Rows == r {
			return true
		}
	}
	return false
}
