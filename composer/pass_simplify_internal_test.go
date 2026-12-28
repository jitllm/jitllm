package composer

import (
	"reflect"
	"slices"
	"sync"
	"testing"
	"unsafe"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestRemovingALoopMovesItsInnerLoopsToItsParent removes a loop of one trip
// listed before its parent, as a strip-mined tail's copies are: its inner
// loop and its store move to that parent, numbered as it is after the
// removal.
func TestRemovingALoopMovesItsInnerLoopsToItsParent(t *testing.T) {
	k := &Kernel{Name: "loops", Space: []int{1}, Loops: []Loop{
		{Trip: 4, Parent: -1},
		{Trip: 1, Parent: 2},
		{Trip: 8, Parent: 0},
		{Trip: 2, Parent: 1},
	}}
	v := k.add(Node{Op: OpConst, Type: ir.F32, Imm: 1})
	k.Bufs = append(k.Bufs, Buf{Kind: BufOut, Elem: ir.F32, Operand: Operand{Kind: OperandScratch, Name: "out"}, Shape: []int{1}})
	k.Stores = append(k.Stores, Store{Buf: 0, Val: v, At: 1, Ax: []int{k.u32(0)}})
	if !k.dropUnitLoops() {
		t.Fatal("the loop of one trip was not removed")
	}
	want := []int{-1, 0, 1}
	for i, l := range k.Loops {
		if l.Parent != want[i] {
			t.Errorf("loop %d's parent is %d, want %d", i, l.Parent, want[i])
		}
	}
	if k.Stores[0].At != 1 {
		t.Errorf("the removed loop's store is at loop %d, want its parent, 1", k.Stores[0].At)
	}
}

// TestALoopKeptAtOneTripStays holds dropUnitLoops to a loop of one trip that
// is Kept: it stays a loop, its store in it.
func TestALoopKeptAtOneTripStays(t *testing.T) {
	k := &Kernel{Name: "kept", Space: []int{1}, Loops: []Loop{
		{Trip: 4, Parent: -1},
		{Trip: 1, Parent: 0, Kept: true},
	}}
	v := k.add(Node{Op: OpConst, Type: ir.F32, Imm: 1})
	k.Bufs = append(k.Bufs, Buf{Kind: BufOut, Elem: ir.F32, Operand: Operand{Kind: OperandScratch, Name: "out"}, Shape: []int{1}})
	k.Stores = append(k.Stores, Store{Buf: 0, Val: v, At: 1, Ax: []int{k.u32(0)}})
	k.dropUnitLoops()
	if len(k.Loops) != 2 || !k.Loops[1].Kept || k.Stores[0].At != 1 {
		t.Fatalf("the kept loop of one trip was removed: loops %+v, store at %d", k.Loops, k.Stores[0].At)
	}
}

// TestRemovingALoopKeepsALoadPinnedToALaterLoop removes a loop of one trip
// before a loop a load is pinned to (Node.At, 1 + the loop): the load stays
// in that loop, numbered as it is after the removal.
func TestRemovingALoopKeepsALoadPinnedToALaterLoop(t *testing.T) {
	k := &Kernel{Name: "pinned", Space: []int{1}, Loops: []Loop{
		{Trip: 1, Parent: -1},
		{Trip: 4, Parent: -1},
	}}
	k.Bufs = append(k.Bufs, Buf{Kind: BufIn, Elem: ir.F32, Operand: Operand{Kind: OperandScratch, Name: "in"}, Shape: []int{1}})
	ld := k.add(Node{Op: OpLoad, Type: ir.F32, Buf: 0, A: k.u32(0), At: 2})
	if !k.dropUnitLoops() {
		t.Fatal("the loop of one trip was not removed")
	}
	if got := k.Nodes[ld].At; got != 1 {
		t.Errorf("the load is pinned to loop %d, want 0", got-1)
	}
}

// settleRequests are forms whose runs meet Simplify on kernels it settled:
// sampler draws on the CPU and matrix-vector products on a card.
func settleRequests() []Request {
	var reqs []Request
	for _, c := range []graph.SampleCut{{}, {Prob: true}, {TopK: true}, {Typical: true}} {
		c.NVocab = 300
		reqs = append(reqs, Request{Graph: c.Build(), Formats: map[jlm.Role]jlm.Type{}, Step: Step{Rows: 1, Page: 64, Keys: 1},
			Device: cpuDevice(hostArm())})
	}
	for _, w := range []int{64, 192} {
		for _, rows := range []int{1, 4} {
			req := keyRequest()
			req.Graph, req.Step.Rows = graph.MatVec(jlm.RoleOutput, w, 256), rows
			reqs = append(reqs, req)
		}
	}
	return reqs
}

// everySimplify is a Simplify the walk does not know for one, so it walks
// every kernel, settled or not.
type everySimplify struct{ s Simplify }

func (e everySimplify) Name() string { return e.s.Name() }

func (e everySimplify) Apply(ks []*Kernel, d Device) ([]*Kernel, error) {
	return applyKernels(e, ks, d)
}

func (e everySimplify) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) { return e.s.Kernel(k, d) }

// TestASettledKernelIsNotSimplifiedAgain forms requests whose walks leave
// out a Simplify on a kernel a Simplify settled (formCache.settled) and
// requires their codes to be those a registry forms whose Simplify walks
// every kernel: a Simplify finds nothing to change in what it made, nor in
// what it found nothing to change in, while no pass changed it.
func TestASettledKernelIsNotSimplifiedAgain(t *testing.T) {
	every := Default()
	for kind := range every.profiles {
		p := every.Profile(kind)
		p.Passes = slices.Clone(p.Passes)
		for i, x := range p.Passes {
			if s, ok := x.(Simplify); ok {
				p.Passes[i] = everySimplify{s}
			}
		}
		every.SetProfile(kind, p)
	}
	r := Default()
	for i, req := range settleRequests() {
		_, want, err := every.Form(req)
		if err != nil {
			t.Fatal(err)
		}
		_, got, err := r.Form(req)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("request %d: the codes with settled kernels left out differ from those every Simplify walks", i)
		}
	}
	if every.cache.settled.Load() != 0 {
		t.Fatalf("the registry that walks every Simplify left out %d", every.cache.settled.Load())
	}
	n := r.cache.settled.Load()
	if n == 0 {
		t.Fatal("no Simplify was left out: the gate saw no settled kernel")
	}
	t.Logf("%d Simplify passes left out", n)
}

// honestPass is p, holding a kernel p reports it changed nothing of to be
// as it came, word for word (walkKernel leaves a Simplify out on that), and
// telling lied where it is not. Its fields are functions: a registry's key
// reads a function as its code.
type honestPass struct {
	p     KernelPass
	words func(*Kernel) []uint64
	lied  func(pass string)
}

func (h honestPass) Name() string { return h.p.Name() }

func (h honestPass) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(h, ks, d) }

func (h honestPass) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	before := h.words(k)
	ns, changed, err := h.p.Kernel(k, d)
	if err == nil && !changed && !slices.Equal(before, h.words(k)) {
		h.lied(h.p.Name())
	}
	return ns, changed, err
}

// TestAPassThatChangesNothingLeavesItsKernel walks the requests with every
// kernel pass the profiles hold behind honestPass: none may change a kernel
// in place and report it changed nothing, but in its Reach, which Reaches
// sets in place and only the codes read.
func TestAPassThatChangesNothingLeavesItsKernel(t *testing.T) {
	plan, err := planWords(reflect.TypeFor[Kernel](), map[reflect.Type]*wordPlan{},
		map[string]bool{"vwords": true, "serial": true, "fanned": true, "fan": true, "Reach": true}, false)
	if err != nil {
		t.Fatal(err)
	}
	words := func(k *Kernel) []uint64 { return plan.put(nil, unsafe.Pointer(k), nil) }
	var mu sync.Mutex
	lies := map[string]int{}
	lied := func(pass string) {
		mu.Lock()
		lies[pass]++
		mu.Unlock()
	}
	r := Default()
	r.cache = nil
	held := 0
	for kind := range r.profiles {
		p := r.Profile(kind)
		p.Passes = slices.Clone(p.Passes)
		for i, x := range p.Passes {
			switch x.(type) {
			case RowTiles, Matrix, Split, SplitRange, SplitExtreme, GroupExtreme, Flash, Affine:
				// Read by their types elsewhere.
				continue
			}
			if k, ok := x.(KernelPass); ok {
				p.Passes[i] = honestPass{k, words, lied}
				held++
			}
		}
		r.SetProfile(kind, p)
	}
	if held == 0 {
		t.Fatal("no kernel pass was held to its word: the gate proved nothing")
	}
	for _, req := range settleRequests() {
		if _, _, err := r.Form(req); err != nil {
			t.Fatal(err)
		}
	}
	for pass, n := range lies {
		t.Errorf("%s changed %d kernel(s) it reports it changed nothing of", pass, n)
	}
	t.Logf("%d kernel passes held to their word", held)
}
