package composer

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/graph"
)

// TestComposedCPUScalarIterationStaysScalar runs, on the CPU, a reduction
// whose scalar loop's iteration an address reads and a compare reads as
// data -- each word's rank among the equal words before it, counted in
// blocks of 32 (a block's count before it, then its own block's) -- and
// holds every live word's rank to Go's count, a guard past the output.
func TestComposedCPUScalarIterationStaysScalar(t *testing.T) {
	gateComposedCPUScalarIterationStaysScalar(t, hostArm())
}

func gateComposedCPUScalarIterationStaysScalar(t *testing.T, cpuOn cpuArm) {
	const guard, E, BQ = 16, 4, 32
	U := ir.U32
	rng := rand.New(rand.NewSource(5))
	ran, kept := 0, 0
	for _, sh := range [][2]int{{1, 1}, {5, 5}, {31, 20}, {32, 32}, {33, 33}, {40, 17}, {64, 64}, {97, 50}} {
		Q, live := sh[0], sh[1]
		nb := (Q + BQ - 1) / BQ
		keys := make([]uint32, Q)
		for i := range keys {
			keys[i] = uint32(rng.Intn(E))
		}
		// before[b][e] is expert e's words in the blocks before block b.
		before := make([]uint32, nb*E)
		for b := 1; b < nb; b++ {
			for e := range E {
				before[b*E+e] = before[(b-1)*E+e]
			}
			for _, k := range keys[(b-1)*BQ : b*BQ] {
				before[b*E+int(k)]++
			}
		}
		want := make([]uint32, Q)
		for s, k := range keys {
			for _, o := range keys[:s] {
				if o == k {
					want[s]++
				}
			}
		}
		var x exprs
		s, i := x.coord(0), x.coord(1)
		less := func(a, b int) int { return x.op(OpLess, ir.Pred, a, b) }
		same := func(a, b int) int { return x.sel(U, less(a, b), x.u(0), x.sel(U, less(b, a), x.u(0), x.u(1))) }
		b := x.op(OpDiv, U, s, x.u(BQ))
		at := x.op(OpAdd, U, x.op(OpMul, U, b, x.u(BQ)), i)
		// A word past the call's live ones is keyed E, no word's.
		n := x.op(OpMin, U, x.op(OpMax, U, x.load(2, x.u(0)), x.u(1)), x.u(uint32(Q)))
		key := func(j int) int { return x.sel(U, less(j, n), x.op(OpMin, U, x.load(0, j), x.u(E-1)), x.u(E)) }
		ks := key(s)
		kt := key(x.op(OpMin, U, at, x.u(uint32(Q-1))))
		within := x.sel(U, less(at, s), same(ks, kt), x.u(0))
		x.op(OpAdd, U, within, x.sel(U, less(i, x.u(1)), x.at(1, []int{nb, E}, b, x.op(OpMin, U, ks, x.u(E-1))), x.u(0)))
		g := &graph.Graph{Values: []graph.Value{{Name: "k", Width: Q, Elem: graph.ElemU32}, {Name: "before", Width: nb * E, Elem: graph.ElemU32}, {Name: "o", Width: Q, Elem: graph.ElemU32}}}
		p := Prim{Kind: PrimReduce, Shape: []int{Q, BQ}, Combine: OpAdd, Type: U, Expr: x.e,
			In:    []Operand{{Kind: OperandValue, Value: 0, Name: "k", Elem: U}, {Kind: OperandValue, Value: 1, Name: "before", Elem: U}, TableCall.op()},
			Out:   Operand{Kind: OperandValue, Value: 2, Name: "o", Elem: U, Out: true},
			Facts: Facts{Extents: map[int]int{0: Q, 1: nb * E, 2: 1}}}
		for _, induced := range []bool{false, true} {
			got := make([]uint32, Q+guard)
			for j := range got {
				got[j] = 0xdeadbeef
			}
			if runRefusedPrim(t, cpuOn, p, g, map[string][]uint32{"k": keys, "before": before, "o": got, TableCall.op().Name: {uint32(live)}}, induced) {
				kept++
			}
			name := fmt.Sprintf("%d words, %d live, induced %v", Q, live, induced)
			for j := range live {
				if got[j] != want[j] {
					t.Errorf("%s: word %d's rank is %d, want %d", name, j, got[j], want[j])
					break
				}
			}
			for j, w := range got[Q:] {
				if w != 0xdeadbeef {
					t.Errorf("%s: guard word %d past the output is %#x", name, j, w)
					break
				}
			}
			ran++
		}
	}
	if kept == 0 {
		t.Fatal("no width's induced kernel was refused for an iteration in lanes: the gate does not reach the shape it is for")
	}
	t.Logf("%d widths and forms ranked, %d formed again with their iterations kept", ran, kept)
}

// runRefusedPrim is runCPUPrim with a refusal answered as the registry
// answers it (exprSplit.splitRefused), its kernel formed with its scalar
// loops' iterations induced where induced (Kernel.Induced, the form a spill
// is formed again in), reporting whether the refusal formed it again with
// them kept.
func runRefusedPrim(t *testing.T, cpuOn cpuArm, p Prim, g *graph.Graph, bufs map[string][]uint32, induced bool) bool {
	t.Helper()
	dev := Device{Kind: DeviceCPU, Slots: 6, Lanes: 8, ISA: uint64(cpuOn.tg.Features().ISA()), ExactDiv: true}
	reg, sp := Default(), newExprSplit()
	for {
		k, err := generate(p)
		if err != nil {
			t.Fatal(err)
		}
		k.Apart, k.Uninduced, k.Induced = true, sp.uninduced[k.at()], induced
		ks, err := reg.Profile(DeviceCPU).on(dev).run([]*Kernel{k}, dev)
		if sp.splitRefused(err) {
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		pcs, err := reg.Lower(ks, dev)
		if err != nil {
			t.Fatal(err)
		}
		var codes []Code
		for _, c := range pcs {
			codes = append(codes, c.Code)
		}
		if err := runCPUCalls(cpuOn, codes, g, bufs); err != nil {
			t.Fatal(err)
		}
		return k.Uninduced
	}
}
