package composer

import (
	"math"
	"math/rand"
	"testing"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/oracle"
)

// TestHalfViewReachesItsSourcesBytes holds a binary16 and a bfloat16 view
// of a buffer of words to the bytes its source reaches, whether the source
// states an extent, a shape or its words; and a view taken again of a
// source of the same operand reaching further reaches as far.
func TestHalfViewReachesItsSourcesBytes(t *testing.T) {
	v := Operand{Kind: OperandValue, Value: 1}
	srcs := []Buf{
		{Kind: BufIn, Elem: ir.U32, Operand: v, Extent: 10},
		{Kind: BufIn, Elem: ir.U32, Operand: v, Shape: []int{3, 5}},
		{Kind: BufIn, Elem: ir.U32, Operand: Operand{Kind: OperandScratch, Name: "w"}, Words: []uint32{1, 2, 3, 4, 5, 6, 7}},
	}
	for _, brain := range []bool{false, true} {
		for _, src := range srcs {
			k := &Kernel{Bufs: []Buf{src}}
			b := k.Bufs[k.halfView(0, brain)]
			if !b.Half || b.BF16 != brain || src.bytes() == 0 || b.bytes() != src.bytes() {
				t.Errorf("a view (bfloat16 %v) of a source of shape %v, extent %d and %d words reaches %d bytes; its source %d",
					brain, src.Shape, src.Extent, len(src.Words), b.bytes(), src.bytes())
			}
		}
		k := &Kernel{Bufs: []Buf{srcs[0], {Kind: BufIn, Elem: ir.U32, Operand: v, Extent: 24}}}
		a := k.halfView(0, brain)
		if b := k.halfView(1, brain); b != a || k.Bufs[a].bytes() != 96 {
			t.Errorf("views %d and %d (bfloat16 %v) of sources reaching 40 and 96 bytes: the view reaches %d", a, b, brain, k.Bufs[a].bytes())
		}
	}
}

// TestHalfViewBindsWhatItsKernelReads forms the binary16 and bfloat16
// matvecs on the CPU, whose weight HalfWords reads as halves, and holds
// every binding of the weight's plane to covering what the code reads of
// it: run with the plane cut to that binding's bytes and poisoned past
// them, the code matches the oracle. A view that counted its source's
// words as its halves bound half the plane, and the rows past it read NaN.
// The plane cut a word short must not match.
func TestHalfViewBindsWhatItsKernelReads(t *testing.T) {
	cpuOn := hostArm()
	const rows, k = 48, 256
	rng := rand.New(rand.NewSource(11))
	for _, typ := range []quant.Type{quant.F16, quant.BF16} {
		q, _ := layout.FloatOf(typ)
		jt, _ := jlm.TypeOf(typ)
		w := cpuTestWeights(typ, q, rows, k, rng)
		qs, d, sc, err := layout.PackWeights(q, w, rows, k)
		if err != nil {
			t.Fatal(err)
		}
		x := make([]float32, k)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
		}
		want := make([]float32, rows)
		if err := oracle.MatMul(want, typ, w, x, 1, rows, k); err != nil {
			t.Fatal(err)
		}
		req := Request{Graph: graph.MatVec(jlm.RoleOutput, rows, k), Formats: map[jlm.Role]jlm.Type{jlm.RoleOutput: jt},
			Step: Step{Rows: 1, Page: 64, Keys: 1}, Device: cpuDevice(cpuOn)}
		r := Default()
		ks, err := r.formKernels(req)
		if err != nil {
			t.Fatal(err)
		}
		views := 0
		for _, kn := range ks {
			for _, b := range kn.Bufs {
				if b.Half && b.Operand.Kind == OperandWeight {
					views++
				}
			}
		}
		if views == 0 {
			t.Fatalf("%v: no kernel reads its weight through a view of halves (HalfWords): the gate never ran that form", typ)
		}
		_, codes, err := r.Form(req)
		if err != nil {
			t.Fatal(err)
		}
		poison := uint32(0x7E007E00)
		if typ == quant.BF16 {
			poison = 0x7FC07FC0
		}
		cut := func(n int) []uint32 {
			p := make([]uint32, len(qs)+16)
			copy(p, qs[:min(n, len(qs))])
			for i := min(n, len(qs)); i < len(p); i++ {
				p[i] = poison
			}
			return p
		}
		bound := 0
		for _, c := range codes {
			for _, bd := range c.Binds {
				if bd.Operand.Kind != OperandWeight || bd.Operand.Region != 0 {
					continue
				}
				n := int((bd.Bytes + 3) / 4)
				got, err := runCPU(cpuOn, codes, x, rows, [3][]uint32{cut(n), d, sc})
				if err != nil {
					t.Fatalf("%v: %v", typ, err)
				}
				if e := cpuNMSE(got, want); math.IsNaN(e) || !(e < 1e-9) {
					t.Errorf("%v: %s binds %d bytes of the weight's %d; the plane cut there and poisoned past it gives NMSE %.3e", typ, c.Name, bd.Bytes, 4*len(qs), e)
				}
				bound++
			}
		}
		if bound < 2 {
			t.Fatalf("%v: %d binding(s) of the weight's plane; want its words' and its halves'", typ, bound)
		}
		got, err := runCPU(cpuOn, codes, x, rows, [3][]uint32{cut(len(qs) - 1), d, sc})
		if err != nil {
			t.Fatalf("%v: the violation did not run: %v", typ, err)
		}
		if e := cpuNMSE(got, want); !math.IsNaN(e) && e < 1e-9 {
			t.Errorf("%v: the plane a word short gives NMSE %.3e: the gate cannot see a binding short of the reads", typ, e)
		}
		t.Logf("%v: %d bindings of the weight's plane, %d view(s) of halves", typ, bound, views)
	}
}
