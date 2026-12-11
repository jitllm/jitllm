package composer

import (
	"math/rand"
	"testing"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
)

// TestCPUBytesLooksUpEachByte executes on the CPU a map of n words, each
// word's four codes replaced by their entries of IQ4_NL's table (OpBytes),
// at every n from one word to past four vectors: the lanes look a vector's
// bytes up at once, and the words past the last whole vector are read a
// byte at a time from the table's words (ByteTables). Every word is held to
// its entries, and the words after the output to what they held.
func TestCPUBytesLooksUpEachByte(t *testing.T) { gateCPUBytesLooksUpEachByte(t, hostArm()) }
func gateCPUBytesLooksUpEachByte(t *testing.T, cpuOn cpuArm) {
	U := ir.U32
	var tab [16]uint8
	for i, v := range quant.IQ4NLValues() {
		tab[i] = uint8(v)
	}
	var words []uint32
	for i := 0; i < 16; i += 4 {
		words = append(words, uint32(tab[i])|uint32(tab[i+1])<<8|uint32(tab[i+2])<<16|uint32(tab[i+3])<<24)
	}
	codes := TableCodes.of(codesID(words))
	rng := rand.New(rand.NewSource(11))
	laned, bytewise := 0, 0
	for n := 1; n <= 37; n++ {
		in := Operand{Kind: OperandValue, Value: 0, Name: "w", Elem: U}
		out := Operand{Kind: OperandValue, Value: 1, Name: "o", Elem: U, Out: true}
		g := &graph.Graph{Values: []graph.Value{{Name: "w", Width: n, Elem: graph.ElemU32}, {Name: "o", Width: n, Elem: graph.ElemU32}}}
		var x exprs
		r, c := x.coord(0), x.coord(1)
		w := x.op(OpAnd, U, x.at(0, []int{1, n}, r, c), x.u(0x0F0F0F0F))
		v := x.add(Expr{Op: OpBytes, Type: U, A: w, In: 1})
		p := Prim{Kind: PrimMap, Shape: []int{1, n}, Expr: x.e, In: []Operand{in, codes},
			Facts:  Facts{Extents: map[int]int{1: 4}, Words: map[int][]uint32{1: words}},
			Stores: []PrimStore{{Out: out, Ax: []int{r, c}, Ext: []int{1, n}, Value: v}}}
		dev := cpuDevice(cpuOn)
		reg := Default()
		kn, err := generate(p)
		if err != nil {
			t.Fatal(err)
		}
		kn.Apart = true
		ks, err := reg.Profiles[DeviceCPU].on(dev).run([]*Kernel{kn}, dev)
		if err != nil {
			t.Fatal(err)
		}
		for _, k := range ks {
			for _, nd := range k.Nodes {
				if nd.Op == OpBytes {
					laned++
				}
				if nd.Op == OpLoad && k.Bufs[nd.Buf].Operand == codes {
					bytewise++
				}
			}
		}
		pcs, err := reg.Lower(ks, dev)
		if err != nil {
			t.Fatal(err)
		}
		var cs []Code
		for _, pc := range pcs {
			cs = append(cs, pc.Code)
		}
		src := make([]uint32, n)
		for i := range src {
			src[i] = rng.Uint32()
		}
		const guard = 0xDEADBEEF
		got := make([]uint32, n+8)
		for i := range got {
			got[i] = guard
		}
		if err := runCPUCalls(cpuOn, cs, g, map[string][]uint32{"w": src, "o": got}); err != nil {
			t.Fatal(err)
		}
		for i, s := range src {
			want := uint32(0)
			for b := range 4 {
				want |= uint32(tab[s>>(8*b)&15]) << (8 * b)
			}
			if got[i] != want {
				for _, k := range ks {
					t.Log(k)
				}
				t.Fatalf("%d words: word %d (%#08x) looks up %#08x, want %#08x", n, i, s&0x0F0F0F0F, got[i], want)
			}
		}
		for i, g := range got[n:] {
			if g != guard {
				t.Fatalf("%d words: written %d words past the output", n, i+1)
			}
		}
	}
	if laned == 0 || bytewise == 0 {
		t.Fatalf("%d lookups in lanes and %d table words read a byte at a time: a form under test was not selected", laned, bytewise)
	}
}
