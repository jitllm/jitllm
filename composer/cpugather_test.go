package composer

import (
	"fmt"
	"math/rand"
	"slices"
	"testing"
	"unsafe"

	"github.com/jitllm/jitllm/composer/ir"
)

// TestCPUJamGathersATable executes on the CPU sums over k of a table's
// entry at the low bits of in[k][r], the rows r jammed into lanes: each
// lane's index is its own row's word, so the table's load is a gather
// (OpGather), at every row count from one to past four vectors and several
// sum lengths. Every row is held to its sum, the words after the output to
// what they held, and the table each lane reads to its own entry: the same
// kernel over the table moved by one word must part.
func TestCPUJamGathersATable(t *testing.T) { gateCPUJamGathersATable(t, hostArm()) }
func gateCPUJamGathersATable(t *testing.T, cpuOn cpuArm) {
	U := ir.U32
	const T = 64
	rng := rand.New(rand.NewSource(13))
	table := make([]uint32, T)
	for i := range table {
		table[i] = rng.Uint32()
	}
	codes := TableCodes.of(codesID(table))
	gathered, scalar, parted := 0, 0, 0
	var at []string
	for _, K := range []int{1, 3, 8} {
		for R := 1; R <= 40; R++ {
			name := fmt.Sprintf("%d rows of %d", R, K)
			in := Operand{Kind: OperandValue, Value: 0, Elem: U}
			out := Operand{Kind: OperandScratch, Name: "gather.out", Elem: U}
			var x exprs
			r, k := x.coord(0), x.coord(1)
			w := x.load(0, x.op(OpAdd, U, x.op(OpMul, U, k, x.u(uint32(R))), r))
			x.load(1, x.op(OpAnd, U, w, x.u(T-1)))
			p := Prim{Kind: PrimReduce, Shape: []int{R, K}, In: []Operand{in, codes}, Out: out, Combine: OpAdd, Type: U,
				Expr: x.e, Facts: Facts{Extents: map[int]int{0: R * K, 1: T}, Words: map[int][]uint32{1: table}, OutExtent: R}}
			dev := cpuDevice(cpuOn)
			reg := Default()
			kn, err := generate(p)
			if err != nil {
				t.Fatal(err)
			}
			ks, err := reg.Profile(DeviceCPU).on(dev).run([]*Kernel{kn}, dev)
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			was := gathered
			for _, k := range ks {
				for _, nd := range k.Nodes {
					switch {
					case nd.Op == OpGather:
						gathered++
					case nd.Op == OpLoad && k.Bufs[nd.Buf].Operand == codes:
						scalar++
					}
				}
			}
			if gathered > was {
				at = append(at, fmt.Sprintf("%dx%d", R, K))
			}
			pcs, err := reg.Lower(ks, dev)
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			var cs []Code
			for _, c := range pcs {
				cs = append(cs, c.Code)
			}
			src := make([]uint32, R*K)
			for i := range src {
				src[i] = rng.Uint32()
			}
			want := make([]uint32, R)
			for i := range R {
				for j := range K {
					want[i] += table[src[j*R+i]&(T-1)]
				}
			}
			const guard = 0xDEADBEEF
			run := func(cs []Code) []uint32 {
				got := make([]uint32, R+8)
				for i := range got {
					got[i] = guard
				}
				xs := unsafe.Slice((*float32)(unsafe.Pointer(&src[0])), len(src))
				if _, err := runCPUBound(cpuOn, cs, xs, 1, [3][]uint32{}, nil, func(o Operand) []uint32 {
					switch {
					case o.Name == out.Name:
						return got
					case o.Kind == OperandValue && o.Value == 0:
						return src
					}
					return nil
				}); err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				return got
			}
			got := run(cs)
			for i := range R {
				if got[i] != want[i] {
					for _, k := range ks {
						t.Log(k)
					}
					t.Fatalf("%s: row %d sums %#08x, want %#08x", name, i, got[i], want[i])
				}
			}
			for i, g := range got[R:] {
				if g != guard {
					t.Fatalf("%s: written %d words past the output", name, i+1)
				}
			}
			// The violation: every lane reading its neighbour's entry.
			moved := slices.Clone(cs)
			for c := range moved {
				moved[c].Args = slices.Clone(moved[c].Args)
				for a := range moved[c].Args {
					if ws := moved[c].Args[a].Words; slices.Equal(ws, table) {
						moved[c].Args[a].Words = append(slices.Clone(ws[1:]), ws[0])
					}
				}
			}
			bad := run(moved)
			if slices.Equal(bad[:R], want) {
				t.Fatalf("%s: the table moved by one word sums the same: the gate cannot see a lane read the wrong entry", name)
			}
			parted++
		}
	}
	t.Logf("%d gathers formed (rows x sum %v), %d table words loaded a lane at a time, %d violations parted", gathered, at, scalar, parted)
	if gathered == 0 || scalar == 0 {
		t.Fatalf("%d gathers and %d table words loaded a lane at a time: a form under test was not selected", gathered, scalar)
	}
}
