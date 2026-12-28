package composer

import (
	"runtime"
	"testing"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
)

// TestCPUReadsALoadAtItsOffset executes, on every host tier, a row map of
// R words, o[r] = w[r], at every R from one to past four vectors, its
// loads then given an offset of one (Node.Imm, as Displace sets): the
// lowering adds it in the access, so o[r] = w[r+1]. Every word is held to
// w's, and the words after the output to what they held; a lowering that
// made the address from the index alone reads w[r]. Displace itself is
// held to taking the offsets of IQ4_XS's decode matvec.
func TestCPUReadsALoadAtItsOffset(t *testing.T) {
	U := ir.U32
	arms := []namedArm{{"host", hostArm()}}
	if runtime.GOARCH == "amd64" {
		arms = append(arms, namedArm{"sse", cpuArm{tg: cpu.New(cpu.AtTier(cpu.TierSSE))}})
	}
	for _, arm := range arms {
		displaced := 0
		for R := 1; R <= 37; R++ {
			var x exprs
			r := x.coord(0)
			v := x.at(0, []int{R + 3, 1}, r, x.u(0))
			out := Operand{Kind: OperandValue, Value: 1, Name: "o", Elem: U, Out: true}
			p := Prim{Kind: PrimMap, Shape: []int{R, 1}, Expr: x.e, Facts: Facts{Extents: map[int]int{1: R + 3}},
				In:     []Operand{{Kind: OperandValue, Value: 0, Name: "w", Elem: U}},
				Stores: []PrimStore{{Out: out, Ax: []int{r, x.u(0)}, Ext: []int{R, 1}, Value: v}}}
			g := &graph.Graph{Values: []graph.Value{{Name: "w", Width: R + 3, Elem: graph.ElemU32}, {Name: "o", Width: R, Elem: graph.ElemU32}}}
			k, err := generate(p)
			if err != nil {
				t.Fatal(err)
			}
			dev := cpuDevice(arm.on)
			reg := Default()
			ks, err := reg.Profile(DeviceCPU).on(dev).run([]*Kernel{k}, dev)
			if err != nil {
				t.Fatal(err)
			}
			for _, kk := range ks {
				for i, nd := range kk.Nodes {
					if nd.Op == OpLoad && kk.Bufs[nd.Buf].Operand.Name == "w" {
						kk.Nodes[i].Imm++
						displaced++
					}
				}
			}
			pcs, err := reg.Lower(ks, dev)
			if err != nil {
				t.Fatalf("%s %d rows: %v", arm.name, R, err)
			}
			var cs []Code
			for _, pc := range pcs {
				cs = append(cs, pc.Code)
			}
			w := make([]uint32, R+3)
			for i := range w {
				w[i] = uint32(i)*0x9E3779B1 + 7
			}
			const guard = 0xDEADBEEF
			got := make([]uint32, R+8)
			for i := range got {
				got[i] = guard
			}
			if err := runCPUCalls(arm.on, cs, g, map[string][]uint32{"w": w, "o": got}); err != nil {
				t.Fatal(err)
			}
			for i := range R {
				if got[i] != w[i+1] {
					t.Fatalf("%s %d rows: o[%d] = %#x, want w[%d] = %#x", arm.name, R, i, got[i], i+1, w[i+1])
				}
			}
			for i := R; i < len(got); i++ {
				if got[i] != guard {
					t.Fatalf("%s %d rows: the word %d past the output was written", arm.name, R, i-R)
				}
			}
		}
		if displaced == 0 {
			t.Fatalf("%s: no load of w: the gate proved nothing", arm.name)
		}
		iq4xs, _ := jlm.TypeOf(quant.IQ4_XS)
		req := Request{Graph: graph.MatVec(jlm.RoleOutput, 1024, 2048), Formats: map[jlm.Role]jlm.Type{jlm.RoleOutput: iq4xs}, Step: Step{Rows: 1, Page: 64, Keys: 1, ActWindow: 32}, Device: cpuDevice(arm.on)}
		ks, _, err := Default().FormKernels(req)
		if err != nil {
			t.Fatal(err)
		}
		offsets := 0
		for _, k := range ks {
			for _, nd := range k.Nodes {
				if nd.Op == OpLoad && nd.Imm != 0 && k.Bufs[nd.Buf].Operand.Kind == OperandWeight {
					offsets++
				}
			}
		}
		if offsets == 0 {
			t.Errorf("%s: IQ4_XS's decode matvec reads no weight word at an offset: Displace was not taken", arm.name)
		}
		t.Logf("%s: IQ4_XS's decode matvec reads %d weight words at an offset", arm.name, offsets)
	}
}

// namedArm is a host tier a gate runs on, by name.
type namedArm struct {
	name string
	on   cpuArm
}
