package composer

import (
	"fmt"
	"runtime"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/engine/device/cpu"
)

// TestCPURefusesALoadAtAnOffset lowers, on every host tier, a row map whose
// load carries an offset past its index (Node.Imm, as Affine.Offsets makes
// for a card): the host's addresses are made from the index alone, so the
// lowering must refuse the form naming the node rather than read the
// element at the index. The same form with no offset must lower.
func TestCPURefusesALoadAtAnOffset(t *testing.T) {
	const R = 6
	U := ir.U32
	var x exprs
	r := x.coord(0)
	v := x.at(0, []int{R, 1}, r, x.u(0))
	out := Operand{Kind: OperandValue, Value: 2, Name: "o", Elem: U, Out: true}
	p := Prim{Kind: PrimMap, Shape: []int{R, 1}, Expr: x.e, Facts: Facts{Extents: map[int]int{1: R}},
		In:     []Operand{{Kind: OperandValue, Value: 0, Name: "w", Elem: U}},
		Stores: []PrimStore{{Out: out, Ax: []int{r, x.u(0)}, Ext: []int{R, 1}, Value: v}}}
	arms := []namedArm{{"host", hostArm()}}
	if runtime.GOARCH == "amd64" {
		arms = append(arms, namedArm{"sse", cpuArm{tg: cpu.New(cpu.AtTier(cpu.TierSSE))}})
	}
	refused := 0
	for _, arm := range arms {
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
		if _, err := reg.Lower(ks, dev); err != nil {
			t.Fatalf("%s: the form with no offset: %v", arm.name, err)
		}
		at := -1
		for _, kk := range ks {
			for i, nd := range kk.Nodes {
				if nd.Op == OpLoad && at < 0 {
					kk.Nodes[i].Imm, at = 1, i
				}
			}
		}
		if at < 0 {
			t.Fatalf("%s: the form loads nothing", arm.name)
		}
		_, err = reg.Lower(ks, dev)
		if err == nil || !strings.Contains(err.Error(), fmt.Sprintf("node %d ", at)) {
			t.Errorf("%s: a load one element past its index lowered (%v)", arm.name, err)
			continue
		}
		refused++
	}
	if refused == 0 {
		t.Fatal("no tier refused: the gate proved nothing")
	}
}

// namedArm is a host tier a gate runs on, by name.
type namedArm struct {
	name string
	on   cpuArm
}
