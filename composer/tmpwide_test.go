package composer

import (
	"fmt"
	"testing"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/graph"
)

func tmpDump(t *testing.T, name string, g *graph.Graph, rows int) {
	r := Default().WithoutInt8(DeviceCPU)
	dev := Device{Kind: DeviceCPU, Slots: 1, Lanes: 8, ISA: uint64(cpu.Probe().ISA()), ExactDiv: true}
	ks, _, err := r.FormKernels(Request{Graph: g, Step: Step{Rows: rows, Page: 64, Keys: 1, ActWindow: 32}, Device: dev, Apart: true})
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range ks {
		s := ""
		for i, l := range k.Loops {
			s += fmt.Sprintf(" [%d trip=%d count=%d parent=%d lanes=%d wide=%d]", i, l.Trip, l.Count, l.Parent, l.Lanes, l.Wide)
		}
		t.Logf("%s %s space=%v loops:%s", name, k.Name, k.Space, s)
	}
}

func TestTmpSpanLoops(t *testing.T) {
	for _, D := range []int{8, 16} {
		b := graph.NewBlock(-1)
		in := b.In("x", D)
		b.Out(b.Emit(graph.OpSpanPool, []graph.ValueID{in}, []graph.Result{{Name: "pool", Width: D}}, nil,
			graph.Attrs{Offset: 1}, nil, nil)[0])
		tmpDump(t, fmt.Sprintf("spanpool-D%d", D), b.G, 8)
	}
	// A pool whose groups are the step's rows: the arm that works.
	g, _, _, _ := RowGroupPoolGraph(8, 16, 0, false)
	tmpDump(t, "pool-w8-g16", g, 16)
}
