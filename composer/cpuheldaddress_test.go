package composer

import (
	"math"
	"testing"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/graph"
)

// TestCPUHoldsTheConstantsBeforeTheirFirstRead executes a row's largest
// element times a constant on the host tier and SSE, rows of widths 1 to
// 40 and an embedding model's 384 and 385, a guard after the output. The
// maximum's start is read from the kernel's constants as its loop starts,
// and the product's constant after every loop: a binding holding the
// constants' address must load it before the first of those, not where
// the sequence first names it (Regs' holdAll, which faulted on a Q8_0
// embedding model's decode).
func TestCPUHoldsTheConstantsBeforeTheirFirstRead(t *testing.T) {
	arms := []namedArm{{"host", hostArm()}, {"sse", cpuArm{tg: cpu.New(cpu.AtTier(cpu.TierSSE))}}}
	const R, k = 3, 0.5
	widths := []int{384, 385}
	for w := 1; w <= 40; w++ {
		widths = append(widths, w)
	}
	for _, arm := range arms {
		dev := cpuDevice(arm.on)
		for _, W := range widths {
			b := graph.NewBlock(-1)
			x := b.In("rows", W)
			m := b.Emit(graph.OpReduce, []graph.ValueID{x}, []graph.Result{{Name: "best", Width: 1}}, nil, graph.Attrs{Fn: graph.MapMax}, nil, nil)[0]
			y := b.Emit(graph.OpMap, []graph.ValueID{m}, []graph.Result{{Name: "scaled", Width: 1}}, nil, graph.Attrs{Fn: graph.MapMul, Const: k}, nil, nil)[0]
			b.Out(y)
			if err := graph.Verify(b.G, graph.Facts{}); err != nil {
				t.Fatal(err)
			}
			_, codes, err := Default().Form(Request{Graph: b.G, Step: Step{Rows: R, Page: 64, Keys: 1, ActWindow: 32}, Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			in := make([]uint32, R*W)
			want := make([]float32, R)
			for r := range R {
				best := float32(math.Inf(-1))
				for j := range W {
					v := -float32((j*7+r*3)%11) - 1.5
					in[r*W+j] = math.Float32bits(v)
					best = max(best, v)
				}
				want[r] = best * k
			}
			nan := math.Float32bits(float32(math.NaN()))
			out := make([]uint32, R+1)
			for i := range out {
				out[i] = nan
			}
			bufs := map[string][]uint32{b.G.Values[x].Name: in, b.G.Values[y].Name: out, "rows.n": {R}}
			if err := runCPUCalls(arm.on, codes, b.G, bufs); err != nil {
				t.Fatal(err)
			}
			for r := range R {
				if got := math.Float32frombits(out[r]); got != want[r] {
					t.Errorf("%s width %d row %d: %v, want %v", arm.name, W, r, got, want[r])
				}
			}
			if out[R] != nan {
				t.Errorf("%s width %d: the word past the output was written", arm.name, W)
			}
		}
	}
}
