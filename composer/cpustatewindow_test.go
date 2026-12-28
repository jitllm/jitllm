package composer

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"
	"unsafe"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestComposedCPUStateWindowConvRows forms OpStateConv whose window lives in
// the recurrent state's slot, dilated -- a window of (Taps-1)*Dil rows at
// Offset into slots of Span floats, the n-gram block's tail convolution --
// at a step of eight rows on the CPU at the AVX2 tier (cpu.AtTier), the
// prompt form a block of that convolution runs, and holds it to the oracle
// (gateComposedCPUStateWindowConvRows). The n-gram block's window held more
// predicates across the window's loop than the registers below the body's,
// and the regs pass refused the form.
func TestComposedCPUStateWindowConvRows(t *testing.T) {
	arm := cpuArm{tg: cpu.New(cpu.AtTier(cpu.TierAVX2))}
	t.Logf("the CPU at the %v tier", arm.tg.Tier())
	gateComposedCPUStateWindowConvRows(t, arm)
}

// gateComposedCPUStateWindowConvRows runs a step of eight rows in three runs
// over six live rows, each run's window read from its slot of one pool and
// written to its slot of another, as the CPU device binds them. Every live
// row's output and every run's window after are held to the convolution of
// the run's rows after its window; the slot no run names stays untouched.
// Read with the window as zeros, the oracle must part.
func gateComposedCPUStateWindowConvRows(t *testing.T, cpuOn cpuArm) {
	const R, live = 8, 6
	runs := [][]int{{1, 3, 0, 4}, {2}, {5}}
	in, out := []int{1, 3, 5}, []int{2, 4, 6}
	rng := rand.New(rand.NewSource(31))
	parted := 0
	shapes := []struct{ T, D, C, off, span int }{
		// The n-gram block's: four taps three rows apart over four
		// streams of 64.
		{4, 3, 256, 7, 7 + 3*3*256 + 5},
		{4, 3, 8, 5, 8 + 5 + 3*3*8},
		{4, 3, 96, 2 + 640, 640 + 2 + 3*3*96 + 7},
		{3, 1, 5, 0, 10},
		{4, 1, 33, 3, 3 + 3*33},
	}
	for _, s := range shapes {
		name := fmt.Sprintf("%d taps %d apart over %d", s.T, s.D, s.C)
		b := graph.New()
		x := b.In("x", s.C)
		b.Out(b.Emit(graph.OpStateConv, []graph.ValueID{x}, []graph.Result{{Name: "conv", Width: s.C}},
			[]graph.Binding{{Role: jlm.RoleSSMConv1d, K: s.T, Rows: s.C}}, graph.Attrs{Taps: s.T, Dil: s.D, Offset: s.off, Span: s.span},
			[]graph.StateRef{{State: graph.StateRecState}}, []graph.StateRef{{State: graph.StateRecState, Version: 1}})[0])
		_, codes, err := Default().Form(Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleSSMConv1d: jlm.TypeF32},
			Step: Step{Rows: R, Page: 64, Keys: 1}, Device: cpuDevice(cpuOn)})
		if err != nil {
			t.Fatalf("%s at %d rows: %v", name, R, err)
		}
		H := (s.T - 1) * s.D
		taps := randF32(rng, s.C*s.T)
		wt := unsafe.Slice((*uint32)(unsafe.Pointer(&taps[0])), len(taps))
		nan := math.Float32bits(float32(math.NaN()))
		pool, outPool := make([]uint32, 7*s.span), make([]uint32, 7*s.span)
		for i := range pool {
			pool[i], outPool[i] = math.Float32bits(float32(rng.NormFloat64())), nan
		}
		xs := randF32(rng, R*s.C)
		for i := live * s.C; i < len(xs); i++ {
			xs[i] = float32(math.NaN())
		}
		vals := map[graph.ValueID][]uint32{b.G.In[0]: unsafe.Slice((*uint32)(unsafe.Pointer(&xs[0])), len(xs))}
		tables := map[string][]uint32{"rec.state": pool, "rec.state.out": outPool, "rec.rows": scanDesc(runs, live, in, out)}
		gr := *b.G
		gr.Values = slices.Clone(b.G.Values)
		for i := range gr.Values {
			gr.Values[i].Width *= R
		}
		if err := runCPUTables(cpuOn, codes, &gr, vals, [3][]uint32{wt}, tables); err != nil {
			t.Fatalf("%s at %d rows: %v", name, R, err)
		}
		got := wordsF32(vals[b.G.Out[0]])
		var worst, zeroed float64
		for j, run := range runs {
			base := in[j]*s.span + s.off
			seq, zero := make([]float64, 0, (H+len(run))*s.C), make([]float64, H*s.C, (H+len(run))*s.C)
			for i := range H * s.C {
				seq = append(seq, float64(math.Float32frombits(pool[base+i])))
			}
			for _, r := range run {
				for c := range s.C {
					seq = append(seq, float64(xs[r*s.C+c]))
					zero = append(zero, float64(xs[r*s.C+c]))
				}
			}
			for e, r := range run {
				p := H + e
				for c := range s.C {
					var want, wantZero float64
					for k := range s.T {
						at := (p-(s.T-1-k)*s.D)*s.C + c
						want += float64(taps[c*s.T+k]) * seq[at]
						wantZero += float64(taps[c*s.T+k]) * zero[at]
					}
					worst = max(worst, math.Abs(float64(got[r*s.C+c])-want))
					zeroed = max(zeroed, math.Abs(float64(got[r*s.C+c])-wantZero))
				}
			}
			last := len(seq)/s.C - H
			for i := range H * s.C {
				worst = max(worst, math.Abs(float64(math.Float32frombits(outPool[out[j]*s.span+s.off+i]))-seq[last*s.C+i]))
			}
		}
		for i := range s.span {
			if w := outPool[i]; w != nan {
				t.Fatalf("%s: the form wrote %v in slot 0, which no run names", name, math.Float32frombits(w))
			}
		}
		if !(worst <= 1e-5) {
			t.Fatalf("%s at %d rows: the composed convolution is %g from the oracle", name, R, worst)
		}
		if zeroed > 1e-3 {
			parted++
		}
	}
	if parted != len(shapes) {
		t.Fatalf("the window read as zeros parted from the oracle %d of %d times: the gate cannot see the window", parted, len(shapes))
	}
	t.Logf("%d shapes held to the oracle over a step of %d live rows in %d runs", len(shapes), live, len(runs))
}
