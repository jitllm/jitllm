package engine

import (
	"os"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestACardHoldingOnlyItsLastBlockHandsTheCPUTheCut places every block but
// the last on the CPU device and the last on the card with its experts on
// the CPU (N=card%cpu), the head on the CPU: the card holds one block, whose
// index is past how many blocks it holds, and its call ends in the block's
// first half, whose crossing rows the CPU's second half reads. Read by the
// count, the card read no cut back and the CPU's half ran on zeros (every
// logit 0 on tiny-qwen3moe-f32). A prompt and a decode stay within 1e-4 of
// the CPU device's own logits, with its greedy tokens.
func TestACardHoldingOnlyItsLastBlockHandsTheCPUTheCut(t *testing.T) {
	ran := 0
	for _, name := range []string{"tiny-qwen3moe-f32.gguf", "Qwen3-MOE-4x0.6B-Q4_K_M.gguf"} {
		t.Run(name, func(t *testing.T) {
			p := testmodels.Path(name)
			if _, err := os.Stat(p); err != nil {
				testmodels.Missing(t, "MODEL MISSING: %s", name)
			}
			m, err := model.Open(jlmOf(t, p))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			last := m.Cfg.NLayer - 1
			if !m.Cfg.MoEAt(last) {
				t.Fatalf("block %d routes no mixture: there is no cut to hand over", last)
			}
			ids := m.Vocab.Encode("The river rose every spring until the bridges were islands", true)
			const decode = 4
			run := func(t *testing.T, st *Instance) [][]float32 {
				t.Helper()
				lg, err := st.Prefill(ids)
				if err != nil {
					t.Fatal(err)
				}
				out := [][]float32{append([]float32(nil), lg...)}
				for range decode {
					if lg, err = st.Forward(int32(Greedy(lg))); err != nil {
						t.Fatal(err)
					}
					out = append(out, append([]float32(nil), lg...))
				}
				return out
			}
			host := testInstance(t, m, len(ids)+decode+2)
			want := run(t, host)
			host.Close()
			for _, spec := range stepDevices() {
				t.Run(spec, func(t *testing.T) {
					g, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff))
					if err != nil || g == nil {
						t.Skipf("%s: not present", spec)
					}
					defer g.Close()
					ran++
					blocks := map[int]Place{last: {On: spec, Experts: device.CPU}}
					for li := range last {
						blocks[li] = Place{On: device.CPU, Pin: true}
					}
					st := testInstance(t, m, len(ids)+decode+2,
						WithPlacement(Placement{Blocks: blocks, Head: &Place{On: device.CPU, Pin: true}, Strict: true}))
					defer st.Close()
					if err := st.SetDevice(g); err != nil {
						t.Fatalf("%v (%s)", err, g.Err())
					}
					if st.GPULayers() != 1 || !st.cutAt(last) {
						t.Fatalf("%d blocks on the card, block %d cut %v: the gate proves nothing", st.GPULayers(), last, st.cutAt(last))
					}
					got := run(t, st)
					worst := 0.0
					for i := range want {
						e, _ := nmse32(want[i], got[i])
						if !(e < 1e-4) || Greedy(got[i]) != Greedy(want[i]) {
							t.Fatalf("logits %d: NMSE %.3e from the CPU device's, greedy %d against %d", i, e, Greedy(got[i]), Greedy(want[i]))
						}
						worst = max(worst, e)
					}
					t.Logf("block %d alone on %s, cut: worst NMSE %.3e from the CPU device's over a %d-row prompt and %d tokens", last, spec, worst, len(ids), decode)
				})
			}
		})
	}
	if ran == 0 {
		testmodels.Missing(t, "no device ran")
	}
}
