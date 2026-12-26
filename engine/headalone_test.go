package engine

import (
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestAHeadAloneOnACardIsPlaced places every block on the CPU device and the
// output projection alone on a card, strictly. No block on the card built
// the scratch the projection runs in, so the card builds it from the head's
// own plan (device.Head.Plan, a block's at the model's geometry); without it the
// head stayed on the host and a strict placement failed. A second arm puts
// the lower half of the blocks on the card and the upper half on the CPU,
// so the card runs the projection in a call of its own after the CPU's
// blocks; on a model of two rotary tables (synth-gemma4) that call was
// refused for the table no block in it reads. A prompt and a decode then
// read the logits of the same blocks with the head on the CPU device within
// 1e-4, and the same greedy tokens.
func TestAHeadAloneOnACardIsPlaced(t *testing.T) {
	ran := 0
	for _, name := range []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "qwen35/Qwen3.5-0.8B-Q4_K_M.gguf",
		"mamba/mamba-130m-hf.Q8_0.gguf", "synth-gemma4.gguf"} {
		t.Run(name, func(t *testing.T) {
			p := testmodels.Path(name)
			if _, err := os.Stat(p); err != nil {
				if _, err := os.Stat(strings.TrimSuffix(p, ".gguf") + ".jlm"); err != nil {
					testmodels.Missing(t, "MODEL MISSING: %s", name)
				}
			}
			m, err := model.Open(jlmOf(t, p))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			ids := m.Vocab.Encode("The river rose every spring until the bridges were islands, and the clerk counted", true)
			const decode = 4
			run := func(t *testing.T, st *Instance) [][]float32 {
				t.Helper()
				lg, err := st.Prefill(ids)
				if err != nil {
					t.Fatal(err)
				}
				out := [][]float32{append([]float32(nil), lg...)}
				for range decode {
					lg, err = st.Forward(int32(Greedy(lg)))
					if err != nil {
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
				for _, lower := range []int{0, m.Cfg.NLayer / 2} {
					t.Run(fmt.Sprintf("%s/%d-blocks-on-the-card", spec, lower), func(t *testing.T) {
						headAlone(t, m, spec, lower, ids, want, run, &ran)
					})
				}
			}
		})
	}
	if ran == 0 {
		testmodels.Missing(t, "no device ran")
	}
}

func headAlone(t *testing.T, m *model.Model, spec string, lower int, ids []int32, want [][]float32, run func(*testing.T, *Instance) [][]float32, ran *int) {
	g, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		t.Skipf("%s: not present", spec)
	}
	defer g.Close()
	*ran++
	blocks := map[int]Place{}
	for li := range lower {
		blocks[li] = Place{On: spec}
	}
	place := func(head string) *Instance {
		st := testInstance(t, m, len(ids)+len(want)+2,
			WithPlacement(Placement{Blocks: blocks, Rest: &Place{On: device.CPU}, Head: &Place{On: head}, Strict: true}))
		if err := st.SetDevice(g); err != nil {
			st.Close()
			t.Fatalf("head on %s: %v (%s)", head, err, g.Err())
		}
		if st.GPULayers() != lower {
			st.Close()
			t.Fatalf("%d blocks on the card, placed %d", st.GPULayers(), lower)
		}
		return st
	}
	// Past blocks on the card the reference is the same seam with the head
	// on the CPU device, so the bound is the head's call alone and not the
	// card's band over its blocks.
	if lower > 0 {
		ref := place(device.CPU)
		want = run(t, ref)
		ref.Close()
	}
	st := place(spec)
	defer st.Close()
	if n, ok := st.ld.(device.Named).HeadDeviceName(); !ok || n != spec {
		t.Fatalf("the head is on %q (%v), placed on %s", n, ok, spec)
	}
	got := run(t, st)
	worst := 0.0
	for i := range want {
		e, _ := nmse32(want[i], got[i])
		if !(e < 1e-4) || Greedy(got[i]) != Greedy(want[i]) {
			t.Fatalf("logits %d: NMSE %.3e from the head on the CPU's, greedy %d against %d", i, e, Greedy(got[i]), Greedy(want[i]))
		}
		worst = max(worst, e)
	}
	t.Logf("the head on %s past %d blocks there: worst NMSE %.3e from the head on the CPU's over a %d-row prompt and %d tokens", spec, lower, worst, len(ids), len(want)-1)
}
