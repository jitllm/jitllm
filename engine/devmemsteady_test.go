package engine

import (
	"fmt"
	"os"
	"testing"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestDeviceMemoryHoldsSteadyAcrossMoves walks a decoding model's seam home and
// back over the card, cycle after cycle -- the weights released and re-placed,
// the history migrated both ways -- and reads the card's free memory from the
// DRIVER after each cycle. The tier's own ledger covers what it charges; the
// driver sees every buffer, charged or not. After the first cycle has built
// whatever scratch the moves need, the figure must come back: a leak lowers it
// every cycle, so two cycles in a row below the first fail. One cycle below is
// not enough, because the figure is the whole card's and another process
// allocating on it moves it too.
//
// With the composer serving the blocks and the head, every placement forms
// the blocks' parts and every release frees them: the budget the tier
// charges at the whole placement is the same each cycle, no step forms a
// part, and the composer serves through all of it.
func TestDeviceMemoryHoldsSteadyAcrossMoves(t *testing.T) {
	p := testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")
	if _, err := os.Stat(p); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS) -- this gate proved nothing", err)
	}
	m, err := model.Open(jlmOf(t, p))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	parts := device.ComposedBlock | device.ComposedHead
	t.Run(fmt.Sprintf("composed%d", parts), func(t *testing.T) { memoryAcrossMoves(t, m, parts) })
}

func memoryAcrossMoves(t *testing.T, m *model.Model, parts device.Parts, io ...Option) {
	opts := []gpu.Option{gpu.WithDevices(testdevices.Like(t, "cuda:0")), gpu.WithDeviceTune(gpu.TuneOff)}
	g, err := openGPU(t, opts...)
	if err != nil || g == nil {
		noDevice(t, "device", err)
	}
	defer g.Close()
	const cycles, steps = 6, 6
	st := testInstance(t, m, 16+cycles*steps+1, io...)
	defer st.Close()
	st.SetDevice(g)
	full := st.GPULayers()
	if full != m.Cfg.NLayer {
		t.Skipf("CARD TOO SMALL: %d of %d blocks -- this gate proved nothing", full, m.Cfg.NLayer)
	}
	lg, err := st.Prefill(m.Vocab.Encode("The capital of France is", true))
	if err != nil {
		t.Fatal(err)
	}
	var steady, charged uint64
	below := 0
	for c := 0; c < cycles; c++ {
		for i, n := range []int{full / 2, 0, full / 3, full} {
			if got := st.SetGPULayers(n); got != n {
				t.Fatalf("cycle %d: asked for %d blocks, got %d", c, n, got)
			}
			if i < steps {
				if lg, err = st.Forward(Greedy(lg)); err != nil {
					t.Fatal(err)
				}
			}
		}
		if parts != 0 {
			s := g.Stats()
			if s.UnformedAtStep != 0 {
				t.Fatalf("cycle %d: %d composed part(s) formed at a step: a placement did not form them", c, s.UnformedAtStep)
			}
			if c == 0 {
				charged = s.BudgetUsed
			} else if s.BudgetUsed != charged {
				t.Fatalf("cycle %d: the whole placement charges %d bytes, cycle 0 %d: a form's bytes leak or go uncharged",
					c, s.BudgetUsed, charged)
			}
		}
		free := g.DeviceFree()[0]
		if free == 0 {
			t.Skip("the driver reports no free memory figure -- this gate proved nothing")
		}
		t.Logf("cycle %d: %d MiB free on the card", c, free>>20)
		switch {
		case c == 0:
			steady = free
		case free < steady:
			below++
			if below == 2 {
				t.Fatalf("cycles %d and %d: %d MiB free, after cycle 0 %d: %d MiB more held for the same "+
					"placement, two cycles running (the figure is the whole card's: check nothing else "+
					"was using it)", c-1, c, free>>20, steady>>20, (steady-free)>>20)
			}
		default:
			below = 0
		}
	}
	if parts != 0 {
		if n, d := g.Stats().ServedPart(parts); n == 0 || d != 0 {
			t.Fatalf("the composer served %d part steps and declined %d across the moves", n, d)
		}
	}
}
