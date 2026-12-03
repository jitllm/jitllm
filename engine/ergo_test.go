package engine

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/model"
)

// ergoF16History bounds a binary16 history against the int8 run's f32 one:
// every block on the CPU reads 5.0e-04, half the blocks on a card 5.0e-04 on
// CUDA (V100) and Metal (M4) and 5.2e-04 on Vulkan (V100); each feature
// removed reads 0.5 to 2.
const ergoF16History = 1e-3

// ergoTiles bounds a prompt on the device's own tiles against the nearer of
// the two references. A matrix unit multiplying binary16 operands does not
// take the MXFP4 dots on int8, and its last row reads 3.8e-07 against
// transformers on CUDA (V100) and 6.8e-07 on Metal (M4); Vulkan on a V100
// takes them on int8 and reads 2.8e-13 against the int8 run.
const ergoTiles = 1e-5

// TestErgoOnEveryDevice holds Ergo on each listed device against
// transformers (RULE 11c). Every tier runs the MXFP4 dots on int8 activations
// in blocks of 32, so a token at a time the device is held to transformers'
// run with those inputs rounded alike, within the safetensors gate's bound:
// every block and the head on the device, half the blocks, and the prompt as
// one chunk on float tiles. On its own tiles the prompt is held to the
// nearer of the int8 run and transformers' own logits, and half the blocks at a binary16 history (the
// shipping default on amd64) to the int8 run within the history's band. The
// device's tuner is off. Each feature the device tier runs for Ergo, removed
// on the every-block arm, must leave the bound: the routed experts' own
// norm, the per-expert norm rows, the gains on the attention's output and on
// the feed-forward's residual, and the full layers' query scale.
func TestErgoOnEveryDevice(t *testing.T) {
	const name = "synth-hf-ergo"
	m, err := model.Open(hfContainer(t, name))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	ids, plain, rounded := ergoRefs(t, name)
	nl := m.Cfg.NLayer
	worst := func(st *Instance) float64 {
		w := 0.0
		for p, id := range ids {
			lg, err := st.Forward(id)
			if err != nil {
				t.Fatal(err)
			}
			w = max(w, hfNMSE64(lg, rounded[p]))
		}
		return w
	}
	cpu16 := func() float64 {
		st := testInstance(t, m, len(ids)+1, WithKVF16(true))
		defer st.Close()
		return worst(st)
	}()
	t.Logf("every block on the CPU at an f16 history: worst NMSE %.3e against the int8 run", cpu16)
	if !(cpu16 <= ergoF16History) {
		t.Errorf("every block on the CPU at an f16 history: worst NMSE %.3e against the int8 run, bound %.0e", cpu16, ergoF16History)
	}
	ran := 0
	for _, spec := range stepDevices() {
		t.Run(spec, func(t *testing.T) {
			open := func(o ...gpu.Option) *gpu.GPU {
				g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff)}, o...)...)
				if err != nil || g == nil {
					noDevice(t, spec, err)
				}
				return g
			}
			g := open()
			defer g.Close()
			placed := func(st *Instance, d *gpu.GPU, n int) {
				st.SetDeviceFallback(false)
				if err := st.SetDevice(d); err != nil {
					t.Fatal(err)
				}
				if n < nl {
					st.SetGPULayers(n)
				}
				if st.GPULayers() != n || (n == nl) != st.HeadOnDevice() {
					t.Fatalf("placed %d of %d blocks (wanted %d), head %v: %s", st.GPULayers(), nl, n, st.HeadOnDevice(), d.Err())
				}
			}
			arm := func(n int, f16 bool) float64 {
				st := testInstance(t, m, len(ids)+1, WithKVF16(f16))
				defer st.Close()
				placed(st, g, n)
				return worst(st)
			}
			for _, a := range []struct {
				name  string
				n     int
				f16   bool
				bound float64
			}{
				{"every block", nl, false, hfNMSE},
				{"half the blocks", nl / 2, false, hfNMSE},
				{"half the blocks, an f16 history", nl / 2, true, ergoF16History},
			} {
				w := arm(a.n, a.f16)
				t.Logf("%s: worst NMSE %.3e against the int8 run", a.name, w)
				if !(w <= a.bound) {
					t.Errorf("%s on %s: worst NMSE %.3e against the int8 run, bound %.0e", a.name, spec, w, a.bound)
				}
			}
			prompt := func(d *gpu.GPU, ref [][]float64) float64 {
				st := testInstance(t, m, len(ids)+1, WithKVF16(false))
				defer st.Close()
				placed(st, d, nl)
				lg, err := st.Prefill(ids)
				if err != nil {
					t.Fatal(err)
				}
				return hfNMSE64(lg, ref[len(ids)-1])
			}
			fl := open(gpu.WithConfig(func(c *gpu.Config) { c.NoMMA = true }))
			w := prompt(fl, rounded)
			fl.Close()
			t.Logf("every block, the prompt as one chunk on float tiles: last row's NMSE %.3e against the int8 run", w)
			if !(w <= hfNMSE) {
				t.Errorf("the prompt as one chunk on %s's float tiles: NMSE %.3e against the int8 run, bound %.0e", spec, w, hfNMSE)
			}
			wp, wr := prompt(g, plain), prompt(g, rounded)
			t.Logf("every block, the prompt as one chunk on the device's own tiles: last row's NMSE %.3e against transformers, %.3e against the int8 run", wp, wr)
			if !(min(wp, wr) <= ergoTiles) {
				t.Errorf("the prompt as one chunk on %s's own tiles: NMSE %.3e and %.3e against the two references, bound %.0e", spec, wp, wr, ergoTiles)
			}
			for _, v := range ergoViolations() {
				undo := v.apply(m)
				w := arm(nl, false)
				undo()
				t.Logf("%s, every block: worst NMSE %.3e", v.name, w)
				if !(w > hfNMSE) {
					t.Errorf("%s on %s: worst NMSE %.3e, inside the bound: the device does not see the feature", v.name, spec, w)
				}
			}
			ran++
		})
	}
	if ran == 0 {
		t.Skip("no device listed")
	}
}

func ergoViolations() []inkling2Violation {
	skipped := func(name string) func(*model.Model) func() {
		return func(m *model.Model) func() { return restated(m, skipping(opsNamed(name), 0)) }
	}
	return []inkling2Violation{
		{"the routed experts not normed", skipped("experts.normed")},
		{"no per-expert norm rows", skipped("experts.scaled")},
		{"no gain on the attention's output", skipped("attn.gained")},
		{"no gain on the feed-forward's residual", skipped("ffn.residual")},
		{"no query scale on the full layers", skipped("q.global_scale")},
	}
}

// ergoRefs is the golden's ids and its two references' logits at each:
// transformers' own, and its run with the MXFP4 dots on int8 activations.
func ergoRefs(t *testing.T, golden string) ([]int32, [][]float64, [][]float64) {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("..", "testdata", "golden", "hf", golden+".json"))
	if err != nil {
		t.Fatal(err)
	}
	var gold struct {
		IDs []int32     `json:"ids"`
		Pos []hfGoldRow `json:"pos"`
		Q8  *struct {
			Pos []hfGoldRow `json:"pos"`
		} `json:"q8"`
	}
	if err := json.Unmarshal(b, &gold); err != nil {
		t.Fatal(err)
	}
	if gold.Q8 == nil || len(gold.Q8.Pos) != len(gold.Pos) || len(gold.Pos) != len(gold.IDs) {
		t.Fatalf("%s carries %d ids, %d rows and no int8 run of the same length", golden, len(gold.IDs), len(gold.Pos))
	}
	var plain, rounded [][]float64
	for _, r := range gold.Pos {
		plain = append(plain, r.Head)
	}
	for _, r := range gold.Q8.Pos {
		rounded = append(rounded, r.Head)
	}
	return gold.IDs, plain, rounded
}
