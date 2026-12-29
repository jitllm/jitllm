package engine

import (
	"math"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

const lowBitModel = "Qwen3-0.6B-Q2_K.gguf"

func openLowBit(t *testing.T) *model.Model {
	t.Helper()
	p := testmodels.Path(lowBitModel)
	if !fileExists(p) {
		testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS)", p)
	}
	m, err := model.Open(jlmOf(t, p))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

// The CPU forms a low-bit model's activations at 32 and a card at 256.
func TestCPUFormsLowBitAtItsOwnWindow(t *testing.T) {
	m := openLowBit(t)
	s := testInstance(t, m, 1)
	if m.ActWindow != 256 {
		t.Fatalf("the cards' window is %d, want 256", m.ActWindow)
	}
	for i, p := range s.partsPlan().Head {
		if !p.Skip && p.ActWindow != 32 {
			t.Errorf("head part %d forms at %d", i, p.ActWindow)
		}
	}
	for li := range m.Layers {
		if w := s.blockSpec(li).ActWindow; w != 32 {
			t.Fatalf("block %d forms at %d", li, w)
		}
	}
}

// A seam between a card at its window and the CPU at another stays in the
// coherence band of the CPU alone, teacher forced.
func TestHybridAcrossActivationWindowsStaysInBand(t *testing.T) {
	m := openLowBit(t)
	g, err := openGPU(t, gpu.WithDevices("gpu:0"), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, "device", err)
	}
	defer g.Close()
	host := testInstance(t, m, 64)
	defer host.Close()
	dev := testInstance(t, m, 64)
	defer dev.Close()
	half := len(m.Layers) / 2
	dev.SetDeviceLayers(g, half)
	if dev.GPULayers() != half {
		t.Fatalf("wanted %d blocks on the card, got %d: %s", half, dev.GPULayers(), g.Err())
	}
	ids := []int32{785, 6722, 315, 9625, 374, 12095, 13, 1084, 374, 264, 3544, 11, 323, 279, 8767, 374}
	var num, den float64
	same := 0
	for _, id := range ids {
		w, err := host.Forward(id)
		if err != nil {
			t.Fatalf("CPU: %v", err)
		}
		want := slices.Clone(w)
		got, err := dev.Forward(id)
		if err != nil {
			t.Fatalf("hybrid: %v", err)
		}
		top, gtop := 0, 0
		for i := range want {
			if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
				t.Fatalf("logit %d is %g", i, got[i])
			}
			d := float64(got[i] - want[i])
			num += d * d
			den += float64(want[i]) * float64(want[i])
			if want[i] > want[top] {
				top = i
			}
			if got[i] > got[gtop] {
				gtop = i
			}
		}
		if top == gtop {
			same++
		}
	}
	nmse := num / den
	t.Logf("%d of %d blocks on the card: NMSE %.3e, top token %d of %d", half, len(m.Layers), nmse, same, len(ids))
	if nmse == 0 {
		t.Fatal("bit-identical: the card's blocks did not run")
	}
	if nmse > 2e-2 || same < len(ids)*3/4 {
		t.Fatalf("out of the band: NMSE %.3e, top token %d of %d", nmse, same, len(ids))
	}
}
