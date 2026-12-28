package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
)

// TestSpeculationComposesOnce: an instance's speculations share one draft
// session, so only its first composes: a second and third Speculator on the
// instance, each started and run a round, ask the composer for nothing
// (Instance.Account's Asks), and draw the tokens the first drew for the same
// seed.
func TestSpeculationComposesOnce(t *testing.T) {
	m, openOpts := openSpecModel(t, "synth-qwen35-hybrid-mtp.gguf", WithKVF16(false))
	defer m.Close()
	cd, err := OpenCPU()
	if err != nil {
		t.Fatal(err)
	}
	defer cd.Close()
	in := testInstance(t, m, 32, append(append([]Option(nil), openOpts...), WithCPU(cd))...)
	defer in.Close()
	prompt := m.Vocab.Encode("The capital of France is", true)
	round := func() []int32 {
		in.Reset()
		sp, err := in.Speculate(WithSpecDraft(2))
		if err != nil {
			t.Fatal(err)
		}
		defer sp.Close()
		sm := &Sampler{Temp: 1, TopK: 6, Seed: 7}
		y, err := sp.Start(prompt, sm)
		if err != nil {
			t.Fatal(err)
		}
		ys, err := sp.Next(sm)
		if err != nil {
			t.Fatal(err)
		}
		return append([]int32{y}, ys...)
	}
	first := round()
	c0 := in.Account(device.CPU).Asks
	for i := range 2 {
		got := round()
		if n := in.Account(device.CPU).Asks - c0; n != 0 {
			t.Fatalf("speculation %d asked the composer %d times", i+2, n)
		}
		if len(got) != len(first) {
			t.Fatalf("speculation %d drew %v, the first %v", i+2, got, first)
		}
		for j := range got {
			if got[j] != first[j] {
				t.Fatalf("speculation %d drew %v, the first %v", i+2, got, first)
			}
		}
	}
	t.Logf("three speculations, the draft composed once; each drew %v", first)
}

// TestChangingTheCountComposesNothing: a session drafting every count from
// none to the deepest, in the order the adaptive count may move, asks the
// composer for nothing once a first session drafted -- the verification's
// forms are made for the widest round (SpecRows) and run narrower -- on the
// CPU device and on a card.
func TestChangingTheCountComposesNothing(t *testing.T) {
	m, openOpts := openSpecModel(t, "synth-qwen35-hybrid-mtp.gguf", WithKVF16(false))
	defer m.Close()
	prompt := m.Vocab.Encode("The capital of France is", true)
	counts := []int{0, specMaxDraft, 1, 3, 0, 2, specMaxDraft, 1}
	session := func(in *Instance) {
		in.Reset()
		sp, err := in.Speculate(withSpecSchedule(counts))
		if err != nil {
			t.Fatal(err)
		}
		defer sp.Close()
		if _, err := sp.Start(prompt, nil); err != nil {
			t.Fatal(err)
		}
		for range 2 * len(counts) {
			if _, err := sp.Next(nil); err != nil {
				t.Fatal(err)
			}
		}
		if sp.Stats().Drafted == 0 {
			t.Fatal("the session drafted nothing")
		}
	}
	t.Run("cpu", func(t *testing.T) {
		cd, err := OpenCPU()
		if err != nil {
			t.Fatal(err)
		}
		defer cd.Close()
		in := testInstance(t, m, 96, append(append([]Option(nil), openOpts...), WithCPU(cd))...)
		defer in.Close()
		session(in)
		c0 := in.Account(device.CPU).Asks
		session(in)
		if n := in.Account(device.CPU).Asks - c0; n != 0 {
			t.Fatalf("counts %v asked the composer %d times", counts, n)
		}
	})
	for _, spec := range testdevices.Specs("cuda:0", "vulkan:0", "metal") {
		t.Run(spec, func(t *testing.T) {
			g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff)}, testTierOpts(t)...)...)
			if err != nil || g == nil {
				noDevice(t, spec, err)
			}
			defer g.Close()
			in := testInstance(t, m, 96, openOpts...)
			defer in.Close()
			if err := in.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			if in.GPULayers() != m.Cfg.NLayer {
				t.Fatalf("placed %d of %d blocks: %v", in.GPULayers(), m.Cfg.NLayer, g.Err())
			}
			session(in)
			was := cardComposed(g)
			c0 := in.Account(device.CPU).Asks
			session(in)
			composedNothingSince(t, g, was, "counts changing")
			if n := in.Account(device.CPU).Asks - c0; n != 0 {
				t.Fatalf("counts %v asked the CPU's composer %d times", counts, n)
			}
		})
	}
}
