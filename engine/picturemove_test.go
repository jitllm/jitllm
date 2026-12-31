package engine

import (
	"math"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/nn"
)

// picturesMoveBetweenDevices, an arm of TestBlocksMoveBetweenDevices, moves the blocks a picture's rows cross between a
// card and the CPU device between pictures (Instance.MoveBlocks on the
// picture input's instance): every block on the card, all of them to the CPU, then
// back. Each picture's rows are its placement's -- on the CPU device the CPU
// instance's to the bit, back on the card the card's first rows to the bit --
// so a move carries nothing a picture leaves (the run's history is its own,
// kvLayout.callOnly) and composes nothing at a step. Qwen2-VL's, Qwen2.5-VL's
// windowed, Qwen3-VL's tapped and PaddleOCR-VL's raster picture inputs; the card's
// rows must not be the CPU's to the bit, or the gate could not tell the
// placements apart.
func picturesMoveBetweenDevices(t *testing.T) {
	t.Run("d1-omni-audio", clipInputBlocksMoveBetweenDevices)
	for _, name := range []string{"synth-qwen2vl", "synth-qwen25vl", "synth-qwen3vl", "synth-paddleocrvl"} {
		t.Run(name, func(t *testing.T) {
			m, g, opts := openQVLPictures(t, name)
			defer m.Close()
			img := rgbPicture(g.Image.RGB, g.Image.W, g.Image.H)
			host := testInstance(t, m, 64, opts...)
			want, encTaps, err := testEncodePictureTaps(host, img)
			if err != nil {
				t.Fatal(err)
			}
			want = slices.Clone(want)
			wantDeep := slices.Clone(encTaps)
			host.Close()
			nb := len(pixelGraphs(m).Blocks)
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					d, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
					if err != nil || d == nil {
						noDevice(t, dev, err)
					}
					defer d.Close()
					s := testInstance(t, m, 64, opts...)
					defer s.Close()
					s.SetDeviceFallback(false)
					if err := readyOf(s, jlm.FrontInputPixels); err != nil {
						t.Fatal(err)
					}
					rt := inputOf(s, jlm.FrontInputPixels)
					if err := placeRangeOn(s, jlm.FrontInputPixels, d, devName(dev), nb); err != nil {
						t.Fatal(err)
					}
					if n := rangeOn(s, rt); n != nb {
						t.Fatalf("%d of the picture input's %d blocks placed on %s: %s", n, nb, dev, d.Err())
					}
					at, _ := s.DeviceOf(rt.frame.lo)
					encode := func(where string) ([]float32, []float32) {
						t.Helper()
						rows, encTaps, err := testEncodePictureTaps(s, img)
						if err != nil {
							t.Fatalf("%s: %v", where, err)
						}
						return slices.Clone(rows), slices.Clone(encTaps)
					}
					served := d.Stats().Steps.Served[nn.PartRows]
					card, cardDeep := encode("every block on " + dev)
					requirePartsOn(t, s, rt, d, true, served)
					if e, _ := nmseOf(card, want); math.IsNaN(e) || e > 1e-3 {
						t.Fatalf("the picture input on %s sits at NMSE %.3e from the CPU device's rows", dev, e)
					}
					if slices.Equal(card, want) {
						t.Fatalf("the picture input's rows on %s are the CPU device's to the bit: the gate cannot tell them apart", dev)
					}
					if _, err := s.MoveBlocks(rt.frame.lo, rt.frame.hi, nn.CPU); err != nil {
						t.Fatal(err)
					}
					if n := rangeOn(s, rt); n != 0 {
						t.Fatalf("%d of the blocks a picture's rows cross are left on %s after a move to the CPU", n, dev)
					}
					cpu, cpuDeep := encode("moved to the CPU")
					requirePartsOn(t, s, rt, d, false, 0)
					if !slices.Equal(cpu, want) || !slices.Equal(cpuDeep, wantDeep) {
						e, _ := nmseOf(cpu, want)
						t.Fatalf("moved off %s to the CPU device, the rows sit at NMSE %.3e from a CPU instance's", dev, e)
					}
					mv, err := s.MoveBlocks(rt.frame.lo, rt.frame.hi, at)
					if err != nil {
						t.Fatal(err)
					}
					if n := rangeOn(s, rt); n != nb {
						t.Fatalf("%d of the picture input's %d blocks came back to %s (declined %v)", n, nb, at, mv.Declined)
					}
					served = d.Stats().Steps.Served[nn.PartRows]
					back, backDeep := encode("moved back to " + dev)
					requirePartsOn(t, s, rt, d, true, served)
					if !slices.Equal(back, card) || !slices.Equal(backDeep, cardDeep) {
						e, _ := nmseOf(back, card)
						t.Fatalf("back on %s, the rows sit at NMSE %.3e from the card's first rows", dev, e)
					}
					if st := d.Stats(); st.UnformedAtStep != 0 {
						t.Fatalf("%d of the picture input's parts formed at a step on %s", st.UnformedAtStep, dev)
					}
					t.Logf("%s: %d blocks to the CPU and back, each picture its placement's rows to the bit", dev, nb)
				})
			}
		})
	}
}

// clipInputBlocksMoveBetweenDevices is the same gate over d1-omni's audio
// chain: placed on a card by the instance's placement, brought to the CPU
// device and sent back between clips. On the CPU device the rows are a CPU
// instance's to the bit, back on the card the card's first rows to the bit.
func clipInputBlocksMoveBetweenDevices(t *testing.T) {
	m := d1OmniOpen(t)
	defer m.Close()
	clip, _ := voiceClip(t)
	host := testInstance(t, m, 256)
	want, err := testEncodeClip(host, clip)
	if err != nil {
		t.Fatal(err)
	}
	want = slices.Clone(want)
	host.Close()
	nb := len(pcmGraphs(m).Blocks)
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			d, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
			if err != nil || d == nil {
				noDevice(t, dev, err)
			}
			defer d.Close()
			s := testInstance(t, m, 256)
			defer s.Close()
			s.SetDeviceFallback(false)
			if err := s.SetDeviceLayers(d, -1); err != nil {
				t.Fatalf("%v (%s)", err, d.Err())
			}
			if n := placedBlocks(s, inputOf(s, jlm.FrontInputSamples)); n != nb {
				t.Fatalf("%d of the clip input's %d blocks placed on %s: %s", n, nb, dev, d.Err())
			}
			encode := func(where string) []float32 {
				t.Helper()
				rows, err := testEncodeClip(s, clip)
				if err != nil {
					t.Fatalf("%s: %v", where, err)
				}
				return slices.Clone(rows)
			}
			card := encode("every block on " + dev)
			if e, _ := nmseOf(card, want); math.IsNaN(e) || e > 1e-3 {
				t.Fatalf("the clip input on %s sits at NMSE %.3e from the CPU device's rows", dev, e)
			}
			if slices.Equal(card, want) {
				t.Fatalf("the audio rows on %s are the CPU device's to the bit: the gate cannot tell them apart", dev)
			}
			if err := placeRangeOn(s, jlm.FrontInputSamples, d, devName(dev), 0); err != nil {
				t.Fatal(err)
			}
			if n := placedBlocks(s, inputOf(s, jlm.FrontInputSamples)); n != 0 {
				t.Fatalf("%d of the blocks a clip's rows cross are left on %s after a move to the CPU", n, dev)
			}
			if cpu := encode("moved to the CPU"); !slices.Equal(cpu, want) {
				e, _ := nmseOf(cpu, want)
				t.Fatalf("moved off %s to the CPU device, the rows sit at NMSE %.3e from a CPU instance's", dev, e)
			}
			if err := placeRangeOn(s, jlm.FrontInputSamples, d, devName(dev), nb); err != nil {
				t.Fatal(err)
			}
			if back := encode("moved back to " + dev); !slices.Equal(back, card) {
				e, _ := nmseOf(back, card)
				t.Fatalf("back on %s, the rows sit at NMSE %.3e from the card's first rows", dev, e)
			}
			if st := d.Stats(); st.UnformedAtStep != 0 {
				t.Fatalf("%d of the audio's parts formed at a clip on %s", st.UnformedAtStep, dev)
			}
			t.Logf("%s: %d blocks a clip runs through to the CPU and back, each clip its placement's rows to the bit", dev, nb)
		})
	}
}
