package engine

import (
	"image"
	"image/color"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// headAndTaps is run tr's head's and taps' parts.
func headAndTaps(tr *rowsEntry) []int { return append([]int{tr.headAt}, tr.tapAt...) }

// partsOnCard is how many of run tr's head and taps are parts of a device.
func partsOnCard(s *Instance, tr *rowsEntry) int {
	n := 0
	for _, k := range headAndTaps(tr) {
		if s.rowsCardOf(k) != nil {
			n++
		}
	}
	return n
}

// onTheCPU runs f with the parts ks, wherever a card formed them, run on
// the CPU device.
func onTheCPU(s *Instance, ks []int, f func()) {
	held := make([]*nn.RowsPart, len(ks))
	for i, k := range ks {
		held[i], s.rowParts[k].part = s.rowParts[k].part, nil
	}
	defer func() {
		for i, k := range ks {
			s.rowParts[k].part = held[i]
		}
	}()
	f()
}

// requirePartsOn holds run tr's head and taps to the blocks they read.
// Where on, every block is on card g: every one is a part of g, each run
// there by the encode that moved g's served rows from served. Where not,
// each goes with its own block: formed on a card only where the block it
// reads is on one (a form left behind on a card counts), and where that
// block is, a part of the card or declined there by name.
func requirePartsOn(t *testing.T, s *Instance, tr *rowsEntry, g *gpu.GPU, on bool, served int) {
	t.Helper()
	want, ran := 1+len(tr.graphs.Taps), g.Stats().Steps.Served[nn.PartRows]-served
	switch {
	case on && partsOnCard(s, tr) != want:
		t.Fatalf("%d of the input's head and %d taps are parts of the card its last block is on (declined %v)",
			partsOnCard(s, tr), want-1, s.declines)
	case on && ran < want:
		t.Fatalf("the card ran %d rows parts over a picture, not its head and %d taps", ran, want-1)
	case on:
		return
	}
	held := 0
	for _, k := range headAndTaps(tr) {
		li := s.rowParts[k].block
		carded, blockOn := s.rowParts[k].part != nil, onDevice(s, li)
		if carded {
			held++
		}
		switch {
		case carded && !blockOn:
			t.Fatalf("the part over rows reading block %d is a part of a card the block is not on", li)
		case blockOn && !carded && !declinedPart(s, k):
			t.Fatalf("block %d is on a card, and %s is neither a part of that card nor declined there (declined %v)", li, s.rowParts[k].name(), s.declines)
		}
	}
	t.Logf("%d of the run's head and its %d taps are parts of a card, each with the block it reads", held, len(tr.tapAt))
}

// declinedPart is whether the card declined part k by its name, not only
// another part over the rows of the same block.
func declinedPart(s *Instance, k int) bool {
	prefix := s.rowParts[k].name() + " runs on the CPU device"
	for why := range s.declines {
		if strings.HasPrefix(why, prefix) {
			return true
		}
	}
	return false
}

// TestRowsPartsShareTheCardsRoom places a picture input whose head and taps,
// each formed at its largest picture, would outgrow the card holding
// buffers apart -- a real Qwen3-VL-30B picture input, its head and three taps at
// 65536 rows -- on each device, every block there: every one of them is a
// part of the card, run there, since they share one arena of passing
// buffers (they run one after another). The picture's rows and taps are
// held to the same blocks' with the head and taps on the CPU device, so the
// parts are held to their own error, not the blocks' (a real picture input's
// 27 blocks on CUDA's matrix unit sit near 1e-2 from the CPU device, as
// they did before the parts went to the card). Each part holding its own is
// the violation: on CUDA its last tap is declined for room. Vulkan's room
// holds all four apart, so there the violation passes.
// JITLLM_RUNPARTS_MODEL names the container.
func TestRowsPartsShareTheCardsRoom(t *testing.T) {
	path := testmodels.Resolve(envOr("JITLLM_RUNPARTS_MODEL", "Qwen3VL-30B-A3B-Instruct-Q4_K_M-vlm.jlm"))
	if _, err := os.Stat(path); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (JITLLM_RUNPARTS_MODEL names a picture container with taps) -- this gate proved nothing", err)
	}
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	tg := pixelGraphs(m)
	if tg == nil || len(tg.Taps) == 0 {
		t.Fatalf("%s states no picture input with taps: this gate proved nothing", path)
	}
	const w, h = 640, 480
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetNRGBA(x, y, color.NRGBA{uint8(x * 255 / w), uint8(y * 255 / h), uint8((x + y) & 255), 255})
		}
	}
	host := testInstance(t, m, 64)
	cpu, cpuDeep, err := testEncodePictureTaps(host, img)
	cpu, cpuDeep = slices.Clone(cpu), slices.Clone(cpuDeep)
	host.Close()
	if err != nil {
		t.Fatal(err)
	}
	nb := len(tg.Blocks)
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			d, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
			if err != nil || d == nil {
				noDevice(t, dev, err)
			}
			defer d.Close()
			s := testInstance(t, m, 64)
			defer s.Close()
			s.SetDeviceFallback(false)
			if err := readyOf(s, jlm.FrontInputPixels); err != nil {
				t.Fatal(err)
			}
			if err := placeRangeOn(s, jlm.FrontInputPixels, d, devName(dev), nb); err != nil {
				t.Fatal(err)
			}
			tr := inputOf(s, jlm.FrontInputPixels)
			if n := rangeOn(s, tr); n != nb {
				t.Fatalf("%d of the run's %d blocks placed on %s: %s", n, nb, dev, d.Err())
			}
			on := partsOnCard(s, tr)
			// The same blocks with the head and taps on the CPU device.
			var want, wantDeep []float32
			onTheCPU(s, headAndTaps(tr), func() {
				want, wantDeep, err = testEncodePictureTaps(s, img)
				want, wantDeep = slices.Clone(want), slices.Clone(wantDeep)
			})
			if err != nil {
				t.Fatal(err)
			}
			served := d.Stats().Steps.Served[nn.PartRows]
			got, deep, err := testEncodePictureTaps(s, img)
			if err != nil {
				t.Fatal(err)
			}
			e, worst := nmseOf(got, want)
			de, dw := nmseOf(deep, wantDeep)
			be, _ := nmseOf(want, cpu)
			bde, _ := nmseOf(wantDeep, cpuDeep)
			t.Logf("%s: %d of the head and %d taps on the card; rows at NMSE %.3e (max|d| %.3g), taps at %.3e (max|d| %.3g) from the same blocks' with them on the CPU device, which sit at %.3e and %.3e from the CPU device's",
				dev, on, len(tg.Taps), e, worst, de, dw, be, bde)
			requirePartsOn(t, s, tr, d, true, served)
			if len(deep) != len(wantDeep) || len(deep) == 0 || math.IsNaN(e) || math.IsNaN(de) || math.IsNaN(be) || e > 1e-3 || de > 1e-3 {
				t.Fatalf("on %s the rows sit at NMSE %.3e and %d tap values at %.3e from the %d the same blocks give with the head and taps on the CPU device",
					dev, e, len(deep), de, len(wantDeep))
			}
		})
	}
}
