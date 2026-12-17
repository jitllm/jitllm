package engine

import (
	"errors"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestASegmentPictureTheCardCannotHoldRuns places HunyuanOCR's segment on each
// device and encodes a picture wider than the set the placement built, on
// cards with less room than a whole set at the picture's width takes. Each
// arm is held to the CPU device's rows:
//
//   - room for every block and the set's growth: the picture runs whole on
//     the card (the control);
//   - room for every block and half the growth: the set takes the picture in
//     row chunks (nn.RowChunker), every block still on the card;
//   - room for every block and no more once the placement has formed the
//     picture's widths whole (another model or process took the rest): segment
//     blocks go to the CPU device before the picture's first block runs, and
//     the rest run on the card;
//   - the same with relocation off: the picture is refused for room
//     (ErrNoRoom), naming room and what to set.
func TestASegmentPictureTheCardCannotHoldRuns(t *testing.T) {
	text, proj := testmodels.Path("hunyuanvl/HunyuanOCR-Q8_0.gguf"), testmodels.Path("hunyuanvl/mmproj-HunyuanOCR-Q8_0.gguf")
	if !sourcePresent(text, proj) {
		testmodels.Missing(t, "MODEL MISSING: %s and %s (see docs/testing.md) -- this gate proved nothing", text, proj)
	}
	m, err := model.Open(jlmOfPair(t, text, proj))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	const w, h = 640, 320
	rgb := make([]byte, 3*w*h)
	for i := range rgb {
		rgb[i] = byte(i*37 + i/97*11)
	}
	img := rgbPicture(rgb, w, h)
	host := testInstance(t, m, 64)
	want, err := testEncodePicture(host, img)
	if err != nil {
		t.Fatal(err)
	}
	want = slices.Clone(want)
	host.Close()
	nb := len(pixelGraphs(m).Blocks)
	// A refusal's note on what the front end does not state reads a segment
	// block as the segment's, not as a text block past the model.
	if u, err := m.UncoveredAt(m.SegmentBase() + nb - 1); u != model.Covered || err != nil {
		t.Fatalf("the segment's last block reads as %v, %v; want covered", u, err)
	}
	sq, _ := squareOf(t, pixelGraphs(m), w, h, 0)
	rows := pixelGraphs(m).Lead + sq.Gw*sq.Gh + pixelGraphs(m).Tail
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			// place opens dev with budget bytes (0: the card's) and places
			// every segment block on it.
			place := func(budget uint64) (*gpu.GPU, *Instance) {
				t.Helper()
				opts := []gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff)}
				if budget > 0 {
					opts = append(opts, gpu.WithBudget(sched.Bytes(budget)))
				}
				d, err := openGPU(t, opts...)
				if err != nil || d == nil {
					noDevice(t, dev, err)
				}
				s := testInstance(t, m, 64)
				s.SetDeviceFallback(false)
				if err := readyOf(s, model.InputPixels); err != nil {
					t.Fatal(err)
				}
				if err := runOf(s, model.InputPixels).s.SetDeviceLayers(d, nb); err != nil {
					t.Fatal(err)
				}
				if n := runOf(s, model.InputPixels).s.GPULayers(); n != nb {
					t.Fatalf("%d of the segment's %d blocks placed on %s with a budget of %d: %s", n, nb, dev, budget, d.Err())
				}
				return d, s
			}
			// held holds an encode's rows to the CPU device's.
			held := func(arm string, got []float32) {
				t.Helper()
				e, worst := nmseOf(got, want)
				t.Logf("%s, %s: NMSE %.3e, max|d| %.3g from the CPU device's rows", dev, arm, e, worst)
				if math.IsNaN(e) || e > 1e-3 {
					t.Fatalf("%s on %s: the picture's rows sit at NMSE %.3e from the CPU device's", arm, dev, e)
				}
			}

			// tight leaves d a megabyte past what it holds.
			tight := func(d *gpu.GPU) {
				t.Helper()
				if _, err := d.SetBudget(d.Stats().BudgetUsed + 1<<20); err != nil {
					t.Fatal(err)
				}
			}
			d, s := place(0)
			st := d.Stats()
			used, first := st.BudgetUsed, st.SegmentRows
			got, err := testEncodePicture(s, img)
			if err != nil {
				t.Fatal(err)
			}
			held("whole on the card", got)
			grown := d.Stats().BudgetUsed - used
			s.Close()
			d.Close()
			if rows <= first || grown == 0 {
				t.Fatalf("a picture of %d rows over a set built for %d grew the budget by %d bytes: no wider than the set, this gate proves nothing",
					rows, first, grown)
			}
			t.Logf("%s: %d segment blocks, a set of %d rows placed in %d bytes, a %d-row picture grows it by %d", dev, nb, first, used, rows, grown)

			d, s = place(used + grown/2)
			got, err = testEncodePicture(s, img)
			if err != nil {
				t.Fatalf("half the set's growth on %s: %v", dev, err)
			}
			held("row-chunked", got)
			if st := d.Stats(); st.SegmentChunked == 0 || st.SegmentPhases == 0 || runOf(s, model.InputPixels).s.GPULayers() != nb {
				t.Fatalf("half the set's growth on %s: %d chunked sets, %d phase calls, %d of %d blocks on the card; "+
					"want the picture row-chunked with every block on the card", dev, st.SegmentChunked, st.SegmentPhases, runOf(s, model.InputPixels).s.GPULayers(), nb)
			}
			s.Close()
			d.Close()

			d, s = place(0)
			tight(d)
			got, err = testEncodePicture(s, img)
			if err != nil {
				t.Fatalf("no room for the set's growth on %s: %v", dev, err)
			}
			held("blocks moved to the CPU device", got)
			ts := runOf(s, model.InputPixels).s
			if on := ts.GPULayers(); on == nb || on == 0 || ts.Relocations() == 0 || ts.Evacuations().Declined != 0 {
				t.Fatalf("no room for the set's growth on %s: %d of %d blocks on the card, %d relocated, %d declined; "+
					"want some moved to the CPU device before the picture and none declined", dev, on, nb, ts.Relocations(), ts.Evacuations().Declined)
			}
			t.Logf("%s: %d of %d segment blocks moved to the CPU device for the picture's room", dev, ts.Relocations(), nb)
			s.Close()
			d.Close()

			d, s = place(0)
			tight(d)
			defer d.Close()
			defer s.Close()
			runOf(s, model.InputPixels).s.SetRelocate(false)
			_, err = testEncodePicture(s, img)
			switch {
			case err == nil:
				t.Fatalf("no room for the set's growth on %s and relocation off: the picture encoded", dev)
			case !errors.Is(err, ErrNoRoom) || !strings.Contains(err.Error(), "relocation is off"):
				t.Fatalf("no room for the set's growth on %s and relocation off: %v; want a refusal for room naming relocation", dev, err)
			case strings.Contains(err.Error(), "the front end"):
				t.Fatalf("a refusal for room on %s calls the segment block's graph unverified: %v", dev, err)
			}
			t.Logf("%s, relocation off: %v", dev, err)
		})
	}
}
