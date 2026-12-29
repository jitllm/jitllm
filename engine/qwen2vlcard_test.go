package engine

import (
	"math"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// TestQwen2VLTowerRunsOnTheCard places the Qwen2-VL family's towers on each
// device -- every block, then half of them with the rest on the CPU device --
// and holds the picture's rows to the CPU device's: the blocks' grid rotary
// read from the card's own table and, on Qwen2.5-VL's, the windowed blocks'
// row windows (graph.Attrs.RowWindows) beside the whole-picture blocks;
// Kimi-VL's, its 2-D rotary in complex pairs; and HunyuanVL's, blocks with
// no rotary under a head that frames the merged rows; and PaddleOCR-VL's,
// its table resampled half-pixel and its raster patches merged 2x2.
func TestQwen2VLTowerRunsOnTheCard(t *testing.T) {
	for _, name := range append(qvlTowers(), "synth-kimivl", "synth-hunyuanvl", "synth-paddleocrvl") {
		t.Run(name, func(t *testing.T) {
			m, g, openOpts := openQVLTower(t, name)
			defer m.Close()
			img := rgbPicture(g.Image.RGB, g.Image.W, g.Image.H)
			host := testInstance(t, m, 64, openOpts...)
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
					var whole []float32
					for _, blocks := range []int{nb, nb / 2} {
						s := testInstance(t, m, 64, openOpts...)
						s.SetDeviceFallback(false)
						if err := readyOf(s, jlm.ReadsPixels); err != nil {
							t.Fatal(err)
						}
						if err := runOf(s, jlm.ReadsPixels).s.SetDeviceLayers(d, blocks); err != nil {
							t.Fatal(err)
						}
						if n := runOf(s, jlm.ReadsPixels).s.GPULayers(); n != blocks {
							s.Close()
							t.Fatalf("%d of the tower's %d blocks placed on %s, want %d: %s", n, nb, dev, blocks, d.Err())
						}
						before := d.Stats()
						got, encTaps, err := testEncodePictureTaps(s, img)
						got = slices.Clone(got)
						deep := slices.Clone(encTaps)
						s.Close()
						if err != nil {
							t.Fatalf("%d blocks on %s: %v", blocks, dev, err)
						}
						requireAttendsInTiles(t, dev, d, m, before, blocks)
						// Every part the picture ran was formed at the placement.
						if st := d.Stats(); st.UnformedAtStep != 0 {
							t.Fatalf("%d of the tower's parts formed at a step on %s, not at the placement", st.UnformedAtStep, dev)
						}
						e, worst := nmseOf(got, want)
						t.Logf("%s, %d of %d tower blocks: NMSE %.3e, max|d| %.3g from the CPU device's rows", dev, blocks, nb, e, worst)
						if math.IsNaN(e) || e > 1e-3 {
							t.Fatalf("%d of the tower's blocks on %s sit at NMSE %.3e from the CPU device's rows", blocks, dev, e)
						}
						// Qwen3-VL's taps are the rows the blocks before them left on the card.
						if len(deep) != len(wantDeep) {
							t.Fatalf("%d tap values on %s, %d on the CPU device", len(deep), dev, len(wantDeep))
						}
						if len(deep) > 0 {
							de, dw := nmseOf(deep, wantDeep)
							t.Logf("%s, %d of %d tower blocks: taps at NMSE %.3e, max|d| %.3g", dev, blocks, nb, de, dw)
							if math.IsNaN(de) || de > 1e-3 {
								t.Fatalf("the taps over %d of the tower's blocks on %s sit at NMSE %.3e from the CPU device's", blocks, dev, de)
							}
						}
						if whole == nil {
							whole = got
							continue
						}
						// The two seams run different blocks on the card: rows
						// equal to the bit would be one placement measured twice.
						e, worst = nmseOf(got, whole)
						t.Logf("%s: the half seam at NMSE %.3e, max|d| %.3g from the whole seam's rows", dev, e, worst)
						if slices.Equal(got, whole) {
							t.Fatalf("on %s the half seam's rows are the whole seam's to the bit", dev)
						}
					}
				})
			}
		})
	}
}

// pictureHeadDim is the head width of the picture run's first attending
// block.
func pictureHeadDim(m *model.Model) int {
	for _, b := range pixelGraphs(m).Blocks {
		for _, o := range b.Ops {
			if o.Kind == graph.OpAttend {
				return o.Attr.HeadDim
			}
		}
	}
	return 0
}

// requireAttendsInTiles holds the attention of each of a picture's first
// blocks blocks, placed on a card, to one launch a call of a form that
// stages a tile of rows' keys once for every row of it (composer.Flash),
// since before: a run's rows are one sequence's, and a block reading its
// rows' windows (graph.Attrs.RowWindows) reads them in the same chain. A
// picture may be several calls (a tiled picture's squares), each a step of
// every block (nn.ComposedTower). On a card whose matrix unit takes the
// composer's tiles (CUDA's) the form holds the unit's codes beside the tiled
// ones and the call's rows pick between them (composer.Band); on one whose
// unit the form does not take (Vulkan on a V100, which states no cooperative
// matrix) it runs in tiles on the float units. An attention the form splits
// past some history launches its partials and their merge
// (Stats.SplitAttends), two launches of the one form. A block in neither
// form runs the partitions.
func requireAttendsInTiles(t *testing.T, dev string, d *gpu.GPU, m *model.Model, before gpu.Stats, blocks int) {
	t.Helper()
	attends, windowed := 0, 0
	for _, g := range pixelGraphs(m).Blocks[:blocks] {
		at, win := false, false
		for _, o := range g.Ops {
			if o.Kind == graph.OpAttend {
				at, win = true, win || o.Attr.RowWindows
			}
		}
		if at {
			attends++
		}
		if win {
			windowed++
		}
	}
	headDim := pictureHeadDim(m)
	st := d.Stats()
	at := st.AttendPart(nn.ComposedTower) - before.AttendPart(nn.ComposedTower)
	ti := st.TiledPart(nn.ComposedTower) - before.TiledPart(nn.ComposedTower)
	split := st.SplitAttends - before.SplitAttends
	steps, _ := st.ServedPart(nn.ComposedTower)
	was, _ := before.ServedPart(nn.ComposedTower)
	steps -= was
	if steps == 0 || steps%blocks != 0 {
		t.Fatalf("%s: the picture's %d blocks on the card served %d steps, not a whole number of calls", dev, blocks, steps)
	}
	calls := steps / blocks
	runs := at + ti - split/2
	t.Logf("%s: of the picture's %d blocks on the card %d attend, %d of them in row windows, over %d calls: %d launches on the matrix unit, %d in tiles (%d of them a split's partials and merges), %d attentions in the partitions; heads %d wide",
		dev, blocks, attends, windowed, calls, at, ti, split, calls*attends-runs, headDim)
	switch {
	case headDim%4 != 0:
	case split%2 != 0 || runs != calls*attends:
		t.Fatalf("%s: the picture's %d attending blocks on the card ran %d launches on the matrix unit and %d in tiles, %d of them a split's, over %d calls: not one attention each a call", dev, attends, at, ti, split, calls)
	}
}
