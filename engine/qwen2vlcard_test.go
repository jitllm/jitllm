package engine

import (
	"math"
	"slices"
	"strings"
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
						unit, tiled := d.Stats().AttendPart(nn.EveryPart), d.Stats().TiledPart(nn.EveryPart)
						got, encTaps, err := testEncodePictureTaps(s, img)
						got = slices.Clone(got)
						deep := slices.Clone(encTaps)
						s.Close()
						if err != nil {
							t.Fatalf("%d blocks on %s: %v", blocks, dev, err)
						}
						requireAttendsInTiles(t, dev, d, unit, tiled, blocks, pictureHeadDim(m))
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

// requireAttendsInTiles holds a picture's blocks on a card to an attention
// that stages a tile of rows' keys once for every row of it (composer.Flash),
// a launch at least a block, since unit and tiled launches: a run's rows are
// one sequence's. On a card whose matrix unit takes the composer's tiles
// (CUDA's) it runs there; on one whose unit the form does not take (Vulkan
// on a V100, which states no cooperative matrix) it runs in tiles on the
// float units.
func requireAttendsInTiles(t *testing.T, dev string, d *gpu.GPU, unit, tiled, blocks, headDim int) {
	t.Helper()
	st := d.Stats()
	at, ti := st.AttendPart(nn.EveryPart)-unit, st.TiledPart(nn.EveryPart)-tiled
	t.Logf("%s: %d attention launches on the matrix unit and %d in tiles over %d blocks, heads %d wide", dev, at, ti, blocks, headDim)
	switch {
	case headDim%4 != 0:
	case strings.HasPrefix(dev, "cuda") && at < blocks:
		t.Fatalf("%s: the picture's %d blocks on the card ran %d attentions on the matrix unit", dev, blocks, at)
	case at+ti < blocks:
		t.Fatalf("%s: the picture's %d blocks on the card ran %d attentions on the matrix unit and %d in tiles", dev, blocks, at, ti)
	}
}
