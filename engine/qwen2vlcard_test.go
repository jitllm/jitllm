package engine

import (
	"math"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/nn"
)

// TestQwen2VLPictureRunsOnTheCard places the Qwen2-VL family's picture inputs on each
// device -- every block, then half of them with the rest on the CPU device --
// and holds the picture's rows to the CPU device's: the blocks' grid rotary
// read from the card's own table and, on Qwen2.5-VL's, the windowed blocks'
// row windows (graph.Attrs.RowWindows) beside the whole-blocks a picture runs through;
// Kimi-VL's, its 2-D rotary in complex pairs; and HunyuanVL's, blocks with
// no rotary under a head that frames the merged rows; and PaddleOCR-VL's,
// its table resampled half-pixel and its raster patches merged 2x2.
func TestQwen2VLPictureRunsOnTheCard(t *testing.T) {
	for _, name := range append(qvlPictureInputs(), "synth-kimivl", "synth-hunyuanvl", "synth-paddleocrvl") {
		t.Run(name, func(t *testing.T) {
			m, g, openOpts := openQVLPictures(t, name)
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
						if err := readyOf(s, jlm.FrontInputPixels); err != nil {
							t.Fatal(err)
						}
						if err := placeRangeOn(s, jlm.FrontInputPixels, d, devName(dev), blocks); err != nil {
							t.Fatal(err)
						}
						if n := rangeOn(s, inputOf(s, jlm.FrontInputPixels)); n != blocks {
							s.Close()
							t.Fatalf("%d of the picture input's %d blocks placed on %s, want %d: %s", n, nb, dev, blocks, d.Err())
						}
						served := d.Stats().Steps.Served[nn.PartRows]
						got, encTaps, err := testEncodePictureTaps(s, img)
						got = slices.Clone(got)
						deep := slices.Clone(encTaps)
						if err == nil {
							// The head and taps run where the last block does.
							requirePartsOn(t, s, inputOf(s, jlm.FrontInputPixels), d, blocks == nb, served)
						}
						s.Close()
						if err != nil {
							t.Fatalf("%d blocks on %s: %v", blocks, dev, err)
						}
						// Every part the picture ran was formed at the placement.
						if st := d.Stats(); st.UnformedAtStep != 0 {
							t.Fatalf("%d of the picture input's parts formed at a step on %s, not at the placement", st.UnformedAtStep, dev)
						}
						e, worst := nmseOf(got, want)
						t.Logf("%s, %d of %d blocks a picture runs through: NMSE %.3e, max|d| %.3g from the CPU device's rows", dev, blocks, nb, e, worst)
						if math.IsNaN(e) || e > 1e-3 {
							t.Fatalf("%d of the blocks a picture's rows cross on %s sit at NMSE %.3e from the CPU device's rows", blocks, dev, e)
						}
						// Qwen3-VL's taps are the rows the blocks before them left on the card.
						if len(deep) != len(wantDeep) {
							t.Fatalf("%d tap values on %s, %d on the CPU device", len(deep), dev, len(wantDeep))
						}
						if len(deep) > 0 {
							de, dw := nmseOf(deep, wantDeep)
							t.Logf("%s, %d of %d blocks a picture runs through: taps at NMSE %.3e, max|d| %.3g", dev, blocks, nb, de, dw)
							if math.IsNaN(de) || de > 1e-3 {
								t.Fatalf("the taps over %d of the blocks a picture's rows cross on %s sit at NMSE %.3e from the CPU device's", blocks, dev, de)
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
