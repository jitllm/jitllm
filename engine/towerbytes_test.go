package engine

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// TestTowerBlocksGiveTheCardItsBytesBack holds a chained tower -- Gemma 3n's
// vision tower and d1-omni's audio tower -- to the card's bytes: blocks
// placed on it raise them, blocks moved off give exactly those bytes back,
// a closed instance leaves the card at the bytes it held before it, and the
// next placement takes the same bytes again (the card empty of its
// predecessor) and reads its input's rows bit for bit. Two instances
// holding the same blocks share them: the first closing frees nothing while
// the second still reads them, and the second's close gives every byte
// back. The violation is the state this fix left: a part held after its
// placement let it go, which the first moved-off check reads as the bytes
// that never came back.
func TestTowerBlocksGiveTheCardItsBytesBack(t *testing.T) {
	t.Run("gemma3nv", func(t *testing.T) {
		m := openGemma3nV(t)
		defer m.Close()
		_, img := readG3nv(t)
		chainGivesItsBytesBack(t, m, len(pixelGraphs(m).Blocks), 64,
			func(s *Instance, d nn.PictureRowsDevice, n int) error { return s.PlaceChain(jlm.ReadsPixels, d, n) },
			func(s *Instance) ([]float32, error) { return testEncodePicture(s, img) })
	})
	t.Run("d1-omni-audio", func(t *testing.T) {
		m := d1OmniOpen(t)
		defer m.Close()
		clip, _ := voiceClip(t)
		chainGivesItsBytesBack(t, m, len(pcmGraphs(m).Blocks), 256,
			func(s *Instance, d nn.PictureRowsDevice, n int) error { return s.PlaceChain(jlm.ReadsSamples, d, n) },
			func(s *Instance) ([]float32, error) { return testEncodeClip(s, clip) })
	})
}

// chainGivesItsBytesBack is the gate above over the chained segment place
// puts on a card, encode running one of its inputs through an instance of
// seq rows.
func chainGivesItsBytesBack(t *testing.T, m *model.Model, nb, seq int,
	place func(*Instance, nn.PictureRowsDevice, int) error, encode func(*Instance) ([]float32, error)) {
	t.Helper()
	if nb == 0 {
		t.Fatal("the segment states no chained blocks: the gate has nothing to place")
	}
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			gd, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
			if err != nil || gd == nil {
				noDevice(t, dev, err)
			}
			defer gd.Close()
			start := gd.Bytes()
			s := testInstance(t, m, seq)
			if err := place(s, gd, nb); err != nil {
				s.Close()
				t.Fatalf("%d blocks on %s: %v (%s)", nb, dev, err, gd.Err())
			}
			placed := gd.Bytes()
			if placed <= start {
				s.Close()
				t.Fatalf("%s holds %d bytes with the tower's %d blocks placed on it, %d before them: the gate cannot see the placement", dev, placed, nb, start)
			}
			rows, err := encode(s)
			if err != nil {
				s.Close()
				t.Fatalf("%v (%s)", err, gd.Err())
			}
			rows = slices.Clone(rows)
			if !slices.ContainsFunc(rows, func(v float32) bool { return v != 0 }) {
				s.Close()
				t.Fatalf("the tower's rows on %s are every one zero: the gate ran no block", dev)
			}
			t.Logf("%s: %d blocks placed take %d bytes (%d before them, %d with the call's buffers)", dev, nb, placed-start, start, gd.Bytes())
			if err := place(s, gd, 0); err != nil {
				s.Close()
				t.Fatalf("%v (%s)", err, gd.Err())
			}
			if b := gd.Bytes(); b != start {
				s.Close()
				t.Fatalf("%s holds %d bytes after the tower's %d blocks moved off, %d before they came: %d never came back", dev, b, nb, start, b-start)
			}
			// The blocks come back and the instance closes holding them.
			if err := place(s, gd, nb); err != nil {
				s.Close()
				t.Fatalf("%v (%s)", err, gd.Err())
			}
			if b := gd.Bytes(); b != placed {
				s.Close()
				t.Fatalf("%s holds %d bytes with the %d blocks back on it, %d the first time they were placed", dev, b, nb, placed)
			}
			s.Close()
			if b := gd.Bytes(); b != start {
				t.Fatalf("%s holds %d bytes after the instance closed, %d before it came: %d never came back", dev, b, start, b-start)
			}
			// A second placement finds the card empty of the first's blocks:
			// it takes the same bytes again and reads the same rows.
			s2 := testInstance(t, m, seq)
			if err := place(s2, gd, nb); err != nil {
				s2.Close()
				t.Fatalf("%v (%s)", err, gd.Err())
			}
			if b := gd.Bytes(); b != placed {
				s2.Close()
				t.Fatalf("a second instance's %d blocks take %s from %d to %d bytes, the first's %d: the card is not empty of the first's", nb, dev, start, b, placed)
			}
			again, err := encode(s2)
			if err != nil {
				s2.Close()
				t.Fatalf("%v (%s)", err, gd.Err())
			}
			if !slices.Equal(again, rows) {
				s2.Close()
				t.Fatalf("the second instance's rows on %s are not the first's bit for bit", dev)
			}
			// Two instances holding the same blocks: one letting them go
			// leaves them on the card for the other, which still reads them.
			s3 := testInstance(t, m, seq)
			if err := place(s3, gd, nb); err != nil {
				s2.Close()
				s3.Close()
				t.Fatalf("%v (%s)", err, gd.Err())
			}
			two := gd.Bytes()
			if two-start >= 2*(placed-start) {
				s2.Close()
				s3.Close()
				t.Fatalf("two instances holding the %d blocks take %s to %d bytes, one instance's %d: the parts are copied per instance, not shared", nb, dev, two, placed)
			}
			t.Logf("%s: two instances holding the %d blocks take %d bytes, one %d", dev, nb, two-start, placed-start)
			s2.Close()
			if b := gd.Bytes(); b != two {
				s3.Close()
				t.Fatalf("%s holds %d bytes after one of two instances holding the %d blocks closed, %d while both held them", dev, b, nb, two)
			}
			held, err := encode(s3)
			if err != nil {
				s3.Close()
				t.Fatalf("the instance still holding the blocks: %v (%s)", err, gd.Err())
			}
			if !slices.Equal(held, rows) {
				s3.Close()
				t.Fatalf("with the other instance closed, the rows on %s are not the first's bit for bit", dev)
			}
			s3.Close()
			if b := gd.Bytes(); b != start {
				t.Fatalf("%s holds %d bytes after the last of two instances closed, %d before either came: %d never came back", dev, b, start, b-start)
			}
			t.Logf("%s: %d blocks' %d bytes came back at a move off, at a close, and at the last of two instances sharing them", dev, nb, placed-start)
		})
	}
}
