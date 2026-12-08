package engine

import (
	"testing"

	"github.com/jitllm/jitllm/model"
)

// kimodoMotion is the one Kimodo container: the encoder, with the
// SOMA denoiser as its tower.
func kimodoMotion(t *testing.T) string {
	return kimodoContainer(t, "kimodo-soma-test", "Kimodo-SOMA-RP-v1")
}

// TestKimodoMotionLowers opens the Kimodo container: its motion denoiser
// lowers into a step's graphs -- an entry over the three windows of the
// longest motion's rows, one block for each layer of both stages, a head of
// a row per window row -- and a readout of a row per frame, each verified
// against the tensors it binds; the denoiser's blocks are tower blocks
// after the text's.
func TestKimodoMotionLowers(t *testing.T) {
	m, err := model.Open(kimodoMotion(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	mo, mg := m.Container.Vision().Motion, m.Motion
	if mo == nil || mg == nil {
		t.Fatalf("the container's motion denoiser %v lowered to %v", mo != nil, mg != nil)
	}
	rows := 3 * int(mo.TextRows+2+mo.MaxFrames)
	if len(mg.Blocks) != mo.MotionBlocks() || mg.Rows != rows || mg.Head == nil || mg.Readout == nil {
		t.Fatalf("%d blocks of %d over %d rows (want %d), head %v, readout %v",
			len(mg.Blocks), mo.MotionBlocks(), mg.Rows, rows, mg.Head != nil, mg.Readout != nil)
	}
	if got := len(m.Layers) - m.TowerBase; got != mo.MotionBlocks() {
		t.Fatalf("%d tower layers after the text's, want %d", got, mo.MotionBlocks())
	}
	out := mg.Readout.Values[mg.Readout.Out[0]]
	if want := int(3 + 2 + 4 + 21*mo.Joints + 3); out.Width != want || out.Rows != int(mo.MaxFrames) {
		t.Fatalf("the readout writes %d rows of %d, want %d of %d", out.Rows, out.Width, mo.MaxFrames, want)
	}
}
