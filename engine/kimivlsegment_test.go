package engine

import (
	"math"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
)

// TestKimiVLSegmentMatchesTransformers holds Kimi-VL's stated segment to
// Moonshot's own code on synth-kimivl (scripts/kimivlgold.py): the picture
// op on a picture past a lowered patch limit -- scaled down by Pillow's
// bicubic filter, padded black to whole 2x2 windows and normalised -- to
// every sample, and the segment's rows for the prompt's picture to the
// reference's at the engine's arithmetic (embd_a8). Each part has its
// violation: the limit doubled, which keeps the picture's own size, and the
// rotary's column and row pairs swapped.
func TestKimiVLSegmentMatchesTransformers(t *testing.T) {
	m, g, openOpts := openQVLSegment(t, "synth-kimivl")
	defer m.Close()
	tg := pixelGraphs(m)
	if tg == nil || tg.GridDiv != 0 || tg.Geometry.Bounds.Unit != int32(2*tg.Patch) || len(tg.Classes) < 2 {
		t.Fatalf("the segment is %+v: want rows that advance as text and a picture under a patch limit, padded to 2x2 windows", tg)
	}
	s := testInstance(t, m, 64, openOpts...)
	defer s.Close()

	stated := tg.Geometry
	limit := func(n int) func(s *jlm.PreStep) { return func(s *jlm.PreStep) { s.Ints[1] = int32(n) } }
	restateStep(t, m, "synth-kimivl", "limit_pad", limit(g.Prep.Max))
	px, sq := segmentPixels(t, s, rgbPicture(g.Prep.RGB, g.Prep.W, g.Prep.H))
	if sq.Gw*tg.Patch != g.Prep.OutW || sq.Gh*tg.Patch != g.Prep.OutH {
		t.Fatalf("a %dx%d picture padded to %dx%d, the processor's %dx%d", g.Prep.W, g.Prep.H,
			sq.Gw*tg.Patch, sq.Gh*tg.Patch, g.Prep.OutW, g.Prep.OutH)
	}
	if len(px) != len(g.Prep.PX) {
		t.Fatalf("%d samples, the processor's %d", len(px), len(g.Prep.PX))
	}
	differ := 0
	for i, v := range px {
		if !(math.Abs(float64(v-g.Prep.PX[i])) < 2e-4) {
			differ++
		}
	}
	if differ > 0 {
		t.Fatalf("%d of %d samples differ from the processor's", differ, len(px))
	}
	t.Logf("a %dx%d picture resized to %dx%d and padded to %dx%d: every one of %d samples the processor's",
		g.Prep.W, g.Prep.H, sq.Ow, sq.Oh, sq.Gw*tg.Patch, sq.Gh*tg.Patch, len(px))
	restateStep(t, m, "synth-kimivl", "limit_pad", limit(2*g.Prep.Max))
	if _, bad := segmentPixels(t, s, rgbPicture(g.Prep.RGB, g.Prep.W, g.Prep.H)); bad.Gw*tg.Patch == g.Prep.OutW &&
		bad.Gh*tg.Patch == g.Prep.OutH {
		t.Fatal("VIOLATION: a limit doubled reaches the processor's size")
	}
	tg.Geometry = stated

	img := rgbPicture(g.Image.RGB, g.Image.W, g.Image.H)
	rows, err := testEncodePicture(s, img)
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != len(g.Image.EmbdA8) {
		t.Fatalf("%d values, the reference's segment %d", len(rows), len(g.Image.EmbdA8))
	}
	nmse, worst := nmseOf(rows, g.Image.EmbdA8)
	f32, _ := nmseOf(rows, g.Image.Embd)
	t.Logf("the segment's %d rows: NMSE %.3e, max|d| %.3g at the engine's arithmetic (%.3e against the f32 segment)",
		len(rows)/int(m.Container.Vision().ProjDim), nmse, worst, f32)
	if !(nmse < 2e-3) {
		t.Fatalf("the segment's rows are NMSE %.3e from the reference's (bound 2e-3)", nmse)
	}
	clean := append([]float32(nil), rows...)
	// The violation: each column pair turned by the row and each row pair by
	// the column.
	rec := m.Container.Vision().Segment
	runs := append(rec.Block.Rope.Runs[:0:0], rec.Block.Rope.Runs...)
	for i := range rec.Block.Rope.Runs {
		rec.Block.Rope.Runs[i].Axis = 1 - rec.Block.Rope.Runs[i].Axis
	}
	swapped, err := m.BuildSegment(model.InputPixels, 0)
	copy(rec.Block.Rope.Runs, runs)
	if err != nil {
		t.Fatal(err)
	}
	pixelSeg(m).Graphs = swapped
	rs := testInstance(t, m, 64, openOpts...)
	bad, err := testEncodePicture(rs, img)
	rs.Close()
	pixelSeg(m).Graphs = tg
	if err != nil {
		t.Fatal(err)
	}
	nb, _ := nmseOf(bad, clean)
	if !(nb > 100*math.Max(nmse, 1e-12)) {
		t.Fatalf("VIOLATION: the rotary's axes swapped read NMSE %.3e against a clean %.3e", nb, nmse)
	}
	t.Logf("violation (axes swapped): NMSE %.3e", nb)
}
