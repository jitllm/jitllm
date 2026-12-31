package engine

import (
	"image"
	"image/color"
	"math"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestARowsProgramStatingAGridIsBoundPerClass holds the rows program of a
// picture input that states a grid of its own (HunyuanVL's) to one form per
// class, each at that class's rows: one form at the largest class sized
// every call's buffers at it, which on a card was 646 MB at HunyuanOCR's
// 8194 rows. A picture of the smallest class then encodes through its own
// class's form. The real checkpoint, because the synthetic fixture bounds
// every class at the same 256 patches, where one form is every form.
func TestARowsProgramStatingAGridIsBoundPerClass(t *testing.T) {
	text, proj := testmodels.Path("hunyuanvl/HunyuanOCR-Q8_0.gguf"), testmodels.Path("hunyuanvl/mmproj-HunyuanOCR-Q8_0.gguf")
	if !sourcePresent(text, proj) {
		testmodels.Missing(t, "MODEL MISSING: %s and %s (see docs/testing.md) -- this gate proved nothing", text, proj)
	}
	m, err := model.Open(jlmOfPair(t, text, proj))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	tg := pixelGraphs(m)
	grid := func(g *graph.Graph) bool {
		return slices.ContainsFunc(g.Values, func(v graph.Value) bool { return v.Rows > 0 })
	}
	if tg == nil || !grid(tg.Head) {
		t.Fatal("VIOLATION: the fixture's rows program states no grid of its own, so this gate proves nothing")
	}
	classes := append(tg.Classes[:len(tg.Classes):len(tg.Classes)], tg.Videos...)
	if len(classes) < 2 {
		t.Fatalf("VIOLATION: the fixture's picture has %d class(es): one form at the largest is every form", len(classes))
	}
	if len(tg.ClassHeads) != len(classes) {
		t.Fatalf("%d rows programs bound for %d classes", len(tg.ClassHeads), len(classes))
	}
	s := testInstance(t, m, 64)
	defer s.Close()
	i := m.InputOf(jlm.FrontInputPixels)
	var rows []int
	for k := range s.rowParts {
		if c := &s.rowParts[k]; c.input == i && c.head {
			if c.class < 0 || c.class >= len(classes) || c.rows != classes[c.class].Rows {
				t.Errorf("a rows program formed at %d rows for class %d", c.rows, c.class)
			}
			rows = append(rows, c.rows)
		}
	}
	if len(rows) != len(classes) {
		t.Fatalf("%d rows programs formed for %d classes", len(rows), len(classes))
	}
	if slices.Min(rows) >= tg.Rows {
		t.Fatalf("VIOLATION: every class's rows program is formed at the largest's %d rows (%v)", tg.Rows, rows)
	}
	small := image.NewNRGBA(image.Rect(0, 0, 32, 32))
	for y := range 32 {
		for x := range 32 {
			small.Set(x, y, color.NRGBA{R: uint8(8 * x), G: uint8(8 * y), B: uint8(x ^ y), A: 255})
		}
	}
	out, err := testEncodePicture(s, small)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range out {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatal("the smallest class's picture encodes to a value that is not finite")
		}
	}
	t.Logf("%d classes, rows programs formed at %v rows, the largest %d", len(classes), rows, tg.Rows)
}
