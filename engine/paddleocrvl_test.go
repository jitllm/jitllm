package engine

import (
	"math"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/model"
)

// TestPaddleOCRVLTowerMatchesThePublisher holds PaddleOCR-VL's stated tower
// to the publisher's own modeling_paddleocr_vl.py on synth-paddleocrvl
// (scripts/paddleocrvlgold.py): the picture op on a strip of
// testdata/ocr-invoice.png twenty rows tall, which the publisher's
// smart_resize carries up to one factor, width with it, before it rounds --
// to every sample; and the tower's rows to the publisher's at the engine's
// arithmetic (embd_a8). Each feature of the statement is load-bearing, and
// each removal fails the gate by a margin: the strip resized without the
// carry; the position table resampled with aligned corners (transformers'
// own port's); the 2x2 merge read as four consecutive raster rows; the
// rotary's row and column halves swapped; and its NEOX halves read as
// adjacent pairs.
func TestPaddleOCRVLTowerMatchesThePublisher(t *testing.T) {
	const name = "synth-paddleocrvl"
	m, g, openOpts := openQVLTower(t, name)
	defer m.Close()
	tg := pixelGraphs(m)
	if tg == nil || tg.GridDiv != 2 || tg.Geometry.Bounds.Unit != int32(2*tg.Patch) {
		t.Fatalf("the tower is %+v: want a grid over 2x2 merges of %d-pixel units", tg, 2*tg.Patch)
	}
	s := testInstance(t, m, 64, openOpts...)
	defer s.Close()

	bounds := func(lo, hi, lift int) func(s *jlm.PreStep) {
		return func(s *jlm.PreStep) { s.Ints[1], s.Ints[2], s.Ints[5] = int32(lo), int32(hi), int32(lift) }
	}
	restateStep(t, m, name, "smart_resize", bounds(g.Prep.Min, g.Prep.Max, 2))
	strip := rgbPicture(g.Prep.RGB, g.Prep.W, g.Prep.H)
	px, sq := towerPixels(t, s, strip)
	if sq.Gw*tg.Patch != g.Prep.OutW || sq.Gh*tg.Patch != g.Prep.OutH {
		t.Fatalf("a %dx%d strip resized to %dx%d, the publisher's %dx%d", g.Prep.W, g.Prep.H,
			sq.Gw*tg.Patch, sq.Gh*tg.Patch, g.Prep.OutW, g.Prep.OutH)
	}
	samePixels(t, px, g.Prep.PX)
	t.Logf("a %dx%d strip resized to %dx%d: every one of %d samples the publisher's", g.Prep.W, g.Prep.H, sq.Pw, sq.Ph, len(px))
	restateStep(t, m, name, "smart_resize", bounds(g.Prep.Min, g.Prep.Max, 0))
	if _, bad := towerPixels(t, s, strip); bad.Pw == g.Prep.OutW && bad.Ph == g.Prep.OutH {
		t.Fatal("VIOLATION: the strip resized without the carry reaches the publisher's size")
	} else {
		t.Logf("violation (no carry): the strip resized to %dx%d", bad.Pw, bad.Ph)
	}
	// The golden encodes its picture at its own size (do_resize=False).
	restateStep(t, m, name, "smart_resize", bounds(g.Image.W*g.Image.H, g.Image.W*g.Image.H, 2))

	want := model.ImageGrid{T: g.Image.Grid[0], H: g.Image.Grid[1], W: g.Image.Grid[2]}
	if gr, err := tg.SpanGrid(g.Image.W, g.Image.H); err != nil || gr != want {
		t.Fatalf("the picture's grid is %+v (%v), the publisher's %+v", gr, err, want)
	}
	img := rgbPicture(g.Image.RGB, g.Image.W, g.Image.H)
	encode := func() []float32 {
		t.Helper()
		e := testInstance(t, m, 64, openOpts...)
		defer e.Close()
		rows, err := testEncodePicture(e, img)
		if err != nil {
			t.Fatal(err)
		}
		return slices.Clone(rows)
	}
	rows := encode()
	if len(rows) != len(g.Image.EmbdA8) || len(rows) != want.Rows()*int(outOf(m, jlm.FrontInputPixels)) {
		t.Fatalf("%d values, the publisher's tower %d (%d rows)", len(rows), len(g.Image.EmbdA8), want.Rows())
	}
	nmse, worst := nmseOf(rows, g.Image.EmbdA8)
	f32, _ := nmseOf(rows, g.Image.Embd)
	t.Logf("the tower's %d rows: NMSE %.3e, max|d| %.3g at the engine's arithmetic (%.3e against the f32 tower)",
		want.Rows(), nmse, worst, f32)
	if !(nmse < 2e-3) {
		t.Fatalf("the tower's rows are NMSE %.3e from the publisher's (bound 2e-3)", nmse)
	}

	rec, gsOf := segOf(m, jlm.FrontInputPixels), tableOf(m, jlm.FrontInputPixels)
	violate := func(what string, edit, undo func()) {
		t.Helper()
		edit()
		bad, err := m.BuildInput(jlm.FrontInputPixels)
		undo()
		if err != nil {
			t.Fatalf("%s: %v", what, err)
		}
		pixelSeg(m).Graphs = bad
		got := encode()
		pixelSeg(m).Graphs = tg
		nb, _ := nmseOf(got, g.Image.EmbdA8)
		if !(nb > 10*2e-3) {
			t.Fatalf("VIOLATION: %s reads NMSE %.3e against a clean %.3e", what, nb, nmse)
		}
		t.Logf("violation (%s): NMSE %.3e", what, nb)
	}
	var undo func()
	violate("the table resampled with aligned corners", func() {
		undo = storedEdit(t, gsOf.Entry, gsOf.SetEntry, func(g *graph.Graph) int {
			n := 0
			for i := range g.Ops {
				if o := &g.Ops[i]; o.Kind == graph.OpPosResample {
					o.Attr.Chain, n = graph.ChainAligned, n+1
				}
			}
			return n
		})
	}, func() { undo() })
	violate("the merge read as four raster rows", func() {
		undo = storedEdit(t, gsOf.Head, gsOf.SetHead, func(g *graph.Graph) int {
			n := 0
			for i := range g.Ops {
				if o := &g.Ops[i]; o.Kind == graph.OpRegroup {
					o.Kind, o.Attr.Span, n = graph.OpFold, o.Attr.Span*o.Attr.Span, n+1
				}
			}
			return n
		})
	}, func() { undo() })
	runs := slices.Clone(rec.Rope.Runs)
	violate("the rotary's row and column swapped", func() {
		for i := range rec.Rope.Runs {
			rec.Rope.Runs[i].Axis = 1 - rec.Rope.Runs[i].Axis
		}
	}, func() { copy(rec.Rope.Runs, runs) })
	// The pairing is each stored block graph's rope layout; the run's record
	// of it feeds only the table's planes.
	gs := tableOf(m, jlm.FrontInputPixels)
	stored := slices.Clone(gs.Graphs)
	violate("the rotary's halves read as adjacent pairs",
		func() { adjacentRope(t, gs) }, func() { copy(gs.Graphs, stored) })
}

// adjacentRope rewrites every rotary op of the run's stored block graphs to
// turn adjacent pairs.
func adjacentRope(t *testing.T, gs *jlm.BlockGraphs) {
	t.Helper()
	done := map[uint16]bool{}
	for _, at := range gs.Of {
		if done[at] {
			continue
		}
		done[at] = true
		g, err := graph.DecodeUnverified([]byte(gs.Graphs[at]), -1)
		if err != nil {
			t.Fatal(err)
		}
		n := 0
		for i := range g.Ops {
			if o := &g.Ops[i]; o.Kind == graph.OpRope && o.Attr.Layout == graph.RopeNeox {
				o.Attr.Layout, n = graph.RopeNorm, n+1
			}
		}
		if n == 0 {
			t.Fatal("VIOLATION: a stored block graph turns no halves, so this violation would land nowhere")
		}
		raw, err := graph.Encode(g)
		if err != nil {
			t.Fatal(err)
		}
		gs.Graphs[at] = string(raw)
	}
	if len(done) == 0 {
		t.Fatal("VIOLATION: the run stores no block graphs")
	}
}

// samePixels fails t unless every sample of got is want's within 2e-4: the
// processor's float32 arithmetic against the picture op's.
func samePixels(t *testing.T, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%d samples, the processor's %d", len(got), len(want))
	}
	differ := 0
	for i, v := range got {
		if !(math.Abs(float64(v-want[i])) < 2e-4) {
			differ++
		}
	}
	if differ > 0 {
		t.Fatalf("%d of %d samples differ from the processor's", differ, len(got))
	}
}

// TestPaddleOCRVLMatchesThePublisher runs synth-paddleocrvl's golden prompt
// with its picture through the stated tower and holds the logits to the
// publisher's, as TestQwen2VLMatchesTransformers does the Qwen family's: the
// rows on the M-RoPE grid of ERNIE 4.5's text model, its sections [4, 6, 6]
// over NEOX halves.
func TestPaddleOCRVLMatchesThePublisher(t *testing.T) {
	qwen2VLMatchesTransformers(t, "synth-paddleocrvl")
}
