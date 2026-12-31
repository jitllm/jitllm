package engine

import (
	"image/png"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestPaddleOCRVLRealMatchesThePublisher holds the real PaddleOCR-VL-1.8 --
// the publisher's own GGUF pair (PaddleOCR-VL-1.8-GGUF, BF16), here as
// PaddleOCR-VL-1.8-bf16.gguf and its mmproj -- to the publisher's
// modeling_paddleocr_vl.py in float32 on testdata/ocr-invoice.png and the
// "OCR:" task (scripts/paddleocrvlreal.py):
//
//   - the picture op on three pieces of the picture, under bounds that take
//     each branch of the publisher's smart_resize (down past the ceiling, up
//     past the floor, rounded half to even inside both), to every sample;
//     the violation the first resized without its area bound;
//   - the picture input's rows for the whole picture against the publisher's, the
//     violation the rotary's row and column swapped;
//   - the text model teacher-forced on the publisher's rows, within 1e-3 and
//     no argmax flip, the violation the rows at sequential positions, as an
//     engine without M-RoPE lays them;
//   - the whole model from the picture, its logits within 2e-2 and one flip,
//     and its own greedy answer the publisher's, token for token;
//   - the picture input on each card, every block and half of them, against the
//     publisher's rows.
func TestPaddleOCRVLRealMatchesThePublisher(t *testing.T) {
	const name = "PaddleOCR-VL-1.8-bf16"
	g := qvlGoldenOf(t, "real-PaddleOCR-VL-1.8")
	text, proj := testmodels.Path(name+".gguf"), testmodels.Path("mmproj-"+name+".gguf")
	if !sourcePresent(text, proj) {
		testmodels.Missing(t, "MODEL MISSING: %s and %s -- PaddlePaddle/PaddleOCR-VL-1.8-GGUF's pair under these names (RULE 11)", text, proj)
	}
	m, err := model.Open(jlmOfPair(t, text, proj))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	opts := []Option{WithKVF16(false)}
	tg := pixelGraphs(m)

	if len(g.Preps) != 3 {
		t.Fatalf("the golden carries %d pieces, want 3", len(g.Preps))
	}
	pre := testInstance(t, m, 64, opts...)
	for i, p := range g.Preps {
		restateStep(t, m, name, "smart_resize", func(s *jlm.PreStep) { s.Ints[1], s.Ints[2] = int32(p.Min), int32(p.Max) })
		piece := rgbPicture(p.RGB, p.W, p.H)
		px, sq := inputPixels(t, pre, piece)
		if sq.Gw*tg.Patch != p.OutW || sq.Gh*tg.Patch != p.OutH {
			t.Fatalf("piece %d: %dx%d resized to %dx%d, the publisher's %dx%d", i, p.W, p.H,
				sq.Gw*tg.Patch, sq.Gh*tg.Patch, p.OutW, p.OutH)
		}
		samePixels(t, px, p.PX)
		t.Logf("piece %d: %dx%d within [%d, %d] pixels resized to %dx%d, every one of %d samples the publisher's",
			i, p.W, p.H, p.Min, p.Max, p.OutW, p.OutH, len(px))
	}
	p := g.Preps[0]
	restateStep(t, m, name, "smart_resize", func(s *jlm.PreStep) { s.Ints[1], s.Ints[2] = int32(p.Min), 1<<30 })
	if _, bad := inputPixels(t, pre, rgbPicture(p.RGB, p.W, p.H)); bad.Pw == p.OutW && bad.Ph == p.OutH {
		t.Fatal("VIOLATION: a resize with no bound on the area reaches the publisher's size")
	}
	pre.Close()
	restateStep(t, m, name, "smart_resize", func(*jlm.PreStep) {})

	f, err := os.Open(filepath.Join("testdata", "ocr-invoice.png"))
	if err != nil {
		t.Fatal(err)
	}
	img, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	encode := func() []float32 {
		t.Helper()
		s := testInstance(t, m, 64, opts...)
		defer s.Close()
		rows, err := testEncodePicture(s, img)
		if err != nil {
			t.Fatal(err)
		}
		return slices.Clone(rows)
	}
	rows := encode()
	if len(rows) != len(g.Image.Embd) {
		t.Fatalf("%d values, the publisher's picture input %d", len(rows), len(g.Image.Embd))
	}
	picIn, worst := nmseOf(rows, g.Image.Embd)
	t.Logf("the picture input's %d rows: NMSE %.3e, max|d| %.3g against the publisher's float32", len(rows)/int(m.Cfg.NEmbd), picIn, worst)
	if math.IsNaN(picIn) || picIn > 1e-2 {
		t.Fatalf("the real picture input reads %.3e against the publisher's (bound 1e-2)", picIn)
	}
	rec := inputRecOf(m, jlm.FrontInputPixels)
	runs := slices.Clone(rec.Rope.Runs)
	for i := range rec.Rope.Runs {
		rec.Rope.Runs[i].Axis = 1 - rec.Rope.Runs[i].Axis
	}
	swapped, err := m.BuildInput(jlm.FrontInputPixels)
	copy(rec.Rope.Runs, runs)
	if err != nil {
		t.Fatal(err)
	}
	pixelRec(m).Graphs = swapped
	bad := encode()
	pixelRec(m).Graphs = tg
	if nb, _ := nmseOf(bad, g.Image.Embd); !(nb > 10*picIn) {
		t.Fatalf("VIOLATION: the rotary's axes swapped read NMSE %.3e against a clean %.3e", nb, picIn)
	} else {
		t.Logf("violation (axes swapped): NMSE %.3e", nb)
	}

	run := func(sp model.Span, free bool) ([][]float32, []int32) {
		t.Helper()
		s := testInstance(t, m, len(g.Pre)+sp.N(m.Cfg.NEmbd)+len(g.Post)+len(g.Cont)+1, opts...)
		defer s.Close()
		lg, err := s.PrefillMixed(model.Span{Tokens: g.Pre}, sp, model.Span{Tokens: g.Post})
		if err != nil {
			t.Fatal(err)
		}
		out, ids := [][]float32{slices.Clone(lg)}, []int32{Greedy(lg)}
		for i := range len(g.Cont) - 1 {
			id := g.Cont[i]
			if free {
				id = ids[i]
			}
			if lg, err = s.Forward(id); err != nil {
				t.Fatal(err)
			}
			out = append(out, slices.Clone(lg))
			ids = append(ids, Greedy(lg))
		}
		return out, ids
	}
	forced, _ := run(model.Span{Embd: g.Image.Embd, Grid: g.grid()}, false)
	after, flips := qvlWorst(g, forced)
	seq, _ := run(model.Span{Embd: g.Image.Embd}, false)
	before, bflips := qvlWorst(g, seq)
	t.Logf("the publisher's picture input rows, grid %v, %d rows teacher-forced: worst logit NMSE %.3e, %d argmax flips; "+
		"at sequential positions %.3e, %d flips", g.Image.Grid, len(g.Logits), after, flips, before, bflips)
	if math.IsNaN(after) || after > 1e-3 || flips > 0 {
		t.Errorf("the text model on the publisher's picture input rows: worst NMSE %.3e, %d flips (bound 1e-3, 0)", after, flips)
	}
	if !(before > 10*after) {
		t.Errorf("VIOLATION: sequential positions read %.3e against %.3e: the gate cannot see M-RoPE", before, after)
	}

	picture, err := m.PictureSpan(img)
	if err != nil {
		t.Fatal(err)
	}
	if picture.Grid != g.grid() {
		t.Fatalf("the picture's grid is %+v, the publisher's %+v", picture.Grid, g.grid())
	}
	whole, _ := run(picture, false)
	wworst, wflips := qvlWorst(g, whole)
	_, answer := run(picture, true)
	same := 0
	for same < len(answer) && answer[same] == g.Cont[same] {
		same++
	}
	t.Logf("the whole model from the picture: worst logit NMSE %.3e, %d argmax flips; its own answer %q, %d of %d tokens the publisher's",
		wworst, wflips, m.Vocab.Decode(answer), same, len(g.Cont))
	if math.IsNaN(wworst) || wworst > 2e-2 || wflips > 1 {
		t.Errorf("the whole model from the picture: worst NMSE %.3e, %d flips (bound 2e-2, 1)", wworst, wflips)
	}
	if same != len(g.Cont) {
		t.Errorf("the engine's answer leaves the publisher's at token %d: %q against %q", same,
			m.Vocab.Decode(answer), m.Vocab.Decode(g.Cont))
	}
	pictureInputRunsOnTheCard(t, m, img, g.Image.Embd, 0, opts...)
}
