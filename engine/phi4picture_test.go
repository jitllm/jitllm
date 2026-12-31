package engine

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestPhi4PictureInputMatchesTransformers holds synth-phi4v's picture input to its
// own processor and Siglip2VisionModel at hidden_states[-2] with the
// mlp2x_gelu projector (scripts/phi4visiongold.py): the picture resized up
// to the least patch count by Pillow's BILINEAR filter, to every sample and
// its grid; and the rows, the position table resized to the grid by
// torch's antialiased bilinear, at the engine's arithmetic (embd_a8) within
// the picture input bound. Each part has its violation: Pillow's BICUBIC filter,
// and the table's first rows read as a fixed grid's, not resized.
func TestPhi4PictureInputMatchesTransformers(t *testing.T) {
	const name = "synth-phi4v"
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "golden", "phi4v", name+".json"))
	if err != nil {
		t.Fatalf("GOLDEN MISSING: %v -- run scripts/phi4visiongold.py", err)
	}
	var g struct {
		Image struct {
			H, W   int
			RGB    []byte    `json:"rgb"`
			Grid   [2]int    `json:"grid"`
			PX     []float32 `json:"px"`
			EmbdA8 []float32 `json:"embd_a8"`
		} `json:"image"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	text, proj := testmodels.Path(name+".gguf"), testmodels.Path("mmproj-"+name+".gguf")
	if !sourcePresent(text, proj) {
		testmodels.Missing(t, "MODEL MISSING: %s and its mmproj (set JITLLM_MODELS) -- run scripts/phi4visiongold.py (RULE 11)", text)
	}
	m, err := model.Open(jlmOfPair(t, text, proj))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	tg := pixelGraphs(m)
	img := rgbPicture(g.Image.RGB, g.Image.W, g.Image.H)
	s := testInstance(t, m, 64, WithKVF16(false))
	defer s.Close()
	px, sq := inputPixels(t, s, img)
	if [2]int{sq.Gh, sq.Gw} != g.Image.Grid {
		t.Fatalf("a %dx%d picture became %dx%d patches, the processor's %v", g.Image.W, g.Image.H, sq.Gh, sq.Gw, g.Image.Grid)
	}
	if len(px) != len(g.Image.PX) {
		t.Fatalf("%d samples, the processor's %d", len(px), len(g.Image.PX))
	}
	pn, pw := nmseOf(px, g.Image.PX)
	t.Logf("%dx%d -> %v patches: NMSE %.3e, max|d| %.2e against the processor", g.Image.W, g.Image.H, g.Image.Grid, pn, pw)
	if math.IsNaN(pn) || pn > 1e-10 || pw > 1e-5 {
		t.Fatalf("the picture is not the processor's: NMSE %.3e, max|d| %.2e", pn, pw)
	}
	rows, err := testEncodePicture(s, img)
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != len(g.Image.EmbdA8) {
		t.Fatalf("%d values, the reference's %d", len(rows), len(g.Image.EmbdA8))
	}
	clean, worst := nmseOf(rows, g.Image.EmbdA8)
	t.Logf("the picture input's %d rows: NMSE %.3e, max|d| %.4f at the engine's arithmetic", sq.Gh*sq.Gw, clean, worst)
	if math.IsNaN(clean) || clean > 2e-3 {
		t.Fatalf("the rows are NMSE %.3e from transformers' (bound 2e-3)", clean)
	}

	gsOf := tableOf(m, jlm.FrontInputPixels)
	rebuilt := func(edit func()) *Instance {
		t.Helper()
		edit()
		bad, err := m.BuildInput(jlm.FrontInputPixels)
		edit()
		if err != nil {
			t.Fatal(err)
		}
		setPixelGraphs(m, bad)
		return testInstance(t, m, 64, WithKVF16(false))
	}
	// The violations: BICUBIC in place of BILINEAR, and the table not
	// resized. The filter is a step the entry's input op states.
	entry := gsOf.Entry()
	eg, err := graph.DecodeUnverified([]byte(entry), -1)
	if err != nil {
		t.Fatal(err)
	}
	var filter *int32
	if in := eg.InputOp(); in != nil {
		for i := 0; i < len(in.Attr.In().Steps) && filter == nil; i++ {
			switch st := &in.Attr.In().Steps[i]; st.Kind {
			case jlm.PreResize:
				filter = &st.Ints[2]
			case jlm.PreResizeLive:
				filter = &st.Ints[0]
			}
		}
	}
	if filter == nil {
		t.Fatal("the picture input resizes in no step: the filter violation has nothing to change")
	}
	*filter = int32(jlm.FilterPILBicubic)
	bicubic := mustEncode(eg)
	bs := rebuilt(func() {
		if gsOf.Entry() == entry {
			gsOf.SetEntry(bicubic)
		} else {
			gsOf.SetEntry(entry)
		}
	})
	bad, _ := inputPixels(t, bs, img)
	bs.Close()
	setPixelGraphs(m, tg)
	nb, _ := nmseOf(bad, g.Image.PX)
	t.Logf("violation (BICUBIC): NMSE %.3e", nb)
	if !(nb > 1e-6) {
		t.Fatalf("VIOLATION: BICUBIC reads NMSE %.3e: the gate cannot see the filter", nb)
	}
	// The table violation goes into the ENTRY THE ENGINE RUNS. That is the
	// stored graph where the container carries one, and perturbing the
	// program beside it would change nothing: a violation applied to an
	// artefact nobody reads is not a violation.
	undo := storedEdit(t, gsOf.Entry, gsOf.SetEntry, func(g *graph.Graph) int {
		n := 0
		for i := range g.Ops {
			if o := &g.Ops[i]; o.Kind == graph.OpPosResample {
				o.Kind, o.Attr = graph.OpEmbed, graph.Attrs{Positional: true, Offset: o.Attr.Offset}
				n++
			}
		}
		return n
	})
	flat, err := m.BuildInput(jlm.FrontInputPixels)
	undo()
	if err != nil {
		t.Fatal(err)
	}
	setPixelGraphs(m, flat)
	ts := testInstance(t, m, 64, WithKVF16(false))
	brows, err := testEncodePicture(ts, img)
	if err != nil {
		t.Fatal(err)
	}
	nt, _ := nmseOf(brows, g.Image.EmbdA8)
	ts.Close()
	setPixelGraphs(m, tg)
	t.Logf("violation (the table not resized): NMSE %.3e", nt)
	if !(nt > 10*clean && nt > 2e-3) {
		t.Fatalf("VIOLATION: the table not resized reads NMSE %.3e against a clean %.3e", nt, clean)
	}
}

// TestPhi4PictureRunsOnTheCard places synth-phi4v's picture input on each device,
// every block and then half of them, and holds the picture's rows to the
// CPU device's.
func TestPhi4PictureRunsOnTheCard(t *testing.T) {
	const name = "synth-phi4v"
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "golden", "phi4v", name+".json"))
	if err != nil {
		t.Fatalf("GOLDEN MISSING: %v -- run scripts/phi4visiongold.py", err)
	}
	var g struct {
		Image struct {
			H, W int
			RGB  []byte `json:"rgb"`
		} `json:"image"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	text, proj := testmodels.Path(name+".gguf"), testmodels.Path("mmproj-"+name+".gguf")
	if !sourcePresent(text, proj) {
		testmodels.Missing(t, "MODEL MISSING: %s and its mmproj (set JITLLM_MODELS) -- run scripts/phi4visiongold.py (RULE 11)", text)
	}
	m, err := model.Open(jlmOfPair(t, text, proj))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	pictureInputRunsOnTheCard(t, m, rgbPicture(g.Image.RGB, g.Image.W, g.Image.H), nil, 0, WithKVF16(false))
}
