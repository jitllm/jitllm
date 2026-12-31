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

// TestASafetensorsVisionModelEncodesAPicture runs a picture through a picture input
// converted from SAFETENSORS ALONE -- no GGUF anywhere in the path -- and
// holds that what comes out depends on the picture.
//
// Every other vision gate converts a GGUF pair, because that is how the
// fixtures were built; what the converter reads from a publisher's own
// checkpoint is a different path through convert/ (the class statement's
// pictures block, its tensors read out of the safetensors file, the
// processor's steps from the published config) and no gate ran a model
// through it.
func TestASafetensorsVisionModelEncodesAPicture(t *testing.T) {
	dir := testmodels.Path("synth-hf-qwen35")
	if _, err := os.Stat(dir); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
	}
	m, err := model.Open(jlmOfPair(t, dir, ""))
	if err != nil {
		t.Fatalf("opening the container converted from safetensors: %v", err)
	}
	defer m.Close()
	if statedOf(m, jlm.FrontInputPixels) == nil {
		t.Fatal("VIOLATION: the input reading pixels states nothing, so this gate proved nothing")
	}
	s := testInstance(t, m, 512)
	defer s.Close()

	seen, err := testEncodePicture(s, quadrants())
	if err != nil {
		t.Fatalf("encoding a picture: %v", err)
	}
	blank, err := testEncodePicture(s, flatGrey())
	if err != nil {
		t.Fatalf("encoding a blank picture: %v", err)
	}
	if len(seen) == 0 {
		t.Fatal("VIOLATION: the picture encoded to no rows at all")
	}
	if len(seen) != len(blank) {
		t.Fatalf("VIOLATION: a picture encodes to %d floats and a blank one to %d", len(seen), len(blank))
	}
	var moved, scale float64
	for i := range seen {
		if math.IsNaN(float64(seen[i])) || math.IsInf(float64(seen[i]), 0) {
			t.Fatalf("VIOLATION: row float %d is %v, so the blocks ran over something that is not a number", i, seen[i])
		}
		d := float64(seen[i]) - float64(blank[i])
		moved += d * d
		scale += float64(seen[i]) * float64(seen[i])
	}
	if scale == 0 {
		t.Fatal("VIOLATION: every row the picture encoded to is zero")
	}
	if rel := math.Sqrt(moved / scale); rel < 0.01 {
		t.Fatalf("VIOLATION: a coloured picture and a flat grey one encode to the same rows "+
			"(they differ by %.2e of their size): the picture does not reach the blocks, "+
			"or the blocks do not move it", rel)
	}
	t.Logf("%d rows from a picture input converted from safetensors alone", len(seen))
}

// TestASafetensorsVisionModelMatchesTransformers holds a picture input read from
// SAFETENSORS ALONE to the checkpoint's own transformers class: the picture
// the processor prepares, sample by sample, and the picture input's merged rows at
// the engine's arithmetic (scripts/hfvisiongold.py).
//
// This is the gate behind "a vision model converts from a publisher's
// checkpoint". The gate above it holds only that the picture reaches the
// blocks and the blocks move it, which a picture input reading its grid at the wrong
// side, merging the wrong span or gathering its patches in raster order all
// pass. The grid here is 3 by 5 merged, so none of those is the identity.
func TestASafetensorsVisionModelMatchesTransformers(t *testing.T) {
	const name = "synth-hf-qwen35"
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "golden", "hfvision", name+".json"))
	if err != nil {
		t.Fatalf("GOLDEN MISSING: %v -- run scripts/hfvisiongold.py", err)
	}
	var g struct {
		Class string `json:"class"`
		Image struct {
			H, W   int
			RGB    []byte    `json:"rgb"`
			Grid   [2]int    `json:"grid"`
			PX     []float32 `json:"px"`
			Embd   []float32 `json:"embd"`
			EmbdA8 []float32 `json:"embd_a8"`
		} `json:"image"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	dir := testmodels.Path(name)
	if _, err := os.Stat(dir); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (scripts/hfgold.py %s makes it) -- this gate proved nothing", err, name)
	}
	m, err := model.Open(jlmOfPair(t, dir, ""))
	if err != nil {
		t.Fatalf("opening the container converted from safetensors: %v", err)
	}
	defer m.Close()
	v, gsOf := statedOf(m, jlm.FrontInputPixels), tableOf(m, jlm.FrontInputPixels)
	D := int(outOf(m, jlm.FrontInputPixels))
	if v == nil {
		t.Fatal("VIOLATION: the input reading pixels states nothing, so this gate proved nothing")
	}
	tg := pixelGraphs(m)
	img := rgbPicture(g.Image.RGB, g.Image.W, g.Image.H)
	s := testInstance(t, m, 64, WithKVF16(false))
	defer s.Close()

	px, sq := inputPixels(t, s, img)
	if [2]int{sq.Gh, sq.Gw} != g.Image.Grid {
		t.Fatalf("a %dx%d picture became %dx%d patches, the processor's %v",
			g.Image.W, g.Image.H, sq.Gh, sq.Gw, g.Image.Grid)
	}
	if len(px) != len(g.Image.PX) {
		t.Fatalf("%d samples, the processor's %d", len(px), len(g.Image.PX))
	}
	pn, pw := nmseOf(px, g.Image.PX)
	t.Logf("%dx%d -> %v patches: NMSE %.3e, max|d| %.2e against the processor", g.Image.W, g.Image.H,
		g.Image.Grid, pn, pw)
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
	f32, _ := nmseOf(rows, g.Image.Embd)
	t.Logf("the picture input's %d rows: NMSE %.3e, max|d| %.4f at the engine's arithmetic (%.3e against the f32 picture input)",
		len(rows)/D, clean, worst, f32)
	if math.IsNaN(clean) || clean > 2e-3 {
		t.Fatalf("the rows are NMSE %.3e from transformers' (bound 2e-3)", clean)
	}

	// The violation: the patches gathered in raster order rather than in the
	// merge's. It goes into the entry THE ENGINE RUNS -- the stored graph,
	// where the merge is the patchify op's own attribute -- because the
	// program beside it states nothing the run reads.
	stored := gsOf.Entry()
	if stored == "" {
		t.Fatal("the container carries its entry as a program: this gate holds the stored graph")
	}
	eg, err := graph.DecodeUnverified([]byte(stored), -1)
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for i := range eg.Ops {
		if o := &eg.Ops[i]; o.Kind == graph.OpPatchify && o.Attr.Width > 1 {
			o.Attr.Width, n = 1, n+1
		}
	}
	if n != 1 {
		t.Fatalf("VIOLATION: the stored entry patches %d grids that merge, wants the one it states", n)
	}
	enc, err := graph.Encode(eg)
	if err != nil {
		t.Fatal(err)
	}
	gsOf.SetEntry(string(enc))
	raster, err := m.BuildInput(jlm.FrontInputPixels)
	gsOf.SetEntry(stored)
	if err != nil {
		t.Fatal(err)
	}
	// The rebuilt entry must actually carry the change, or what follows
	// measures nothing: a perturbation of a stored graph that never reaches
	// the run reads the clean figure, which looks exactly like a violation
	// the gate cannot see. It is read off the OP, not off the graph's text,
	// which does not print a patchify's merge.
	now := raster.Classes[0].Entry[graph.PixRGBA8]
	if now == nil {
		t.Fatal("the picture input states no entry for 8-bit pixels, so this gate proved nothing")
	}
	merged := 0
	for i := range now.Ops {
		if o := &now.Ops[i]; o.Kind == graph.OpPatchify {
			merged = o.Attr.Width
		}
	}
	if merged != 1 {
		t.Fatalf("VIOLATION: the rebuilt entry patches a grid merging by %d, so the stored graph "+
			"is not what the engine runs", merged)
	}
	pixelSeg(m).Graphs = raster
	rs := testInstance(t, m, 64, WithKVF16(false))
	bad, err := testEncodePicture(rs, img)
	rs.Close()
	pixelSeg(m).Graphs = tg
	if err != nil {
		t.Fatal(err)
	}
	nb, _ := nmseOf(bad, g.Image.EmbdA8)
	t.Logf("violation (the patches in raster order): NMSE %.3e", nb)
	if !(nb > 100*math.Max(clean, 1e-12)) {
		t.Fatalf("VIOLATION: the patches in raster order read NMSE %.3e against a clean %.3e", nb, clean)
	}
}
