package engine

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestMoondream2PreparesItsProcessorsPicture holds moondream2's prepared
// picture, converted beside its publisher's config.json, to its own
// processor's global crop (scripts/moondream2gold.py): image_crops.py
// resizes the whole picture to 378x378, its aspect not kept. The reference
// resizes with libvips and the engine with Pillow's LANCZOS, so the picture
// is held to Pillow's resize of it to within a level of 255, and Pillow's
// distance from libvips' is the divergence .notes/divergences.md records
// ("moondream2's global view"): on this picture's hard edges a mean of 4.2
// and a worst sample of 135 levels. The violation is the mmproj converted
// alone: the mlp statement's shorter-side resize and centre crop, which
// keeps the aspect and cuts the sides off.
func TestMoondream2PreparesItsProcessorsPicture(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "golden", "moondream2", "global.json"))
	if err != nil {
		t.Fatalf("GOLDEN MISSING: %v -- run scripts/moondream2gold.py", err)
	}
	var g struct {
		W, H, Side int
		RGB        []byte `json:"rgb"`
		Global     []byte `json:"global"`
		PIL        []byte `json:"pil"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	if len(g.RGB) != 3*g.W*g.H || len(g.Global) != 3*g.Side*g.Side || len(g.PIL) != len(g.Global) {
		t.Fatalf("the golden holds %d and %d bytes for a %dx%d picture and a %d square", len(g.RGB), len(g.Global), g.W, g.H, g.Side)
	}
	text := testmodels.Path("moondream2/moondream2-text-model-f16_ct-vicuna.gguf")
	mm := testmodels.Path("moondream2/moondream2-mmproj-f16-20250414.gguf")
	if !sourcePresent(text, mm) {
		testmodels.Missing(t, "MODEL MISSING: %s and %s (see docs/testing.md) -- this gate proved nothing", text, mm)
	}
	img := rgbPicture(g.RGB, g.W, g.H)
	// The samples' distance from Pillow's and from the reference's, in
	// levels of 255.
	type dist struct{ mean, worst float64 }
	levels := func(path string) (pil, ref dist) {
		t.Helper()
		m, err := model.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		s := testInstance(t, m, 64, WithKVF16(false))
		defer s.Close()
		px, sq := towerPixels(t, s, img)
		if sq.Pw != g.Side || sq.Ph != g.Side || len(px) != len(g.Global) {
			t.Fatalf("a %dx%d square of %d samples, the processor's %d square of %d", sq.Pw, sq.Ph, len(px), g.Side, len(g.Global))
		}
		for i, v := range px {
			l := (float64(v)*0.5 + 0.5) * 255
			if math.IsNaN(l) {
				t.Fatalf("sample %d is %v", i, v)
			}
			dp, dr := math.Abs(l-float64(g.PIL[i])), math.Abs(l-float64(g.Global[i]))
			pil.mean, pil.worst = pil.mean+dp, max(pil.worst, dp)
			ref.mean, ref.worst = ref.mean+dr, max(ref.worst, dr)
		}
		pil.mean /= float64(len(px))
		ref.mean /= float64(len(px))
		return pil, ref
	}
	pil, ref := levels(jlmWithConfig(t, text, mm, filepath.Join("testdata", "configs", "moondream2")))
	t.Logf("a %dx%d picture: %.3f levels of 255 from Pillow's resize on average, %.2f at worst; from image_crops.py's (libvips) %.3f and %.2f",
		g.W, g.H, pil.mean, pil.worst, ref.mean, ref.worst)
	if pil.mean > 0.05 || pil.worst > 1 {
		t.Fatalf("the prepared picture is %.3f levels from Pillow's resize on average and %.2f at worst (bounds 0.05 and 1)", pil.mean, pil.worst)
	}
	if ref.mean > 4.5 || ref.worst > 140 {
		t.Fatalf("the prepared picture is %.3f levels from the processor's on average and %.2f at worst, past the divergence recorded (4.5 and 140)", ref.mean, ref.worst)
	}
	alone := filepath.Join(t.TempDir(), "moondream2-alone"+jlm.Ext)
	if _, err := convert.FromGGUFs(text, mm, alone, jlm.Fingerprint{Host: "test", Writer: BuildIDForTest()}); err != nil {
		t.Fatal(err)
	}
	bad, badRef := levels(alone)
	t.Logf("violation (the mmproj alone, the mlp statement's crop): %.3f levels from Pillow's, %.3f from the processor's", bad.mean, badRef.mean)
	if !(bad.mean > 1 && badRef.mean > 2*4.5) {
		t.Fatalf("VIOLATION: the mlp statement's crop reads %.3f and %.3f levels: the gate cannot see the processor", bad.mean, badRef.mean)
	}
}
