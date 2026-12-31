package engine

import (
	"image"
	"image/color"
	"math"
	"os"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// everyPictureFamily is every family whose blocks a picture runs through a fixture pair runs.
// A family added to the library is added here.
//
// gemma3nv is not here: its blocks come from its chain, not from a run of
// blocks of this shape.
func everyPictureFamily() []string {
	return []string{
		"synth-gemma4v", "synth-glm4v", "synth-glm4vmoe",
		"synth-hunyuanvl", "synth-janus", "synth-kimivl", "synth-lfm2vl",
		"synth-llama4v", "synth-minicpmv", "synth-paddleocrvl", "synth-phi4v",
		"synth-pixtral", "synth-qwen25vl", "synth-qwen2vl", "synth-qwen35vl",
		"synth-qwen3vl", "synth-qwen3vlmoe", "synth-smolvlm2",
	}
}

// TestEveryFamilyEncodesAPicture runs a picture through EVERY family's blocks,
// end to end, and holds that what comes out depends on the picture.
//
// A blank picture is the violation: a picture input whose blocks were wired to nothing,
// or whose rows the engine never ran, encodes a coloured picture and a flat
// grey one to the same rows. The rows are finite, they differ from the blank's,
// and the difference is a large fraction of their size -- a picture input that merely
// leaked a little of its input would pass a looser bar.
//
// Five families have a gate that asks a real checkpoint to describe a picture.
// These fixtures hold random weights and can describe nothing, so what is
// checkable here is that the picture reaches the blocks and the blocks move it.
func TestEveryFamilyEncodesAPicture(t *testing.T) {
	ran := 0
	for _, name := range everyPictureFamily() {
		t.Run(name, func(t *testing.T) {
			for _, p := range []string{testmodels.Path(name + ".gguf"), testmodels.Path("mmproj-" + name + ".gguf")} {
				if _, err := os.Stat(p); err != nil {
					testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
				}
			}
			m, err := model.Open(jlmOfPair(t, testmodels.Path(name+".gguf"), testmodels.Path("mmproj-"+name+".gguf")))
			if err != nil {
				t.Fatalf("opening %s: %v", name, err)
			}
			defer m.Close()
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
					t.Fatalf("VIOLATION: row float %d is %v, so the blocks ran over something that is not a number",
						i, seen[i])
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
			ran++
		})
	}
	if ran == 0 {
		testmodels.Missing(t, "no family's fixtures are on this box")
	}
	t.Logf("%d of %d families encoded a picture through their own blocks", ran, len(everyPictureFamily()))
}

// quadrants is a picture of four flat colours, so a picture input that reads any part
// of it reads something different from a flat one.
func quadrants() image.Image {
	const n = 64
	img := image.NewRGBA(image.Rect(0, 0, n, n))
	cols := [4]color.RGBA{{220, 30, 30, 255}, {30, 200, 60, 255}, {40, 60, 230, 255}, {240, 230, 40, 255}}
	for y := range n {
		for x := range n {
			img.SetRGBA(x, y, cols[(y/(n/2))*2+(x/(n/2))])
		}
	}
	return img
}

// flatGrey is the same size in one colour: the violation's picture.
func flatGrey() image.Image {
	const n = 64
	img := image.NewRGBA(image.Rect(0, 0, n, n))
	for y := range n {
		for x := range n {
			img.SetRGBA(x, y, color.RGBA{128, 128, 128, 255})
		}
	}
	return img
}
