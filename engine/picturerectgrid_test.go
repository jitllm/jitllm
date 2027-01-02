package engine

import (
	"github.com/jitllm/jitllm/format/jlm"
	"image"
	"image/color"
	"math"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestASquareReservesTheRowsItsHeadWrites encodes a picture of every shape a
// family's geometry admits -- thin each way, rectangular, prime-sided, smaller
// than one square -- and holds that the rows the picture input WRITES are the rows a
// reader RESERVED for it (model.InputGraphs.SquareOut, which the prompt's span and
// every buffer along the way are sized by).
//
// SquareOut scales the head's rows per patch by the square's grid, in integer
// arithmetic over a ratio taken at a SQUARE grid. Where a geometry does not
// force both grid sides to a multiple of the merge, that ratio can part from
// what the head writes: a merge of 2 over a grid 3 patches wide writes two
// merged columns where the ratio reserves one and a half, truncated to one. A
// reader that reserves fewer rows than the picture input writes overruns its span; one
// that reserves more leaves a picture's last rows unwritten.
//
// The sweep is the point: a square picture never shows it, because a square
// grid is the one the ratio was taken at.
func TestASquareReservesTheRowsItsHeadWrites(t *testing.T) {
	shapes := [][2]int{
		{384, 384}, {512, 512},
		{1024, 96}, {96, 1024}, // thin, each way
		{700, 300}, {300, 700}, // rectangular, neither side a multiple of a patch
		{73, 1021}, {1021, 73}, // prime sides
		{17, 17}, {31, 480}, // smaller than one square
	}
	ran := 0
	for _, name := range everyEnginePictureFixture() {
		src, mm := testmodels.Path(name+".gguf"), testmodels.Path("mmproj-"+name+".gguf")
		if !sourcePresent(src, mm) {
			continue
		}
		t.Run(name, func(t *testing.T) {
			ran++
			m, err := model.Open(jlmOfPair(t, src, mm))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			tg := pixelGraphs(m)
			if tg == nil {
				t.Fatal("Open lowered no picture input")
			}
			holdSquareRows(t, m, tg, shapes)
		})
	}
	if ran == 0 {
		testmodels.Missing(t, "MODEL MISSING: no picture input fixture pair is on this box -- this gate proved nothing")
	}
}

// holdSquareRows encodes a picture of each shape and compares the rows the
// picture input wrote with the rows a reader reserved for its squares.
func holdSquareRows(t *testing.T, m *model.Model, tg *model.InputGraphs, shapes [][2]int) {
	t.Helper()
	D := int(outOf(m, jlm.FrontInputPixels))
	if D == 0 {
		D = m.Cfg.NEmbd
	}
	held := 0
	for _, sh := range shapes {
		var ps model.PictureSquares
		n, err := ps.Of(tg, sh[0], sh[1])
		if err != nil {
			// A geometry that refuses a shape refuses it at the front end
			// too; what it admits is what this gate holds.
			t.Logf("%dx%d: %v", sh[0], sh[1], err)
			continue
		}
		want := 0
		for i := range n {
			sq, err := ps.At(i)
			if err != nil {
				t.Fatalf("%dx%d square %d: %v", sh[0], sh[1], i, err)
			}
			want += tg.SquareOut(sq)
		}
		s := testInstance(t, m, 64)
		rows, err := testEncodePicture(s, rectPicture(sh[0], sh[1]))
		s.Close()
		if err != nil {
			t.Errorf("VIOLATION: %dx%d (%d squares, %d rows reserved): %v", sh[0], sh[1], n, want, err)
			continue
		}
		if got := len(rows) / D; got != want {
			t.Errorf("VIOLATION: %dx%d writes %d rows of %d and a reader reserves %d, over %d squares",
				sh[0], sh[1], got, D, want, n)
		}
		if nonFinite(rows) {
			t.Errorf("VIOLATION: %dx%d writes a non-finite row: a reserved row nothing wrote reads as one", sh[0], sh[1])
		}
		held++
	}
	if held == 0 {
		t.Fatal("VIOLATION: this family's geometry admitted none of the shapes: this gate proved nothing")
	}
	t.Logf("%d shapes held", held)
}

// rectPicture is a w x h picture whose every pixel differs from its
// neighbours, so a row left unwritten is not a row that happens to match.
func rectPicture(w, h int) image.Image {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetRGBA(x, y, color.RGBA{R: uint8(x * 7), G: uint8(y * 11), B: uint8(x + y), A: 255})
		}
	}
	return img
}

// nonFinite reports whether any of rows is not a finite number: a buffer the
// picture input left untouched reads as the poison a fresh one carries.
func nonFinite(rows []float32) bool {
	for _, v := range rows {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return true
		}
	}
	return false
}

// everyEnginePictureFixture is every family whose fixture pair this package
// converts. A family added to the library is added here (RULE 11d).
func everyEnginePictureFixture() []string {
	return []string{
		"synth-gemma4v", "synth-glm4v", "synth-glm4vmoe", "synth-hunyuanvl",
		"synth-janus", "synth-kimivl", "synth-lfm2vl", "synth-llama4v",
		"synth-minicpmv", "synth-paddleocrvl", "synth-phi4v", "synth-pixtral",
		"synth-qwen25vl", "synth-qwen2vl", "synth-qwen35vl", "synth-qwen3vl",
		"synth-qwen3vlmoe", "synth-smolvlm2",
	}
}
