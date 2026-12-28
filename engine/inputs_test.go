package engine

import (
	"crypto/sha256"
	"encoding/hex"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// quadAndDisc is the synthetic picture the picture gates read: four flat
// quadrants of a 384-pixel square and a disc over their meeting point, every
// pixel one of five colours. It is drawn, not read, so a test binary carries
// no file for it: the drawing is the picture the references were taken on,
// pixel for pixel (a rewritten radius is TestQuadAndDiscIsThePicture's
// violation).
func quadAndDisc() *image.RGBA { return quadAndDiscR2(11560) }

func quadAndDiscR2(r2 int) *image.RGBA {
	const n, c = 384, 192
	img := image.NewRGBA(image.Rect(0, 0, n, n))
	for y := range n {
		for x := range n {
			var p color.RGBA
			switch {
			case (x-c)*(x-c)+(y-c)*(y-c) <= r2:
				p = color.RGBA{250, 240, 60, 255}
			case y < c && x < c:
				p = color.RGBA{200, 40, 40, 255}
			case y < c:
				p = color.RGBA{40, 160, 60, 255}
			case x < c:
				p = color.RGBA{40, 60, 200, 255}
			default:
				p = color.RGBA{230, 230, 230, 255}
			}
			img.SetRGBA(x, y, p)
		}
	}
	return img
}

// quadAndDiscPNG writes quadAndDisc as a PNG in the test's own directory, for
// a reader that takes a path.
func quadAndDiscPNG(t testing.TB) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "quad-and-disc.png")
	f, err := os.Create(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(f, quadAndDisc()); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return p
}

// longDocument is the long prompt the card and history gates take their
// opening tokens from: 28000 bytes of a public-domain text, fetched and pinned
// (testmodels' artifacts table).
func longDocument(t testing.TB) []byte {
	t.Helper()
	b := testmodels.ReadFetched(t, "text/tinyshakespeare.txt")
	if len(b) < 28000 {
		t.Fatalf("the long document is %d bytes, want 28000", len(b))
	}
	return b[:28000]
}

// TestQuadAndDiscIsThePicture holds the drawing to the sha256 of the picture
// file's RGBA pixels the references were taken on (the file this drawing
// replaced, decoded: 384x384, 5 colours). A disc of another radius is the
// violation.
func TestQuadAndDiscIsThePicture(t *testing.T) {
	const want = "eaf2533ca671377265abc77aaa28f0f588bfb234167c17843b5feee6e0a99897"
	sum := func(img *image.RGBA) string {
		s := sha256.Sum256(img.Pix)
		return hex.EncodeToString(s[:])
	}
	if got := sum(quadAndDisc()); got != want {
		t.Fatalf("the drawing's pixels hash %s, the picture's %s", got, want)
	}
	if sum(quadAndDiscR2(11556)) == want {
		t.Fatal("a disc of radius 107.5 hashes as the picture: the gate cannot see the radius")
	}
	f, err := os.Open(quadAndDiscPNG(t))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	rgba, ok := img.(*image.RGBA)
	if !ok || sum(rgba) != want {
		t.Fatalf("the PNG written decodes to a %T that is not the picture", img)
	}
}
