package testmodels

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"
)

// QuadAndDisc is the synthetic picture the picture gates read: four flat
// quadrants of a 384-pixel square and a disc over their meeting point, every
// pixel one of five colours. It is drawn, not read, so a test binary needs no
// file for it: the drawing is engine/testdata/quad-and-disc.png, the picture
// the references were taken on, pixel for pixel (TestQuadAndDiscIsThePicture).
func QuadAndDisc() *image.RGBA { return quadAndDisc(11560) }

// quadAndDisc draws the picture with a disc of squared radius r2.
func quadAndDisc(r2 int) *image.RGBA {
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

// QuadAndDiscPNG is QuadAndDisc encoded as a PNG.
func QuadAndDiscPNG(t testing.TB) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := png.Encode(&b, QuadAndDisc()); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

// QuadAndDiscFile writes QuadAndDiscPNG in the test's own directory, for a
// reader that takes a path.
func QuadAndDiscFile(t testing.TB) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "quad-and-disc.png")
	if err := os.WriteFile(p, QuadAndDiscPNG(t), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}
