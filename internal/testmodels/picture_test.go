package testmodels

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"image"
	"image/draw"
	"image/png"
	"os"
	"path/filepath"
	"testing"
)

// quadAndDiscSum is the sha256 of the RGBA pixels of
// engine/testdata/quad-and-disc.png, decoded: 384x384, five colours.
const quadAndDiscSum = "eaf2533ca671377265abc77aaa28f0f588bfb234167c17843b5feee6e0a99897"

func pixelSum(img *image.RGBA) string {
	s := sha256.Sum256(img.Pix)
	return hex.EncodeToString(s[:])
}

// TestQuadAndDiscIsThePicture holds the drawing, and the PNG it encodes to, to
// the pixels the references were taken on. A disc of another radius is the
// violation.
func TestQuadAndDiscIsThePicture(t *testing.T) {
	if got := pixelSum(QuadAndDisc()); got != quadAndDiscSum {
		t.Fatalf("the drawing's pixels hash %s, the picture's %s", got, quadAndDiscSum)
	}
	if pixelSum(quadAndDisc(11556)) == quadAndDiscSum {
		t.Fatal("a disc of squared radius 11556 hashes as the picture: the gate cannot see the radius")
	}
	img, err := png.Decode(bytes.NewReader(QuadAndDiscPNG(t)))
	if err != nil {
		t.Fatal(err)
	}
	rgba, ok := img.(*image.RGBA)
	if !ok || pixelSum(rgba) != quadAndDiscSum {
		t.Fatalf("the PNG decodes to a %T that is not the picture", img)
	}
}

// TestQuadAndDiscIsTheFile holds the file the reference scripts read to the
// same pixels, where the tree is there to read it.
func TestQuadAndDiscIsTheFile(t *testing.T) {
	SourceTree(t)
	f, err := os.Open(filepath.Join(root(), "engine", "testdata", "quad-and-disc.png"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	rgba := image.NewRGBA(img.Bounds())
	draw.Draw(rgba, rgba.Bounds(), img, img.Bounds().Min, draw.Src)
	if got := pixelSum(rgba); got != quadAndDiscSum {
		t.Fatalf("the file's pixels hash %s, the drawing's %s", got, quadAndDiscSum)
	}
}
