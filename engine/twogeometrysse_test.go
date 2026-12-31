//go:build amd64 && linux && jitllmtest

package engine

import (
	"image"
	"math"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/model"
)

// TestTwoGeometryForwardRunsSSE encodes a picture through a two-geometry
// forward on the forced SSE tier (cpu:sse) and holds its rows to the AVX2
// tier's in the same process, within the CPU device's band: the pool's
// masked reduction and the spread's search are two transcriptions, not one
// (RULE 11d), and the pool's bound on a four-lane tier is where the op's own
// gates found a dropped tail. A grey picture's rows on the SSE tier, past
// ten times the band, are the violation.
func TestTwoGeometryForwardRunsSSE(t *testing.T) {
	path := twoGeoContainer(t, "twogeo-sse", twoGeoShape{Group: twoGeoGroup, Skip: true})
	ssemTook(t, path)
	encode := func(pic image.Image, opts ...Option) []float32 {
		m, err := model.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		if g := pixelGraphs(m); g == nil || g.Groups == 0 {
			t.Fatal("the restated picture input groups no rows: the arm proved nothing")
		}
		s := testInstance(t, m, 64, opts...)
		defer s.Close()
		rows, err := testEncodePicture(s, pic)
		if err != nil {
			t.Fatal(err)
		}
		return slices.Clone(rows)
	}
	img := twoGeoSSEPicture(t, path)
	grey := image.NewGray(img.Bounds())
	for i := range grey.Pix {
		grey.Pix[i] = 128
	}
	const bound = 1e-3
	want := encode(img)
	e, _ := nmseOf(encode(img, sseDevice()), want)
	if bad, _ := nmseOf(encode(grey, sseDevice()), want); !(bad > 10*bound) {
		t.Fatalf("VIOLATION: a grey picture's rows on the SSE tier sit at NMSE %.3e from the picture's, within ten times the bound %.0e", bad, bound)
	}
	if math.IsNaN(e) || e > bound {
		t.Fatalf("the SSE tier's rows sit at NMSE %.3e from the AVX2 tier's (bound %.0e)", e, bound)
	}
	t.Logf("the SSE tier's rows %.3e from the AVX2 tier's", e)
}

// twoGeoSSEPicture is the gate's picture, of the container's own picture input size.
func twoGeoSSEPicture(t *testing.T, path string) image.Image {
	t.Helper()
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	return twoGeoPicture(m)
}
