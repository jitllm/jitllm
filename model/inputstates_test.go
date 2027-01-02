package model

import (
	"image"
	"testing"
)

// TestInputsAreToldApartByWhatTheyCarry holds the invariant the encode path
// rests on: an input states NOTHING about which program reads it. A picture and a
// pair of frames go to the same program and blocks, and what tells them apart
// there is what each states it carries, so a reader that asks anything else
// sends a picture down the pair's path.
//
// This is the shape of a bug that shipped: a test on the kind an input read
// was true for both, so one arm became unreachable while every gate stayed
// green. The kind is gone -- a source has no Kind, and the run that encodes a
// span is named when the span is built -- so the only thing left to tell two
// inputs of one run apart is what they carry, which is what this reads.
func TestInputsAreToldApartByWhatTheyCarry(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 8, 8))
	// The inputs one program encodes. A clip is not among them: it is
	// handed to its own program by the caller that builds its span, not chosen by
	// reading anything off the source.
	srcs := []struct {
		name string
		src  InputSource
	}{
		{"a picture", &PictureInput{Img: img}},
		{"a pair of frames", &PairInput{First: img, Second: img, W: 8, H: 8}},
	}
	for _, a := range srcs {
		if n := a.src.Shape().Sources; n < 1 {
			t.Errorf("VIOLATION: %s states it carries %d sources: a reader cannot tell what it is", a.name, n)
		}
	}
	for i, a := range srcs {
		for _, b := range srcs[i+1:] {
			if a.src.Shape().Sources == b.src.Shape().Sources {
				t.Errorf("VIOLATION: %s and %s go to one run and both state %d sources: "+
					"nothing tells them apart, so one of the two paths is unreachable",
					a.name, b.name, a.src.Shape().Sources)
			}
		}
	}
	// The gate rests on there being two inputs of one run to tell apart. If
	// that stops being so it proves nothing and must be re-aimed rather than
	// left green.
	if len(srcs) < 2 {
		t.Fatalf("the gate compares %d input(s) of one run: it sees nothing", len(srcs))
	}
	// And on a pair carrying more than a picture, which is the fact the
	// encode path reads.
	if srcs[0].src.Shape().Sources >= srcs[1].src.Shape().Sources {
		t.Fatalf("a picture states %d sources and a pair %d: a pair is not told from a picture by what it carries",
			srcs[0].src.Shape().Sources, srcs[1].src.Shape().Sources)
	}
}
