package model

import (
	"image"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// TestInputsThatReadAlikeAreToldApartByWhatTheyCarry holds the invariant the
// encode path rests on: two inputs may read the SAME thing -- a picture and a
// pair of frames both read pixels -- so the kind a run reads cannot tell them
// apart, and a reader that asks it sends a picture down the pair's path. What
// tells them apart is what the input itself states it carries.
//
// This is the shape of a bug that shipped: a test on the kind read true for
// both, so one arm became unreachable while every gate stayed green.
func TestInputsThatReadAlikeAreToldApartByWhatTheyCarry(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 8, 8))
	srcs := []struct {
		name string
		src  InputSource
	}{
		{"a picture", &PictureInput{Img: img}},
		{"a pair of frames", &PairInput{First: img, Second: img, W: 8, H: 8}},
		{"a clip", &Clip{Format: 1, Channels: 1, Rate: 16000, PCM: make([]byte, 64)}},
	}
	for _, a := range srcs {
		if n := a.src.Shape().Sources; n < 1 {
			t.Errorf("VIOLATION: %s states it carries %d sources: a reader cannot tell what it is", a.name, n)
		}
	}
	for i, a := range srcs {
		for _, b := range srcs[i+1:] {
			if a.src.Kind() != b.src.Kind() {
				continue
			}
			if a.src.Shape().Sources == b.src.Shape().Sources {
				t.Errorf("VIOLATION: %s and %s both read %v and both state %d sources: "+
					"nothing tells them apart, so one of the two paths is unreachable",
					a.name, b.name, a.src.Kind(), a.src.Shape().Sources)
			}
		}
	}
	// The gate rests on two of them reading alike. If that stops being so it
	// proves nothing and must be re-aimed rather than left green.
	alike := false
	for i, a := range srcs {
		for _, b := range srcs[i+1:] {
			alike = alike || a.src.Kind() == b.src.Kind()
		}
	}
	if !alike {
		t.Fatalf("no two of these inputs read the same thing (%v, %v, %v): this gate sees nothing",
			srcs[0].src.Kind(), srcs[1].src.Kind(), srcs[2].src.Kind())
	}
	if srcs[0].src.Kind() != jlm.ReadsPixels {
		t.Fatalf("a picture reads %v, not pixels: the gate names the wrong input", srcs[0].src.Kind())
	}
}
