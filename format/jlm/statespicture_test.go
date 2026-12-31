package jlm

import "testing"

// TestOnlyAPictureInputIsAPicture holds that an input program the prompt's
// inputs go through is not a picture's. A model that reads only a clip, or
// only rows a caller brings, states input programs of its own, and reading
// the presence of ANY input as picture support advertises pictures the model
// cannot read: what makes a picture is the front table's picture input.
func TestOnlyAPictureInputIsAPicture(t *testing.T) {
	for _, c := range []struct {
		name  string
		names []string
		wants bool
	}{
		{"tokens alone", nil, false},
		{"a clip alone", []string{FrontInputSamples, FrontRows}, false},
		{"rows a caller brings", []string{FrontInputRows, FrontRows, FrontReadout}, false},
		{"a picture", []string{FrontInputPixels, FrontRows}, true},
		{"a picture and a clip", []string{FrontInputSamples, FrontRows, FrontInputPixels, FrontRows, FrontTap}, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			f := &File{cfg: &Config{Front: FrontGraphs{Names: c.names, Graphs: make([]string, len(c.names))}}}
			if got := f.TakesPictures(); got != c.wants {
				t.Errorf("VIOLATION: %s takes pictures = %v, wants %v", c.name, got, c.wants)
			}
		})
	}
}
