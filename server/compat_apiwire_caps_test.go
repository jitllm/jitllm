package server

import (
	"slices"
	"testing"
)

// TestTheAPIShowsPicturesInItsOwnWord: the /api format's word for a model that
// takes pictures is "vision", which its clients read; our "images" is not
// passed through.
func TestTheAPIShowsPicturesInItsOwnWord(t *testing.T) {
	got := apiCaps(ModelCard{Capabilities: modelCapabilities(true, true, false, false, false, false)})
	if !slices.Contains(got, "vision") || slices.Contains(got, "images") {
		t.Fatalf("a model that takes pictures shows %v", got)
	}
	if got := apiCaps(ModelCard{Capabilities: modelCapabilities(true, false, false, false, false, false)}); slices.Contains(got, "vision") {
		t.Fatalf("a text model shows %v", got)
	}
}
