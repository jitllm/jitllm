package engine

import (
	"image"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// quadAndDisc is the picture the picture gates read, drawn
// (testmodels.QuadAndDisc).
func quadAndDisc() *image.RGBA { return testmodels.QuadAndDisc() }

// quadAndDiscPNG is the picture as a file, for a reader that takes a path.
func quadAndDiscPNG(t testing.TB) string { return testmodels.QuadAndDiscFile(t) }

// longDocument is the long prompt the card and history gates take their
// opening tokens from: the first 28000 bytes of the Go specification at a
// release, fetched and pinned (testmodels' artifacts table).
func longDocument(t testing.TB) []byte {
	t.Helper()
	b := testmodels.ReadFetched(t, "text/go_spec.html")
	if len(b) < 28000 {
		t.Fatalf("the long document is %d bytes, want 28000", len(b))
	}
	return b[:28000]
}
