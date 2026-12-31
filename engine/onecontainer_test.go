package engine

import (
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestOneContainerCarriesTextAndPictures converts a text model and its
// picture projector into one container: one block space, the blocks a
// picture's rows run through after the blocks keeping a history, each block
// its own page of its own size, and one budget binding across all of them.
func TestOneContainerCarriesTextAndPictures(t *testing.T) {
	src := jlmOfPair(t, testmodels.Path("SmolVLM-256M-Instruct-Q8_0.gguf"), testmodels.Path("mmproj-SmolVLM-256M-Instruct-Q8_0.gguf"))
	c, err := jlm.Open(src)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	hist, all := c.Config().HistoryBlocks(), c.Blocks()
	if hist == 0 || all <= hist || !c.TakesPictures() {
		t.Fatalf("the container has %d blocks, %d keeping a history, and takes pictures %v; one file must carry both",
			all, hist, c.TakesPictures())
	}
	if got := c.NPages(); got < all {
		t.Fatalf("the block space is %d pages for %d blocks", got, all)
	}
	text, pic := c.PageSize(0), c.PageSize(hist)
	if text == 0 || pic == 0 || text == pic {
		t.Fatalf("the first block's page is %d bytes and that of the first block a picture runs through %d: want two sizes of their own", text, pic)
	}
	fr, err := jlm.NewFrames(c)
	if err != nil {
		t.Fatal(err)
	}
	defer fr.Close()
	if b := fr.Budget(); b != 0 && b < text+pic {
		t.Fatalf("a budget of %d holds no page of each size (%d and %d)", b, text, pic)
	}
	t.Logf("%d blocks keeping a history on %d-byte pages, %d over a picture's rows on %d-byte pages, in one block space",
		hist, text, all-hist, pic)
}
