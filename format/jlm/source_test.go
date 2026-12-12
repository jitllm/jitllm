package jlm_test

import (
	"bytes"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// TestFramesReadThroughTheirSource: frames with a source over the same file
// (jlm.Frames.SetSource: a card's staging over the host's frames) copy every
// page the source holds and read only what it does not. Every copy is held
// to the file's bytes.
//
// VIOLATION SIGNATURE. Frames that ignore their source read the file for the
// page the source holds (the read count moves).
func TestFramesReadThroughTheirSource(t *testing.T) {
	src, _ := mixedExpertSource(t)
	dst := filepath.Join(t.TempDir(), "m.jlm")
	h, err := jlm.Write(dst, src, jlm.Fingerprint{Host: "t"})
	if err != nil {
		t.Fatal(err)
	}
	c, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	ref, err := jlm.NewFrames(c)
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Close()
	want := func(p int) []byte {
		if err := ref.EnsurePage(p); err != nil {
			t.Fatal(err)
		}
		return bytes.Clone(ref.Page(p))
	}
	block := c.PageOf(0)
	e0 := c.FirstExpertPage(0)
	if e0 < 0 {
		t.Fatalf("the fixture's block 0 has no expert pages (first %d, %d in all)", e0, h.NExpPages)
	}
	wBlock, wE0 := want(block), want(e0)

	host, err := jlm.NewFrames(c, jlm.Budget(uint64(len(wBlock))+2*h.ExpPageSize))
	if err != nil {
		t.Fatal(err)
	}
	defer host.Close()
	card, err := jlm.NewFrames(c)
	if err != nil {
		t.Fatal(err)
	}
	defer card.Close()
	if err := card.SetSource(card); err == nil {
		t.Fatal("frames took themselves as their source")
	}
	if err := card.SetSource(host); err != nil {
		t.Fatal(err)
	}

	if err := host.EnsurePage(block); err != nil {
		t.Fatal(err)
	}
	reads := c.Reads()
	if err := card.EnsurePage(block); err != nil {
		t.Fatal(err)
	}
	switch {
	case c.Reads() != reads:
		t.Fatalf("the card read the file %d time(s) for a page its source holds", c.Reads()-reads)
	case card.Sourced() != int64(len(wBlock)):
		t.Fatalf("%d bytes copied from the source, the page is %d", card.Sourced(), len(wBlock))
	case !bytes.Equal(card.Page(block), wBlock):
		t.Fatal("the copied page is not the file's")
	}

	reads = c.Reads()
	if err := card.EnsurePage(e0); err != nil {
		t.Fatal(err)
	}
	if c.Reads() == reads || !bytes.Equal(card.Page(e0), wE0) {
		t.Fatal("a page the source does not hold was not read from the file")
	}
}
