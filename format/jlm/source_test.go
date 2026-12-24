package jlm_test

import (
	"bytes"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// TestFramesReadThroughTheirSource: frames with a source over the same file
// (jlm.Frames.SetSource: a card's staging over the host's frames) copy every
// page the source holds and read only what it does not; an expert page they
// read is handed to the source while the source has room for it without
// evicting, and kept out of it otherwise. Admit fills spare room alone. Every
// copy is held to the file's bytes.
//
// VIOLATION SIGNATURE. Frames that ignore their source read the file for the
// page the source holds (the read count moves), and a source that adopts
// nothing leaves the expert page the frames read out of host memory.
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
	if e0 < 0 || h.NExpPages < 3 {
		t.Fatalf("the fixture's block 0 has no expert pages (first %d, %d in all)", e0, h.NExpPages)
	}
	wBlock, wE0, wE1, wE2 := want(block), want(e0), want(e0+1), want(e0+2)

	// The budget covers the always-resident dense region too (pageShare), so
	// room for the block and two expert pages names it.
	host, err := jlm.NewFrames(c, jlm.Budget(h.DenseLen+uint64(len(wBlock))+2*h.ExpPageSize))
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

	// An expert page the host lacks: the card reads it and the host takes it
	// in, room allowing; the next one fits, the third does not.
	for i, p := range []int{e0, e0 + 1, e0 + 2} {
		if err := card.EnsurePage(p); err != nil {
			t.Fatal(err)
		}
		w := [][]byte{wE0, wE1, wE2}[i]
		if !bytes.Equal(card.Page(p), w) {
			t.Fatalf("expert page %d read by the card is not the file's", p)
		}
		switch kept := host.Filled(p); {
		case i < 2 && !kept:
			t.Fatalf("expert page %d: the host had room and did not take what the card read", p)
		case i < 2 && !bytes.Equal(host.Page(p), w):
			t.Fatalf("expert page %d handed to the host is not the file's", p)
		case i == 2 && host.Resident(p):
			t.Fatalf("expert page %d: the host took a page past its budget", p)
		}
	}
	if got := host.Adopted(); got != int64(len(wE0)+len(wE1)) {
		t.Fatalf("the host took in %d bytes, the two pages it had room for are %d", got, len(wE0)+len(wE1))
	}

	// Admit fills spare room and never evicts: the host is full.
	if ok, err := host.Admit(e0 + 2); err != nil || ok {
		t.Fatalf("Admit into a full budget: %v, %v", ok, err)
	}
	if !host.Resident(e0) || !host.Resident(e0+1) || !host.Resident(block) {
		t.Fatal("Admit evicted a page")
	}
	free, err := jlm.NewFrames(c)
	if err != nil {
		t.Fatal(err)
	}
	defer free.Close()
	if ok, err := free.Admit(e0 + 2); err != nil || !ok || !bytes.Equal(free.Page(e0+2), wE2) {
		t.Fatalf("Admit with room: %v, %v", ok, err)
	}
}

// TestDenseEntriesComeFromTheSource: frames that read dense entries on
// demand (a card's, jlm.DenseOnDemand) copy an entry out of their source's
// dense region rather than read it from the file, byte for byte the file's;
// frames without a source, or whose source has closed, read it.
//
// VIOLATION SIGNATURE. A card's frames that read every dense entry from the
// file read the head again after the host's frames read the dense region:
// the file's byte count moves by the entry's size.
func TestDenseEntriesComeFromTheSource(t *testing.T) {
	src, _ := mixedExpertSource(t)
	dst := filepath.Join(t.TempDir(), "m.jlm")
	if _, err := jlm.Write(dst, src, jlm.Fingerprint{Host: "t"}); err != nil {
		t.Fatal(err)
	}
	c, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	var e *jlm.Entry
	for i := range c.Entries() {
		if x := &c.Entries()[i]; c.InDense(x) && (e == nil || x.Rows()*x.K() > e.Rows()*e.K()) {
			e = x
		}
	}
	if e == nil {
		t.Fatal("the fixture has no dense entry")
	}
	host, err := jlm.NewFrames(c)
	if err != nil {
		t.Fatal(err)
	}
	wq, wd, ws := host.Span(e)
	want := [][]byte{bytes.Clone(wq), bytes.Clone(wd), bytes.Clone(ws)}
	same := func(who string, f *jlm.Frames) {
		q, d, s := f.Span(e)
		for i, got := range [][]byte{q, d, s} {
			if !bytes.Equal(got, want[i]) {
				t.Fatalf("%s: plane %d of the entry is not the file's", who, i)
			}
		}
	}
	card, err := jlm.NewFrames(c, jlm.DenseOnDemand())
	if err != nil {
		t.Fatal(err)
	}
	defer card.Close()
	if err := card.SetSource(host); err != nil {
		t.Fatal(err)
	}
	read := c.ReadBytes()
	same("copied", card)
	if n := c.ReadBytes() - read; n != 0 || card.Sourced() == 0 {
		t.Fatalf("the card read %d bytes of the file and copied %d for an entry its source holds", n, card.Sourced())
	}

	alone, err := jlm.NewFrames(c, jlm.DenseOnDemand())
	if err != nil {
		t.Fatal(err)
	}
	defer alone.Close()
	read = c.ReadBytes()
	same("alone", alone)
	if c.ReadBytes() == read {
		t.Fatal("frames without a source read nothing for a dense entry: the count cannot see a read")
	}

	host.Close()
	late, err := jlm.NewFrames(c, jlm.DenseOnDemand())
	if err != nil {
		t.Fatal(err)
	}
	defer late.Close()
	if err := late.SetSource(host); err != nil {
		t.Fatal(err)
	}
	read = c.ReadBytes()
	same("after the source closed", late)
	if c.ReadBytes() == read {
		t.Fatal("frames whose source closed read nothing for a dense entry")
	}
}
