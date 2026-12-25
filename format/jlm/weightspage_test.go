package jlm_test

import (
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// TestWeightsPageNamesAPagesBlock: WeightsPage runs ExpertPage backwards --
// from a page to the block page whose blocks read it -- which is the
// direction a residency hook asks in: it holds a page and has to find whose
// it is. A block page is its own; every expert page names the block page
// whose bank put it there; a page outside the arrays is refused.
//
// VIOLATION SIGNATURE. An expert page answering itself, or always the first
// block page, sends a hook to the wrong block: every expert page is compared
// against the block FirstExpertPage put it after, and the fixture's blocks
// hold their experts in pages of their own.
func TestWeightsPageNamesAPagesBlock(t *testing.T) {
	c := newCacheFixture(t, jlm.AutoSize, 0).c
	if c.WeightsPage(-1) != -1 || c.WeightsPage(c.NPages()) != -1 {
		t.Errorf("a page outside the arrays answered %d and %d, want -1 and -1",
			c.WeightsPage(-1), c.WeightsPage(c.NPages()))
	}
	// The forward map: each bank's first expert page, by the block page its
	// blocks read.
	firsts := map[int]int{}
	for li := 0; li < c.TextSpace(); li++ {
		if p := c.FirstExpertPage(li); p >= 0 {
			firsts[p] = c.PageOf(li)
		}
	}
	if len(firsts) < 2 {
		t.Fatalf("the fixture has %d block(s) with expert pages: this proved nothing about the inverse", len(firsts))
	}
	blocks, expert := 0, 0
	for p := 0; p < c.NPages(); p++ {
		want := p
		if p >= c.TextPages() {
			// An expert page belongs to the bank whose pages start last at
			// or before it.
			want, start := -1, -1
			for f, b := range firsts {
				if f <= p && f > start {
					start, want = f, b
				}
			}
			if got := c.WeightsPage(p); got != want {
				t.Errorf("expert page %d: WeightsPage = %d, want %d", p, got, want)
			}
			expert++
			continue
		}
		if got := c.WeightsPage(p); got != want {
			t.Errorf("block page %d: WeightsPage = %d, want %d", p, got, want)
		}
		blocks++
	}
	if blocks == 0 || expert == 0 {
		t.Fatalf("%d block page(s) and %d expert page(s) read: both arrays must be walked", blocks, expert)
	}
	t.Logf("%d block page(s), %d expert page(s) over %d bank(s)", blocks, expert, len(firsts))
}
