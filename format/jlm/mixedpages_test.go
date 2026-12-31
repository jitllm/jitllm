package jlm

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

// TestPagesOfMixedSizesUnderATightBudget pages one block space whose pages
// are each its own block's size through a budget holding two of its four,
// in several orders, round after round: every page reads its own bytes from
// the file, the pages held never pass the budget, and the frames the pool
// maps stop growing once each page has been read, so a page of one size
// takes a frame another size left rather than mapping a fresh one each time.
// The violation swaps two pages' table entries of different sizes: each
// then reads the other's bytes, which the gate must see.
func TestPagesOfMixedSizesUnderATightBudget(t *testing.T) {
	p := filepath.Join(t.TempDir(), "mixed"+Ext)
	if _, err := Write(p, oneBlockSpaceSource(), Fingerprint{Host: "test", Writer: "test"}); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	run := func(t *testing.T, plant func(f *File)) (bad int) {
		f, err := Open(p)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		n := f.Blocks()
		sizes := make([]uint64, n)
		distinct := map[uint64]bool{}
		for b := range n {
			sizes[b] = f.PageSize(b)
			distinct[sizes[b]] = true
		}
		if n != 4 || len(distinct) < 2 {
			t.Fatalf("%d pages of %d sizes %v: the gate needs pages of mixed sizes", n, len(distinct), sizes)
		}
		want := make([][]byte, n)
		for b := range n {
			off, size := f.PageBounds(b)
			want[b] = raw[off : off+size]
		}
		if plant != nil {
			plant(f)
		}
		fr, err := NewFrames(f)
		if err != nil {
			t.Fatal(err)
		}
		defer fr.Close()
		budget := fr.DenseHeld() + f.LargestPage() + min(sizes[0], sizes[1], sizes[2], sizes[3])
		fr.SetBudget(budget)
		if pb := fr.PageBudget(); pb >= sizes[0]+sizes[1]+sizes[2]+sizes[3] {
			t.Fatalf("a page budget of %d holds every page (%v): the gate pages nothing", pb, sizes)
		}
		var fresh int64
		orders := [][]int{{0, 1, 2, 3}, {3, 2, 1, 0}, {3, 0, 2, 1}, {1, 3, 0, 2}}
		for round := range 8 {
			for _, b := range orders[round%len(orders)] {
				if err := fr.EnsurePage(b); err != nil {
					t.Fatal(err)
				}
				if got := fr.Page(b); len(got) < len(want[b]) || !bytes.Equal(got[:len(want[b])], want[b]) {
					bad++
				}
				if r, pb := fr.ResidentBytes(), fr.PageBudget(); r > pb {
					t.Fatalf("round %d, page %d: %d bytes resident over a page budget of %d", round, b, r, pb)
				}
			}
			m := fr.FreshFrames()
			switch {
			case round == 1:
				fresh = m
			case round > 1 && m > fresh:
				t.Fatalf("round %d: the pool has made %d fresh frames, %d by the second round: frames creep", round, m, fresh)
			}
		}
		in, out := fr.Faults()
		t.Logf("pages %v under %d bytes: %d faults in, %d out, %d fresh frames, %d bytes mapped, %d pages read wrong", sizes, budget, in, out, fresh, fr.MappedBytes(), bad)
		if out == 0 {
			t.Fatalf("no page was evicted under %d bytes: the budget held every page", budget)
		}
		return bad
	}
	if bad := run(t, nil); bad != 0 {
		t.Fatalf("%d page reads under the budget were not the page's bytes", bad)
	}
	swap := func(f *File) {
		for i := range f.pages {
			for j := i + 1; j < len(f.pages); j++ {
				if f.pages[i].size != f.pages[j].size {
					f.pages[i], f.pages[j] = f.pages[j], f.pages[i]
					return
				}
			}
		}
	}
	if bad := run(t, swap); bad == 0 {
		t.Fatal("VIOLATION: two pages' table entries swapped read their own bytes: the gate cannot tell a page from another")
	}
}
