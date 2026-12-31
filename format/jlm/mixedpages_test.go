package jlm

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

// TestPagesOfMixedSizesUnderATightBudget pages one block space whose pages
// are each its own block's size through a budget below them, in several
// orders, round after round: every page reads its own bytes from the file,
// the pages held and the frame memory the pool maps never pass the budget,
// and the pool maps no fresh frame once each page has been read, so a page
// of one size takes the frame a page of another size left rather than
// mapping one and unmapping the other on every page-in. Two budgets: the
// largest page and the smallest, below one frame of each size class (every
// page takes the largest's frame), and one frame of each class (each page
// its class's). The violations: two pages' table entries of different sizes
// swapped, each then reading the other's bytes; and every page taking a
// frame of its own size, which maps fresh frames round after round.
func TestPagesOfMixedSizesUnderATightBudget(t *testing.T) {
	p := filepath.Join(t.TempDir(), "mixed"+Ext)
	if _, err := Write(p, oneBlockSpaceSource(), Fingerprint{Host: "test", Writer: "test"}); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	run := func(t *testing.T, classes bool, plant func(f *File), pool func(fr *Frames)) (bad, creep int) {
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
		if _, tops := sizeClasses(sizes); classes {
			if len(tops) < 2 {
				t.Fatalf("pages %v are one size class: the gate needs two", sizes)
			}
			budget = fr.DenseHeld()
			for _, n := range tops {
				budget += n
			}
		}
		fr.SetBudget(budget)
		if pool != nil {
			pool(fr)
		}
		if pb := fr.PageBudget(); pb >= sizes[0]+sizes[1]+sizes[2]+sizes[3] {
			t.Fatalf("a page budget of %d holds every page (%v): the gate pages nothing", pb, sizes)
		}
		base := fr.MappedBytes()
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
				r, pb := fr.ResidentBytes(), fr.PageBudget()
				if r > pb {
					t.Fatalf("round %d, page %d: %d bytes resident over a page budget of %d", round, b, r, pb)
				}
				if m := fr.MappedBytes() - base; m > pb {
					t.Fatalf("round %d, page %d: the pool maps %d bytes of frames over a page budget of %d", round, b, m, pb)
				}
			}
			m := fr.FreshFrames()
			switch {
			case round == 1:
				fresh = m
			case round > 1 && m > fresh:
				creep++
			}
		}
		in, out := fr.Faults()
		t.Logf("pages %v under %d bytes: %d faults in, %d out, %d fresh frames by the second round, %d at the end, %d bytes mapped, %d pages read wrong",
			sizes, budget, in, out, fresh, fr.FreshFrames(), fr.MappedBytes(), bad)
		if out == 0 {
			t.Fatalf("no page was evicted under %d bytes: the budget held every page", budget)
		}
		return bad, creep
	}
	for _, classes := range []bool{false, true} {
		if bad, creep := run(t, classes, nil, nil); bad != 0 || creep != 0 {
			t.Fatalf("a frame of each class %v: %d page reads under the budget were not the page's bytes; %d rounds past the second mapped fresh frames", classes, bad, creep)
		}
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
	if bad, _ := run(t, false, swap, nil); bad == 0 {
		t.Fatal("VIOLATION: two pages' table entries swapped read their own bytes: the gate cannot tell a page from another")
	}
	ownSize := func(fr *Frames) {
		clear(fr.frameOf)
		fr.classFrames, fr.topFrame = 0, 0
	}
	for _, classes := range []bool{false, true} {
		if _, creep := run(t, classes, nil, ownSize); creep == 0 {
			t.Fatalf("VIOLATION: a frame of each class %v, pages taking frames of their own size mapped no fresh frame past the second round: the gate cannot see frames creep", classes)
		}
	}
}
