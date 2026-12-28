package gpu

import "testing"

// scanBank joins a block of experts experts to sp, selecting sel.
func scanBank(sp *expSpace, li, experts int, sel ...uint32) *streamBank {
	st := &streamBank{li: li, nExpert: experts, sel: sel}
	st.join(sp, experts)
	return st
}

// TestAScanDoesNotEvictWhatDecodeUses holds the page space's victim rule to
// the prompt chunk that sweeps a block's experts: the pages it brings in are
// the first a later miss takes, and the pages it finds already held are not
// made recent. A block's decode holds three experts, two of them used once
// long ago; two prompt chunks of other blocks then sweep three experts each
// through a space with room for only one chunk beside the decode pages.
// With the sweep's pages stamped as decode's are, the second chunk takes the
// decode block's old pages.
func TestAScanDoesNotEvictWhatDecodeUses(t *testing.T) {
	for _, scan := range []bool{true, false} {
		name := map[bool]string{true: "scan", false: "stamped as decode"}[scan]
		t.Run(name, func(t *testing.T) {
			g := &devTier{Stats: &Stats{}}
			sp := newExpSpace([]spaceClass{{stride: spaceAlign, n: 6}})
			dec := scanBank(sp, 0, 8, 0, 1, 2)
			b := scanBank(sp, 1, 8, 0, 1, 2)
			c := scanBank(sp, 2, 8, 3, 4, 5)
			fill := func(st *streamBank) {
				st.items = st.items[:0]
				st.lookup(g)
			}
			fill(dec)
			dec.sel = []uint32{0}
			fill(dec)
			fill(dec)
			dec.sel = []uint32{0, 1, 2}
			b.scan, c.scan = scan, scan
			fill(b)
			fill(c)
			held := 0
			for e := range 3 {
				if dec.slotOf[e] >= 0 {
					held++
				}
			}
			if scan && held != 3 {
				t.Fatalf("the sweep took %d of the 3 pages decode used", 3-held)
			}
			if !scan && held == 3 {
				t.Fatal("the same sweep stamped as decode's took none of decode's pages: the comparison cannot tell the rules apart")
			}
			if scan && c.slotOf[3] < 0 {
				t.Fatal("the second chunk's own page is not held")
			}
		})
	}
}

// TestAScanTakesAnUnneededPageOfItsOwnBlock holds a sweep that fills a
// space with its own block's pages to taking the one it does not need, behind
// a page it found and holds: the first of the block's list is the sweep's own.
func TestAScanTakesAnUnneededPageOfItsOwnBlock(t *testing.T) {
	g := &devTier{Stats: &Stats{}}
	sp := newExpSpace([]spaceClass{{stride: spaceAlign, n: 2}})
	st := scanBank(sp, 0, 8, 0, 1)
	st.items = st.items[:0]
	st.lookup(g)
	st.scan = true
	st.sel = []uint32{0, 2}
	st.items = st.items[:0]
	st.lookup(g)
	if st.slotOf[0] < 0 || st.slotOf[2] < 0 || st.slotOf[1] >= 0 {
		t.Fatalf("slots after the sweep: expert 0 %d, 1 %d, 2 %d; want 0 and 2 held and 1 taken", st.slotOf[0], st.slotOf[1], st.slotOf[2])
	}
}
