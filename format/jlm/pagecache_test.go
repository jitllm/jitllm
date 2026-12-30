package jlm_test

import (
	"bytes"
	"path/filepath"
	"testing"
	"time"

	"github.com/jitllm/jitllm/format/jlm"
)

// cacheFixture is the mixture fixture written to a file of its own, a
// page cache of size bytes over it with a ceiling that never binds, the
// cache's view of its frames and an instance's view at budget (0:
// unlimited). Everything closes when t ends.
type cacheFixture struct {
	c        *jlm.File
	pc       *jlm.PageCache
	cv, inst *jlm.Frames
	block    [2]int
	e0       int
	want     map[int][]byte
}

func newCacheFixture(t *testing.T, size, budget uint64) *cacheFixture {
	t.Helper()
	src, _ := mixedExpertSource(t)
	dst := filepath.Join(t.TempDir(), "m.jlm")
	if _, err := jlm.Write(dst, src, jlm.Fingerprint{Host: "t"}); err != nil {
		t.Fatal(err)
	}
	return cacheOverFile(t, dst, jlm.NewPageCache(size), budget)
}

func cacheOverFile(t *testing.T, path string, pc *jlm.PageCache, budget uint64) *cacheFixture {
	t.Helper()
	c, err := jlm.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	pc.SetCeiling(1<<40, 0)
	cv, err := pc.Frames(c, func(o ...jlm.FramesOption) (*jlm.Frames, error) { return jlm.NewFrames(c, o...) })
	if err != nil {
		t.Fatal(err)
	}
	inst, err := cv.View(budget)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		inst.Release()
		c.Close()
		pc.Close()
	})
	fx := &cacheFixture{c: c, pc: pc, cv: cv, inst: inst, block: [2]int{c.PageOf(0), c.PageOf(1)}, e0: c.FirstExpertPage(0)}
	ref, err := jlm.NewFrames(c)
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Close()
	fx.want = map[int][]byte{}
	for p := 0; p < c.NPages(); p++ {
		if err := ref.EnsurePage(p); err != nil {
			t.Fatal(err)
		}
		fx.want[p] = bytes.Clone(ref.Page(p))
	}
	return fx
}

// TestEventsDoNotEvict: the page cache keeps what its policy keeps, and no
// event takes a page out of it. A page an instance drops because a device
// copied it (DropPage), one an instance's own budget evicts, and one a
// card's staging read from the file and then let go all stay in host
// memory, and the instance reading any of them again reads nothing from
// the file.
//
// VIOLATION SIGNATURE. Frames without the cache (size 0, which is the pager
// as it was) let each of those pages go: the arm at size 0 is run beside
// and must see them leave, or the gate cannot tell the two apart.
func TestEventsDoNotEvict(t *testing.T) {
	for _, size := range []uint64{jlm.AutoSize, 0} {
		cached := size != 0
		fx := newCacheFixture(t, size, 0)
		b0, b1 := fx.block[0], fx.block[1]
		stays := func(what string, p int) {
			t.Helper()
			if got := fx.cv.Resident(p); got != cached {
				t.Errorf("cache %v: %s: page %d in host memory %v, want %v", cached, what, p, got, cached)
			}
			if !cached {
				return
			}
			reads := fx.c.Reads()
			if err := fx.inst.EnsurePage(p); err != nil {
				t.Fatal(err)
			}
			if fx.c.Reads() != reads {
				t.Errorf("%s: page %d read from the file again with the cache holding it", what, p)
			}
			if !bytes.Equal(fx.inst.Page(p), fx.want[p]) {
				t.Errorf("%s: page %d out of the cache is not the file's bytes", what, p)
			}
		}

		// A device's copy: the instance drops the page.
		if err := fx.inst.EnsurePage(b0); err != nil {
			t.Fatal(err)
		}
		fx.inst.DropPage(b0)
		stays("DropPage", b0)
		if cached && fx.inst.Dropped() != 0 {
			t.Errorf("a page the cache kept counted %d dropped", fx.inst.Dropped())
		}

		// The instance's own eviction: a one-page budget pages b1 in over b0.
		one, err := fx.cv.View(uint64(len(fx.want[b0])))
		if err != nil {
			t.Fatal(err)
		}
		fx.inst.Release()
		if err := one.EnsurePage(b0); err != nil {
			t.Fatal(err)
		}
		if err := one.EnsurePage(b1); err != nil {
			t.Fatal(err)
		}
		if one.Retains(b0) {
			t.Fatalf("cache %v: a one-page budget retains page %d beside %d", cached, b0, b1)
		}
		if got := fx.cv.Resident(b0); got != cached {
			t.Errorf("cache %v: the instance's eviction: page %d in host memory %v, want %v", cached, b0, got, cached)
		}

		// A card's staging reads b1 afresh from the file and lets it go.
		fx.inst, err = fx.cv.View(0)
		if err != nil {
			t.Fatal(err)
		}
		host, err := fx.cv.View(0)
		if err != nil {
			t.Fatal(err)
		}
		one.Release()
		if cached {
			// Out of host memory first, so the card reads it from the file.
			fx.pc.SetSize(0)
			fx.pc.SetSize(size)
		}
		card, err := jlm.NewFrames(fx.c)
		if err != nil {
			t.Fatal(err)
		}
		if err := card.SetSource(host); err != nil {
			t.Fatal(err)
		}
		reads := fx.c.Reads()
		if err := card.EnsurePage(b1); err != nil {
			t.Fatal(err)
		}
		if fx.c.Reads() == reads {
			t.Fatalf("cache %v: the card read nothing for a page host memory did not hold", cached)
		}
		card.DropPage(b1)
		card.Close()
		stays("a card's read and eviction", b1)
		host.Release()
	}
}

// TestACardsExpertReadStaysOnTheHost: an expert page a card's staging reads
// from the file, its source holding none of it, is handed to the source --
// an instance's view, or the cache's where the CPU is not listed -- so the
// card reading it again reads nothing from the file. Under a page cache the
// staging asks the cache whether host memory holds the page before it reads
// (PageCache.Source); the hand-over is the same either way.
//
// VIOLATION SIGNATURE. A hand-over given the ranges of an earlier read
// rather than this page's (the staging's reads after PageCache.Source said
// the host had none) takes nothing in, and every read is a file read. The
// cache's view at size 0 admits nothing and runs beside: its card must read
// the file again, or the gate cannot tell the two apart.
func TestACardsExpertReadStaysOnTheHost(t *testing.T) {
	for _, tc := range []struct {
		name  string
		size  uint64
		view  bool
		keeps bool
	}{
		{"instance view", jlm.AutoSize, true, true},
		{"instance view, cache 0", 0, true, true},
		{"cache view", jlm.AutoSize, false, true},
		{"cache view, cache 0", 0, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fx := newCacheFixture(t, tc.size, 0)
			src := fx.cv
			if tc.view {
				src = fx.inst
			}
			card, err := jlm.NewFrames(fx.c)
			if err != nil {
				t.Fatal(err)
			}
			defer card.Close()
			if err := card.SetSource(src); err != nil {
				t.Fatal(err)
			}
			for i, p := range []int{fx.e0, fx.e0 + 1, fx.e0} {
				reads := fx.c.Reads()
				if err := card.EnsurePage(p); err != nil {
					t.Fatal(err)
				}
				if !bytes.Equal(card.Page(p), fx.want[p]) {
					t.Fatalf("expert page %d in the card's staging is not the file's", p)
				}
				read := fx.c.Reads() != reads
				switch {
				case i < 2 && !read:
					t.Fatalf("the card read nothing for expert page %d, which host memory did not hold", p)
				case i < 2 && src.Retains(p) != tc.keeps:
					t.Fatalf("expert page %d the card read: the source retains it %v, want %v", p, src.Retains(p), tc.keeps)
				case i == 2 && read == tc.keeps:
					t.Fatalf("expert page %d read again: from the file %v, with host memory keeping it %v", p, read, tc.keeps)
				}
				card.DropPage(p)
			}
		})
	}
}

// TestHeatDecidesTheCache: a full cache takes a page only over a colder
// one, which leaves, and refuses a colder page; an idle model's pages,
// once its heat has halved for a few half-lives, lose to an active one's;
// pages as hot as each other leave by the pager's order, an expert page
// before a block page.
//
// VIOLATION SIGNATURE. A cache that admits by arrival keeps the colder
// page; one that never decays keeps the idle model's.
func TestHeatDecidesTheCache(t *testing.T) {
	src, _ := mixedExpertSource(t)
	dir := t.TempDir()
	paths := [2]string{filepath.Join(dir, "a.jlm"), filepath.Join(dir, "b.jlm")}
	for _, p := range paths {
		if _, err := jlm.Write(p, src, jlm.Fingerprint{Host: "t"}); err != nil {
			t.Fatal(err)
		}
	}
	probe := cacheOverFile(t, paths[0], jlm.NewPageCache(jlm.AutoSize), 0)
	ep := uint64(len(probe.want[probe.e0]))
	e0, e1 := probe.e0, probe.e0+1

	t.Run("hotter over colder", func(t *testing.T) {
		fx := cacheOverFile(t, paths[0], jlm.NewPageCache(ep), 0)
		fx.inst.UseExpertN(e0, 5)
		fx.inst.UseExpertN(e1, 1)
		in := func(p int) {
			if err := fx.inst.EnsurePage(p); err != nil {
				t.Fatal(err)
			}
			fx.inst.DropPage(p)
			fx.pc.Settle()
		}
		in(e1)
		if !fx.cv.Retains(e1) {
			t.Fatal("an empty cache did not take a page")
		}
		in(e0)
		if !fx.cv.Retains(e0) || fx.cv.Retains(e1) {
			t.Fatalf("full, the hotter page (heat %d) did not displace the colder (heat %d): holds e0 %v, e1 %v",
				fx.cv.Heat(e0), fx.cv.Heat(e1), fx.cv.Retains(e0), fx.cv.Retains(e1))
		}
		in(e1)
		if fx.cv.Retains(e1) || !fx.cv.Retains(e0) {
			t.Fatal("full, the colder page was admitted over the hotter")
		}
		if st := fx.pc.Stats(); st.Over != 1 || st.Refused < 1 {
			t.Fatalf("admitted over a colder page %d time(s), refused %d, want 1 and at least 1", st.Over, st.Refused)
		}
	})

	t.Run("an idle model cools", func(t *testing.T) {
		pc := jlm.NewPageCache(ep)
		a := cacheOverFile(t, paths[0], pc, 0)
		b := cacheOverFile(t, paths[1], pc, 0)
		a.inst.UseExpertN(e0, 64)
		b.inst.UseExpertN(e0, 8)
		if err := a.inst.EnsurePage(e0); err != nil {
			t.Fatal(err)
		}
		a.inst.DropPage(e0)
		if err := b.inst.EnsurePage(e0); err != nil {
			t.Fatal(err)
		}
		b.inst.DropPage(e0)
		pc.Settle()
		if !a.cv.Retains(e0) || b.cv.Retains(e0) {
			t.Fatal("before any half-life, the hotter model's page is not the one held")
		}
		// a idles for four half-lives; b keeps its rate.
		for range 4 {
			pc.Halve()
			b.inst.UseExpertN(e0, 4)
		}
		if err := b.inst.EnsurePage(e0); err != nil {
			t.Fatal(err)
		}
		b.inst.DropPage(e0)
		pc.Settle()
		if a.cv.Retains(e0) || !b.cv.Retains(e0) {
			t.Fatalf("after four half-lives the idle model's page (heat %d) kept the active one's (heat %d) out",
				a.cv.Heat(e0), b.cv.Heat(e0))
		}
	})

	t.Run("ties by the pager's order", func(t *testing.T) {
		b0 := probe.block[0]
		bp := uint64(len(probe.want[b0]))
		fx := cacheOverFile(t, paths[0], jlm.NewPageCache(bp+ep), 0)
		for _, p := range []int{b0, e0} {
			if err := fx.inst.EnsurePage(p); err != nil {
				t.Fatal(err)
			}
			fx.inst.DropPage(p)
		}
		if !fx.cv.Retains(b0) || !fx.cv.Retains(e0) {
			t.Fatal("the cache did not take two pages it has room for")
		}
		fx.inst.UseExpertN(e1, 1)
		if err := fx.inst.EnsurePage(e1); err != nil {
			t.Fatal(err)
		}
		fx.inst.DropPage(e1)
		fx.pc.Settle()
		if fx.cv.Retains(e0) || !fx.cv.Retains(b0) || !fx.cv.Retains(e1) {
			t.Fatalf("two pages as cold as each other: the expert page did not go first (block %v, e0 %v, e1 %v)",
				fx.cv.Retains(b0), fx.cv.Retains(e0), fx.cv.Retains(e1))
		}
	})
}

// TestCacheShrinksUnderAReader: shrinking the cache while a reader holds
// one of its pages (a card copying it) leaves the page whole until the
// reader lets go, and the page goes then; every other page and its memory
// go at once.
//
// VIOLATION SIGNATURE. A shrink that frees a pinned page unmaps the bytes
// under the reader: the read after the shrink faults or reads other bytes.
func TestCacheShrinksUnderAReader(t *testing.T) {
	fx := newCacheFixture(t, jlm.AutoSize, 0)
	b0, b1 := fx.block[0], fx.block[1]
	for _, p := range []int{b0, b1} {
		if err := fx.inst.EnsurePage(p); err != nil {
			t.Fatal(err)
		}
		fx.inst.DropPage(p)
	}
	if !fx.cv.Retains(b0) || !fx.cv.Retains(b1) {
		t.Fatal("the cache did not take the dropped pages")
	}
	mapped := fx.cv.MappedBytes()
	lease, ok := fx.cv.HoldFilled(b0)
	if !ok {
		t.Fatal("the cache's page is not filled")
	}
	page := fx.cv.Page(b0)
	fx.pc.SetSize(0)
	if !bytes.Equal(page, fx.want[b0]) {
		t.Fatal("a shrink changed the bytes of a page a reader holds")
	}
	if fx.cv.Retains(b1) {
		t.Fatal("a shrink to 0 kept a page no reader holds")
	}
	if got, want := fx.cv.MappedBytes(), mapped-uint64(len(fx.want[b1])); got > want {
		t.Fatalf("after the shrink %d bytes mapped, want at most %d: the unpinned page's memory did not go back", got, want)
	}
	if !fx.cv.Retains(b0) {
		t.Fatal("the held page left before its reader let go")
	}
	lease.Release()
	if fx.cv.Resident(b0) || fx.pc.Held() != 0 {
		t.Fatalf("the reader let go and the page stayed (resident %v, %d bytes held)", fx.cv.Resident(b0), fx.pc.Held())
	}
	if got := fx.cv.MappedBytes(); got > mapped-uint64(len(fx.want[b0])+len(fx.want[b1])) {
		t.Fatalf("%d bytes still mapped once both pages left", got)
	}
}

// TestAPreloadFillsTheInstanceView: a model preloaded at Open is held by
// the instance that pages through it, read once. The frames the page cache
// makes are its own view, which keeps only what the cache's size admits,
// and at Open no instance has given the cache a ceiling: the preload runs
// on the first view made of them, an instance's, which retains every page.
//
// VIOLATION SIGNATURE. The preload run on the cache's view (main after the
// page cache, before this gate): each page is read and let go at once, the
// file read for the whole model and the instance holding none of it, so a
// card placed next reads every page from the file again.
func TestAPreloadFillsTheInstanceView(t *testing.T) {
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
	pc := jlm.NewPageCache(jlm.AutoSize)
	defer pc.Close()
	cv, err := pc.Frames(c, func(o ...jlm.FramesOption) (*jlm.Frames, error) {
		fr, err := jlm.NewFrames(c, o...)
		if err == nil {
			fr.StartPreload(4)
		}
		return fr, err
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := cv.WaitPreload(); err != nil {
		t.Fatal(err)
	}
	inst, err := cv.View(0)
	if err != nil {
		t.Fatal(err)
	}
	defer inst.Release()
	if err := inst.WaitPreload(); err != nil {
		t.Fatal(err)
	}
	var pages uint64
	cs := c.H.Chunk
	held := 0
	for p := range c.NPages() {
		_, n := c.PageBounds(p)
		pages += (n + cs - 1) / cs * cs
		if inst.Retains(p) {
			held++
		}
	}
	t.Logf("the instance's view retains %d of %d pages; the file was read for %d bytes, its pages are %d", held, c.NPages(), c.PagedBytes(), pages)
	if held != c.NPages() {
		t.Fatalf("the instance's view retains %d of the %d pages the preload read: the preload ran where nothing keeps its pages", held, c.NPages())
	}
	if c.PagedBytes() > pages {
		t.Fatalf("the preload read the file for %d bytes, its pages are %d", c.PagedBytes(), pages)
	}
}

// TestASelectionHoldsItsOwnPagesFirst: of a selection of expert pages, those
// the view holds are pinned first (HoldHeld), which claims nothing from
// another view and evicts nothing; the claim of the cache's page after them
// evicts a page outside the selection. A view of two pages holds x and y, y
// the least recently used, and the selection is the cache's z, then y.
//
// VIOLATION SIGNATURE. Pinning in the selection's order with HoldFilled
// alone: claiming z evicts y, the selection's own page, which is then
// claimed back.
func TestASelectionHoldsItsOwnPagesFirst(t *testing.T) {
	for _, viol := range []bool{false, true} {
		fx := newCacheFixture(t, jlm.AutoSize, 0)
		x, y, z := fx.e0, fx.e0+1, fx.e0+2
		if err := fx.inst.EnsurePage(z); err != nil {
			t.Fatal(err)
		}
		fx.inst.DropPage(z)
		// The budget covers the always-resident dense region too, so room for
		// x and y is that region and the two of them (Frames.pageShare); a
		// budget of the two pages alone leaves the one-frame floor, and x
		// pages in over y.
		fx.inst.SetBudget(fx.c.H.DenseLen + fx.c.PageBytes(x) + fx.c.PageBytes(y))
		for _, p := range []int{y, x} {
			if err := fx.inst.EnsurePage(p); err != nil {
				t.Fatal(err)
			}
		}
		switch {
		case !fx.cv.Retains(z):
			t.Fatal("the cache does not hold z, which the view dropped")
		case fx.inst.Retains(z):
			t.Fatal("the view still holds z after DropPage")
		case !fx.inst.Retains(x):
			t.Fatal("the view does not hold x")
		case !fx.inst.Retains(y):
			t.Fatal("the view does not hold y")
		}
		in0, out0 := fx.inst.Faults()
		var held []jlm.Lease
		if viol {
			for _, p := range []int{z, y} {
				if l, ok := fx.inst.HoldFilled(p); ok {
					held = append(held, l)
				}
			}
		} else {
			if _, ok := fx.inst.HoldHeld(z); ok {
				t.Fatal("HoldHeld took the cache's page")
			}
			if in, out := fx.inst.Faults(); in != in0 || out != out0 {
				t.Fatalf("HoldHeld of the cache's page faulted %d and evicted %d", in-in0, out-out0)
			}
			l, ok := fx.inst.HoldHeld(y)
			if !ok {
				t.Fatal("HoldHeld did not pin the view's own page")
			}
			held = append(held, l)
			if l, ok = fx.inst.HoldFilled(z); !ok {
				t.Fatal("the cache's page is not resident")
			}
			held = append(held, l)
		}
		in, _ := fx.inst.Faults()
		lost := !fx.inst.Retains(y) || in-in0 != 1
		for i := range held {
			held[i].Release()
		}
		switch {
		case viol && !lost:
			t.Fatal("VIOLATION: pinning in the selection's order kept y: the gate cannot tell the orders apart")
		case viol:
			t.Logf("violation (selection order): claiming z took y, %d faults for one page not held", in-in0)
		case lost:
			t.Fatalf("the selection's own page was evicted, or it faulted %d pages for one not held", in-in0)
		case fx.inst.Retains(x):
			t.Fatal("claiming z over a full budget evicted nothing")
		}
	}
}

// TestAPageReadInPartsReachesTheCacheWhole: a card's frames read an expert
// page in two reads, as a page split across stream groups is read, and hand
// each to the cache view they page through. The cache ends up holding the
// page whole, so the next card asking for it copies it and reads nothing
// from the file.
//
// VIOLATION SIGNATURE. A cache view that takes only a reader's first part of
// a page -- the frame placed, every later part refused because the view
// holds the page already -- keeps it partial for good, and the next card
// reads the file again for every page read that way: on gpt-oss-20b
// streamed through a V100, 63.75 GiB read again for an 11.3 GiB file.
func TestAPageReadInPartsReachesTheCacheWhole(t *testing.T) {
	fx := newCacheFixture(t, jlm.AutoSize, 0)
	p := fx.e0
	base, n := fx.c.PageBounds(p)
	first, err := jlm.NewFrames(fx.c)
	if err != nil {
		t.Fatal(err)
	}
	defer first.Close()
	if err := first.SetSource(fx.cv); err != nil {
		t.Fatal(err)
	}
	cs := first.ChunkBytes()
	half := n / 2 / cs * cs
	if half == 0 || half >= n {
		t.Fatalf("expert page of %d bytes at %d-byte chunks does not split in two", n, cs)
	}
	for _, r := range []jlm.Range{{Off: base, N: half}, {Off: base + half, N: n - half}} {
		if err := first.EnsureRanges(p, []jlm.Range{r}); err != nil {
			t.Fatal(err)
		}
	}
	if !bytes.Equal(first.Page(p), fx.want[p]) {
		t.Fatalf("expert page %d read in two parts is not the file's", p)
	}
	if !fx.cv.Filled(p) {
		t.Fatalf("the cache view holds expert page %d in part after a card read it whole in two parts", p)
	}
	// On a file nothing has read, the second part is the page's other
	// chunks, not the page again.
	fresh, err := jlm.Open(fx.c.Path)
	if err != nil {
		t.Fatal(err)
	}
	defer fresh.Close()
	parts, err := jlm.NewFrames(fresh)
	if err != nil {
		t.Fatal(err)
	}
	defer parts.Close()
	for _, r := range []jlm.Range{{Off: base, N: half}, {Off: base + half, N: n - half}} {
		if err := parts.EnsureRanges(p, []jlm.Range{r}); err != nil {
			t.Fatal(err)
		}
	}
	if again := fresh.ReadAgainBytes(); again != 0 {
		t.Fatalf("a page read once, in two parts, counts %d bytes read again", again)
	}
	next, err := jlm.NewFrames(fx.c)
	if err != nil {
		t.Fatal(err)
	}
	defer next.Close()
	if err := next.SetSource(fx.cv); err != nil {
		t.Fatal(err)
	}
	reads := fx.c.Reads()
	if err := next.EnsurePage(p); err != nil {
		t.Fatal(err)
	}
	if got := fx.c.Reads() - reads; got != 0 {
		t.Fatalf("the next card read the file %d time(s) for expert page %d, which the cache holds", got, p)
	}
	if !bytes.Equal(next.Page(p), fx.want[p]) {
		t.Fatalf("expert page %d copied from the cache is not the file's", p)
	}
}

// TestARunTheCacheHoldsInPartReadsOnlyTheRest: a card's frames read the
// first part of an expert page through the cache view, and a second card's
// frames then ask for a range from the chunk before that part's end to the
// page's end. The cache holds the first chunk of that range and not the
// rest, so the second card copies the chunk it holds and reads only the
// chunks it lacks from the file.
//
// VIOLATION SIGNATURE. A reader that copies from the cache only when it
// holds every chunk of the run reads the whole run, the held chunk again:
// gpt-oss-20b streamed through a V100 read 95 MiB of its pages twice, a
// chunk at the cut of every expert page.
func TestARunTheCacheHoldsInPartReadsOnlyTheRest(t *testing.T) {
	fx := newCacheFixture(t, jlm.AutoSize, 0)
	p := fx.e0
	base, n := fx.c.PageBounds(p)
	first, err := jlm.NewFrames(fx.c)
	if err != nil {
		t.Fatal(err)
	}
	defer first.Close()
	if err := first.SetSource(fx.cv); err != nil {
		t.Fatal(err)
	}
	cs := first.ChunkBytes()
	half := n / 2 / cs * cs
	if half < cs || half >= n {
		t.Fatalf("expert page of %d bytes at %d-byte chunks does not split in two", n, cs)
	}
	if err := first.EnsureRanges(p, []jlm.Range{{Off: base, N: half}}); err != nil {
		t.Fatal(err)
	}
	next, err := jlm.NewFrames(fx.c)
	if err != nil {
		t.Fatal(err)
	}
	defer next.Close()
	if err := next.SetSource(fx.cv); err != nil {
		t.Fatal(err)
	}
	read := fx.c.ReadBytes()
	if err := next.EnsureRanges(p, []jlm.Range{{Off: base + half - cs, N: n - half + cs}}); err != nil {
		t.Fatal(err)
	}
	got := uint64(fx.c.ReadBytes() - read)
	t.Logf("page of %d bytes, %d-byte chunks: the cache held the first %d; the next card read %d for the range from %d", n, cs, half, got, half-cs)
	if got > n-half {
		t.Fatalf("the next card read %d bytes for a range of which the cache held %d: only the %d it lacked were to read",
			got, cs, n-half)
	}
	if !bytes.Equal(next.Page(p)[half-cs:], fx.want[p][half-cs:]) {
		t.Fatalf("expert page %d, part copied and part read, is not the file's", p)
	}
}

// TestAReadAheadEndsBeforeItsFileCloses: a read ahead running when the last
// instance lets its file go finishes the page it is reading before the cache
// lets the file's frames go. Each round starts a read ahead over every expert
// page and releases the file a little later than the last, so some rounds
// release it while the read ahead is between pages.
//
// VIOLATION SIGNATURE. Without the cache waiting for the read ahead, the read
// ahead marks its page filled in frames the release has emptied, and the
// process dies of an index out of range in markFilled.
func TestAReadAheadEndsBeforeItsFileCloses(t *testing.T) {
	src, _ := mixedExpertSource(t)
	path := filepath.Join(t.TempDir(), "m.jlm")
	if _, err := jlm.Write(path, src, jlm.Fingerprint{Host: "t"}); err != nil {
		t.Fatal(err)
	}
	cut, whole := 0, 0
	for r := range 400 {
		pc := jlm.NewPageCache(jlm.AutoSize)
		c, err := jlm.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		pc.SetCeiling(1<<40, 0)
		cv, err := pc.Frames(c, func(o ...jlm.FramesOption) (*jlm.Frames, error) { return jlm.NewFrames(c, o...) })
		if err != nil {
			t.Fatal(err)
		}
		inst, err := cv.View(0)
		if err != nil {
			t.Fatal(err)
		}
		pages := c.NPages() - c.FirstExpertPage(0)
		for p := c.FirstExpertPage(0); p < c.NPages(); p++ {
			inst.UseExpertN(p, 4)
		}
		pc.SetReadAhead(true)
		started := make(chan struct{})
		read := make(chan int)
		go func() {
			close(started)
			read <- pc.ReadAhead()
		}()
		<-started
		time.Sleep(time.Duration(r%40) * time.Microsecond)
		inst.Release()
		c.Close()
		switch n := <-read; {
		case n > 0 && n < pages:
			cut++
		case n == pages:
			whole++
		}
		pc.Close()
	}
	if cut == 0 {
		t.Fatalf("no round released the file between two pages of its read ahead (%d read every page): this gate proved nothing", whole)
	}
	t.Logf("%d round(s) released the file between two pages of its read ahead, %d read every page first", cut, whole)
}
