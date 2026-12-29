package jlm

import (
	"fmt"
	"sync/atomic"
)

// A card's frames over a model are its staging: the pages it reads before it
// uploads them. Where the host's frames over the same file hold a page, the
// card's frames copy it from them (SetSource) rather than read the file, so
// a placement reads nothing the host has read. Its expert pages are read
// every token a selection misses the card, so an expert page they read from
// the file is handed to the host's frames while the host's budget has room
// for it: the host then holds each expert page once, for every card
// streaming it and for the host's own experts, under the one page budget,
// and the card keeps only its staging. A block page the card holds whole is
// not handed over: the card is where it lives. Nor is an expert page of
// frames that keep their expert pages (KeepExperts): those frames are where
// it lives, and a copy in the source would be a second one nothing reads.

// sourceCore is what frames read an expert page through: the frames they
// copy it from (SetSource), and what that has served and taken.
type sourceCore struct {
	source atomic.Pointer[Frames]
	// sourced is the bytes copied out of the source rather than read from
	// the file; adopted the bytes these frames took in from frames that read
	// them (adopt).
	sourced, adopted atomic.Int64
	// lent is the bytes of sheets read straight from the source's frame
	// (LendFromSource), copied nowhere; expSourced the part of pageSourced
	// copied into an expert page.
	lent, expSourced atomic.Int64
	// pageSourced is the part of sourced that came through a page, the rest
	// being the dense region (denseSpan). They answer different questions: a
	// page belongs to one block and so to one card, while a dense entry is
	// read by whoever binds it and dropped again (DropDense), so a model
	// with a prediction head reads its head's dense entries once per reader.
	pageSourced atomic.Int64
	// keeps says these frames keep the expert pages they read (KeepExperts).
	keeps atomic.Bool
}

// SetSource makes src the frames these copy a page from: frames over the
// same file, of memory of their own. A page src holds is copied out of it
// and never read from the file; an expert page these frames read from the
// file is handed to src while src's budget has room for it without
// evicting anything. nil reads the file alone.
func (f *Frames) SetSource(src *Frames) error {
	if src != nil && (src.file != f.file || src.frameCore == f.frameCore) {
		return fmt.Errorf("jlm: a source of %s's frames must be other frames over the same file", f.file.Path)
	}
	f.source.Store(src)
	return nil
}

// Source is the frames SetSource set, nil for none.
func (f *Frames) Source() *Frames { return f.source.Load() }

// Sourced is the bytes these frames copied from their source rather than
// read from the file, and Adopted the bytes they took in from frames whose
// source they are.
func (f *Frames) Sourced() int64 { return f.sourced.Load() }
func (f *Frames) Adopted() int64 { return f.adopted.Load() }

// ExpertsSourced is the part of SourcedPages copied into expert pages.
func (f *Frames) ExpertsSourced() int64 { return f.expSourced.Load() }

// Lent is the bytes sheets were read straight out of the source's frames
// (LendFromSource) rather than copied into these.
func (f *Frames) Lent() int64 { return f.lent.Load() }

// LendFromSource pins page b in the frames these copy from (SetSource),
// where those hold every chunk of rs and a copy from them is how these
// would get it, and returns those frames with the pin: the reader reads rs
// out of the source's frame and copies it into nothing -- a card sends a
// sheet from the process's cache's frame, which it page-locks (FrameLocker),
// rather than copying it into a staging frame of its own first. It reads
// nothing and places nothing: ok false is "read through these frames". n is
// the bytes the reader takes, counted in Lent. A use counts in the cache's
// heat as a copy would.
func (f *Frames) LendFromSource(b int, rs []Range, n int64) (src *Frames, l Lease, ok bool) {
	if f == nil || b < 0 || b >= len(f.pages) {
		return nil, Lease{}, false
	}
	src = f.source.Load()
	if src == nil || src.cache != nil && src.cache.Source(f.file, b, f.loc).Copy != CopyHost {
		return nil, Lease{}, false
	}
	if src.lend(b, rs) == nil {
		return nil, Lease{}, false
	}
	f.lent.Add(n)
	return src, Lease{f: src, b: b}, true
}

// SourcedPages is the part of Sourced that came through a page rather than
// the dense region.
func (f *Frames) SourcedPages() int64 { return f.pageSourced.Load() }

// Admit reads page b in when this view holds it already or has room for it
// without evicting anything, and reports whether the page is here: a read
// that fills spare room behind the caller, which may run beside readers
// holding spans, since it takes no page from anyone.
func (f *Frames) Admit(b int) (bool, error) {
	if f == nil || b < 0 || b >= len(f.pages) {
		return false, fmt.Errorf("jlm: block %d", b)
	}
	off, size := f.file.pageAt(b)
	var rs [1]Range
	rs[0] = Range{Off: off, N: size}
	switch err := f.ensureRanges(b, rs[:], claimAdmit); {
	case err == errNoRoom:
		return false, nil
	case err != nil:
		return false, err
	}
	return true, nil
}

// runRanges is runs of page b as byte ranges of the file, in pl's scratch.
func (f *Frames) runRanges(pl *ioPlan, base, psize uint64, runs []run) []Range {
	cs := f.chunkSize()
	pl.ranges = pl.ranges[:0]
	for _, r := range runs {
		lo, hi := uint64(r.lo)*cs, min(uint64(r.hi)*cs, psize)
		pl.ranges = append(pl.ranges, Range{Off: base + lo, N: hi - lo})
	}
	return pl.ranges
}

// fromSource fills runs of page b, at base in the file, from src where src
// holds every byte of them, and reports whether it did. The source's page
// is pinned while it is copied, so its own budget cannot take it away
// underneath.
func (f *Frames) fromSource(src *Frames, b int, page []byte, base uint64, rs []Range) bool {
	from := src.lend(b, rs)
	if from == nil {
		return false
	}
	defer src.unpin(b)
	var n int64
	for _, r := range rs {
		lo, hi := r.Off-base, r.Off-base+r.N
		copy(page[lo:hi], from[lo:hi])
		n += int64(r.N)
	}
	f.sourced.Add(n)
	f.pageSourced.Add(n)
	if f.file.expertPage(b) {
		f.expSourced.Add(n)
	}
	return true
}

// live reports whether f is still one of its frames' views. Callers hold
// f.mu.
func (f *Frames) live() bool {
	for _, v := range f.views {
		if v == f {
			return !f.closed
		}
	}
	return false
}

// lend pins page b and returns it when every chunk of rs is filled, waiting
// for any of them another caller is reading; nil, and nothing pinned, when
// the page or a chunk of it is not here. The page counts as used now in
// this view's order. Release with unpin.
func (f *Frames) lend(b int, rs []Range) []byte {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.landed.L == nil {
		f.landed.L = &f.mu
	}
	for {
		if !f.live() || f.pages[b] == nil || f.filled == nil || f.filled[b] == nil {
			return nil
		}
		have := f.filled[b]
		base, _ := f.file.pageAt(b)
		var busy []bool
		if f.busy != nil && len(f.busy[b]) == len(have) {
			busy = f.busy[b]
		}
		waits := false
		for _, r := range rs {
			lo, hi := f.chunkSpan(r, base, len(have))
			for c := lo; c < hi; c++ {
				switch {
				case have[c]:
				case busy != nil && busy[c]:
					waits = true
				default:
					return nil
				}
			}
		}
		if !waits {
			f.stamp(b)
			f.hold(b)
			if f.cache != nil {
				var n uint64
				for _, r := range rs {
					n += r.N
				}
				f.cache.used(f.frameCore, b, n)
			}
			return f.pages[b]
		}
		gen := f.landedGen
		for f.landedGen == gen && !f.closed {
			f.landed.Wait()
		}
	}
}

// splitHeld splits runs of page b, in chunks of cs bytes, into the stretches
// this view holds or is reading (held) and the rest (miss), in pl's scratch;
// nothing where it holds no part of the page or counts it in chunks of
// another size.
func (f *Frames) splitHeld(pl *ioPlan, b int, runs []run, cs uint64) (held, miss []run) {
	f.mu.Lock()
	defer f.mu.Unlock()
	held, miss = pl.held[:0], pl.miss[:0]
	if !f.live() || f.chunkSize() != cs || f.pages[b] == nil || f.filled == nil {
		return nil, nil
	}
	nc := f.chunksFor(b)
	have := f.filled[b]
	if len(have) != nc {
		return nil, nil
	}
	var busy []bool
	if f.busy != nil && len(f.busy[b]) == nc {
		busy = f.busy[b]
	}
	in := func(c int) bool { return c < nc && (have[c] || busy != nil && busy[c]) }
	for _, r := range runs {
		for c := r.lo; c < r.hi; {
			e, h := c+1, in(c)
			for e < r.hi && in(e) == h {
				e++
			}
			if h {
				held = append(held, run{c, e})
			} else {
				miss = append(miss, run{c, e})
			}
			c = e
		}
	}
	pl.held, pl.miss = held, miss
	return held, miss
}

// adopt takes in rs of page b, which other frames read into from (the
// page, from its first byte): where this view has no frame for the page and
// room for one without evicting anything, it gets one, and the chunks rs
// covers whole are copied into it; where it holds the page already, the
// chunks of rs it lacks and nobody is reading are copied into that frame.
// Anything else leaves the view as it was. pl is the caller's scratch.
//
// A reader fills a page in several reads (its runs, a stream group each),
// and each hands over what it read: the first places the frame, the rest
// complete it. Refusing every read after the first left the page partial
// here for good, so every later reader found a chunk missing and read the
// file again.
func (f *Frames) adopt(pl *ioPlan, b int, from []byte, rs []Range) {
	dst, runs := f.placeAdopted(pl, b, rs)
	if dst == nil {
		return
	}
	_, psize := f.file.pageAt(b)
	cs := f.chunkSize()
	var n int64
	for _, r := range runs {
		lo, hi := uint64(r.lo)*cs, min(uint64(r.hi)*cs, psize)
		copy(dst[lo:hi], from[lo:hi])
		n += int64(hi - lo)
	}
	f.landAdopted(b, runs)
	f.adopted.Add(n)
}

// placeAdopted is adopt's claim: page b's frame, placed where the view has
// none and pinned, and the runs of its chunks rs covers whole that are not
// filled or being read, marked as being read; a nil frame where the view
// takes nothing. Like Admit's claim it evicts nothing.
func (f *Frames) placeAdopted(pl *ioPlan, b int, rs []Range) ([]byte, []run) {
	defer f.flushRecycled()
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.live() {
		return nil, nil
	}
	base, psize := f.file.pageAt(b)
	held := f.pages[b] != nil
	if !held {
		if f.isCache() {
			if !f.cache.admits(f.frameCore, b, psize) {
				return nil, nil
			}
		} else if !f.roomFor(psize) {
			return nil, nil
		}
	}
	nc := f.chunksFor(b)
	cs := f.chunkSize()
	var have, busy []bool
	if held {
		if f.filled == nil || len(f.filled[b]) != nc {
			return nil, nil
		}
		have, busy = f.filled[b], f.busyOf(b, nc)
	}
	runs := pl.adopt[:0]
	for _, r := range rs {
		if r.Off < base || r.Off+r.N > base+psize || r.N == 0 {
			continue
		}
		lo := int((r.Off - base + cs - 1) / cs)
		hi := int((r.Off + r.N - base) / cs)
		if r.Off+r.N == base+psize {
			hi = nc
		}
		// Of a held page, only the stretches of chunks it lacks and no
		// reader is filling.
		for c := lo; c < hi; {
			if held && (have[c] || busy[c]) {
				c++
				continue
			}
			e := c + 1
			for e < hi && !(held && (have[e] || busy[e])) {
				e++
			}
			runs = append(runs, run{c, e})
			c = e
		}
	}
	pl.adopt = runs
	if len(runs) == 0 {
		return nil, nil
	}
	if !held && f.place(b, psize) != nil {
		return nil, nil
	}
	busy = f.busyOf(b, nc)
	for _, r := range runs {
		for c := r.lo; c < r.hi; c++ {
			busy[c] = true
		}
	}
	f.hold(b)
	return f.pages[b], runs
}

// landAdopted marks adopt's runs filled, wakes the callers that joined
// them and unpins the page.
func (f *Frames) landAdopted(b int, runs []run) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.clearBusy(b, runs)
	if f.filled != nil && f.filled[b] != nil {
		for _, r := range runs {
			for c := r.lo; c < r.hi && c < len(f.filled[b]); c++ {
				f.filled[b][c] = true
			}
		}
	}
	if f.landed.L == nil {
		f.landed.L = &f.mu
	}
	f.landedGen++
	f.landed.Broadcast()
	f.drop(b)
}

// KeepExperts says whether these frames keep the expert pages they read --
// a card's frames sized to hold every bank it streams out of them: an
// expert page they read from the file stays theirs alone, not handed to
// their source.
func (f *Frames) KeepExperts(on bool) { f.keeps.Store(on) }
