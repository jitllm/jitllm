package jlm

import (
	"fmt"
	"sync/atomic"
)

// A card's frames over a model are its staging: the pages it reads before it
// uploads them. Where the host's frames over the same file hold a page, the
// card's frames copy it from them (SetSource) rather than read the file, so
// a placement reads nothing the host has read.

// sourceCore is the frames frames copy a page from (SetSource), and the
// bytes copied out of them rather than read from the file.
type sourceCore struct {
	source  atomic.Pointer[Frames]
	sourced atomic.Int64
}

// SetSource makes src the frames these copy a page from: frames over the
// same file, of memory of their own. A page src holds is copied out of it
// and never read from the file. nil reads the file alone.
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
// read from the file.
func (f *Frames) Sourced() int64 { return f.sourced.Load() }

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
			f.tick++
			if f.used != nil {
				f.used[b] = f.tick
			}
			f.hold(b)
			return f.pages[b]
		}
		gen := f.landedGen
		for f.landedGen == gen && !f.closed {
			f.landed.Wait()
		}
	}
}
