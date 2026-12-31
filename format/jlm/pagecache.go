package jlm

import (
	"cmp"
	"slices"
	"sync"
	"sync/atomic"
)

// PageCache is the process's page cache: for every open container, the one
// copy of its pages the process holds outside any instance's working set,
// in the pools it borrows memory from. Every frames over a file the cache
// serves (Frames) are views of one core; an instance's view retains its
// working set within its own budget, and a page no view retains stays in
// the cache while the cache judges it worth its bytes (heat), whatever
// released it: an instance's eviction, a device's copy (DropPage), an
// instance's close. A card's staging reads a page out of the cache rather
// than the file, and a page a card read from the file is offered to it.
//
// Its pools are where cached pages live. The host pool is the only one
// built: a device's spare memory is a pool to come (a card's, read by its
// peers), and every figure here is per pool, the cache's total their sum.
//
// Admission and retention follow one quantity, a page's heat: its uses,
// counted where they already are (a token runs every text block once, a
// selection counts its experts), halved every half-life (Halve). With room
// every page offered stays; full, a page is admitted only over a colder
// one, which leaves. The coldest goes first, ties by the pager's order
// (EvictsBefore). Pages leave the cache only by its own policy: its size,
// heat, a resize. A pinned page the policy picked leaves at its unpin.
//
// The zero value is not ready: NewPageCache.
type PageCache struct {
	mu    sync.Mutex
	pools []*CachePool
	cores []*frameCore
	// tick is the cache's own use order, for EvictsBefore's ties.
	tick uint64
	// kick wakes the settler, which evicts what an admission over a colder
	// page or a shrink left over the size, never on the caller's path.
	kick       chan struct{}
	quit, done chan struct{}
	running    bool
	// readAhead says a grow reads the hottest pages held nowhere
	// (ReadAhead), reading that one runs, and elsewhere whether a device
	// holds a page (SetElsewhere).
	readAhead, reading bool
	elsewhere          func(f *File, p int) bool
	st                 CacheStats
	// cold is coldest's candidates among the expert pages.
	cold coldSet
	// links is SetLinkCosts', for Source.
	links LinkCosts
}

// Location is where a pool's memory is: the host's (Device ""), or a
// device's by its name.
type Location struct {
	Device string
}

// AutoSize is a pool's size when it takes whatever room its memory's
// ceiling leaves (CachePool.SetCeiling).
const AutoSize = ^uint64(0)

// CachePool is one place cached pages live. Its effective size, the most
// it holds, is its size under what its memory's ceiling leaves past the
// instances' working sets and the device's own reservation: the cache
// gives way to them first.
type CachePool struct {
	Loc Location
	// size is what was asked: bytes, AutoSize, or 0 for none. ceiling is
	// the memory there is for weights here, 0 unknown; reserved is what the
	// device holds of it apart from the frames (a card's staging).
	size, ceiling, reserved uint64
	// held is the bytes the pool retains that no instance retains, leaving
	// those of it marked to go at their unpin.
	held, leaving uint64
}

// CacheStats is what the cache has done.
type CacheStats struct {
	// Hits and HitBytes are pages taken out of the cache rather than read:
	// an instance's page-in and a device's copy. Misses and MissBytes are
	// page reads from the files the cache serves now, by any frames over
	// them (a card's staging among them), since the cache took each file.
	Hits, HitBytes, Misses, MissBytes int64
	// Admitted counts pages the cache took in, Over those taken over a
	// colder page, Refused those it would not, Evicted those its policy let
	// go, Resized those of them a resize or a yield let go.
	Admitted, Over, Refused, Evicted, Resized int64
	// RereadBytes is file bytes read for a page the process read before.
	RereadBytes int64
	// DroppedWithRoom counts pages that left host memory while the cache
	// had room for them: 0 by construction.
	DroppedWithRoom int64
	// ReadAhead and ReadAheadBytes are the pages read ahead of a demand, into
	// room the cache gained: the file's reads less these are the demanded.
	ReadAhead, ReadAheadBytes int64
	// ReadAheadElsewhere counts the pages a read ahead passed over because a
	// device holds them (SetElsewhere). It is what says the guard is live:
	// with no hook installed it stays 0 while ReadAhead spends host bytes on
	// pages the cards already hold, and the two readings are otherwise the
	// same number.
	ReadAheadElsewhere int64
	// ColdScans counts the scans of every expert page the cache held for
	// its coldest (coldSet): one a coldK of them let go, not one a choice.
	ColdScans int64
}

// PoolStats is one pool's figures: its asked size (AutoSize for auto), its
// effective size, what it holds, what of that is locked, and its memory's
// ceiling, the instances' working sets and the device's reservation.
type PoolStats struct {
	Loc                                                         Location
	Size, Effective, Held, Locked, Ceiling, Instances, Reserved uint64
}

// NewPageCache is a cache of size bytes in the host's memory (AutoSize, or
// 0 for none), holding nothing yet.
func NewPageCache(size uint64) *PageCache {
	return &PageCache{pools: []*CachePool{{Loc: Location{}, size: size}}, kick: make(chan struct{}, 1)}
}

// host is the host pool. Every cached page lives there today.
func (c *PageCache) host() *CachePool { return c.pools[0] }

// SetSize is the host pool's size from here: bytes, AutoSize or 0. A
// smaller size evicts down to it now (pinned pages at their unpin), the
// memory going back as each page goes; a larger one only raises the cap.
func (c *PageCache) SetSize(bytes uint64) {
	c.mu.Lock()
	c.host().size = bytes
	ra := c.readAhead
	c.mu.Unlock()
	c.Settle()
	if ra {
		c.readAheadNow()
	}
}

// Size is the host pool's asked size.
func (c *PageCache) Size() uint64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.host().size
}

// SetCeiling is the memory there is for weights on the host, and reserved
// what devices hold of it apart from the frames (their staging): the pool
// gives way to the instances' working sets and to reserved below it. 0 is
// an unknown ceiling, under which an auto size holds nothing.
func (c *PageCache) SetCeiling(ceiling, reserved uint64) {
	c.mu.Lock()
	p := c.host()
	p.ceiling, p.reserved = ceiling, reserved
	c.mu.Unlock()
	c.Settle()
	c.readAheadNow()
}

// SetReadAhead says whether room the cache gains is filled with the
// hottest pages held nowhere, read behind the demanded ones.
func (c *PageCache) SetReadAhead(on bool) {
	c.mu.Lock()
	c.readAhead = on
	c.mu.Unlock()
}

// Stats is the cache's counts, and Pools each pool's figures.
func (c *PageCache) Stats() CacheStats {
	c.mu.Lock()
	st := c.st
	st.ColdScans = c.cold.scans
	for _, k := range c.cores {
		st.Misses += k.file.PageReads() - k.reads0
		st.MissBytes += int64(k.file.PagedBytes()) - k.paged0
		st.RereadBytes += k.file.ReadAgainBytes() - k.again0
	}
	c.mu.Unlock()
	return st
}

func (c *PageCache) Pools() []PoolStats {
	c.mu.Lock()
	inst := c.instances()
	ps := make([]PoolStats, len(c.pools))
	for i, p := range c.pools {
		ps[i] = PoolStats{Loc: p.Loc, Size: p.size, Effective: p.limit(inst), Held: p.held, Ceiling: p.ceiling,
			Instances: inst, Reserved: p.reserved}
	}
	cores := append([]*frameCore(nil), c.cores...)
	c.mu.Unlock()
	for _, k := range cores {
		ps[0].Locked += k.cacheLocked()
	}
	return ps
}

// Held is what the cache holds now, every pool's.
func (c *PageCache) Held() uint64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	var n uint64
	for _, p := range c.pools {
		n += p.held
	}
	return n
}

// limit is the pool's effective size with inst bytes in the instances'
// working sets. Callers hold c.mu.
func (p *CachePool) limit(inst uint64) uint64 {
	if p.size == 0 {
		return 0
	}
	room := uint64(0)
	if p.ceiling > 0 {
		room = sat64(p.ceiling, inst+p.reserved)
	}
	switch {
	case p.size == AutoSize:
		return room
	case p.ceiling == 0:
		return p.size
	}
	return min(p.size, room)
}

func sat64(a, b uint64) uint64 {
	if a > b {
		return a - b
	}
	return 0
}

// instances is the bytes every instance's view retains, every file's.
// Callers hold c.mu.
// HostFigures is the host pool's held bytes and the instances' working
// sets, as Pools reports them, without allocating.
func (c *PageCache) HostFigures() (held, instances uint64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.host().held, c.instances()
}

func (c *PageCache) instances() uint64 {
	var n uint64
	for _, k := range c.cores {
		n += k.instHeld.Load()
	}
	return n
}

// Frames is the cache's view of f's frames: made by mk the first time f is
// asked for (or after the last were let go), their pages this cache's to
// keep. An instance pages through a view of its own (Frames.View); the
// cache's view retains only what no instance does.
func (c *PageCache) Frames(f *File, mk func(...FramesOption) (*Frames, error)) (*Frames, error) {
	c.mu.Lock()
	for _, k := range c.cores {
		if k.file == f && !k.closing {
			cv := k.cacheView
			c.mu.Unlock()
			return cv, nil
		}
	}
	c.mu.Unlock()
	fr, err := mk(cacheView())
	if err != nil {
		return nil, err
	}
	k := fr.frameCore
	k.mu.Lock()
	k.cache, k.cacheView = c, fr
	k.heat = make([]atomic.Uint32, len(fr.pages))
	k.class = make([]uint8, len(fr.pages))
	nb := int(f.H.NBlocks)
	for i := range k.class {
		if i >= nb {
			k.class[i] = classExpert
		}
	}
	k.mu.Unlock()
	c.mu.Lock()
	// Another caller may have made the frames meanwhile: the first wins.
	for _, o := range c.cores {
		if o.file == f && !o.closing {
			cv := o.cacheView
			c.mu.Unlock()
			fr.Close()
			return cv, nil
		}
	}
	k.reads0, k.paged0, k.again0 = f.PageReads(), int64(f.PagedBytes()), f.ReadAgainBytes()
	k.inCache = make([]bool, len(fr.pages))
	k.cSize = make([]uint64, len(fr.pages))
	k.cUsed = make([]uint64, len(fr.pages))
	k.cLeaving = make([]bool, len(fr.pages))
	c.cores = append(c.cores, k)
	if !c.running {
		c.running = true
		c.quit, c.done = make(chan struct{}), make(chan struct{})
		go c.settler(c.quit, c.done)
	}
	c.mu.Unlock()
	f.onClose(func() { c.forget(k) })
	return fr, nil
}

// forget closes core k and lets go of everything it held: its file is
// closing.
func (c *PageCache) forget(k *frameCore) {
	c.mu.Lock()
	k.closing = true
	c.mu.Unlock()
	k.ahead.Wait()
	k.cacheView.Close()
	c.mu.Lock()
	defer c.mu.Unlock()
	c.drop(k)
}

// drop removes core k, closed, from the cache. Callers hold c.mu.
func (c *PageCache) drop(k *frameCore) {
	for i, o := range c.cores {
		if o == k {
			c.cores = append(c.cores[:i], c.cores[i+1:]...)
			c.cold.ok = false
			c.st.Misses += k.file.PageReads() - k.reads0
			c.st.MissBytes += int64(k.file.PagedBytes()) - k.paged0
			c.st.RereadBytes += k.file.ReadAgainBytes() - k.again0
			break
		}
	}
	p := c.host()
	for i, in := range k.inCache {
		if in {
			n := k.cSize[i]
			p.held = sat64(p.held, n)
			if k.cLeaving[i] {
				p.leaving = sat64(p.leaving, n)
			}
			k.inCache[i], k.cLeaving[i] = false, false
		}
	}
	if len(c.cores) == 0 && c.running {
		c.running = false
		close(c.quit)
	}
}

// Close stops the cache's settler. Every file it serves is closed first.
func (c *PageCache) Close() {
	c.mu.Lock()
	running, done := c.running, c.done
	if running {
		c.running = false
		close(c.quit)
	}
	c.mu.Unlock()
	if running {
		<-done
	}
}

func (c *PageCache) settler(quit, done chan struct{}) {
	defer close(done)
	for {
		select {
		case <-quit:
			return
		case <-c.kick:
			c.Settle()
		}
	}
}

// wake has the settler run. Callers may hold any lock: it does not block.
func (c *PageCache) wake() {
	select {
	case c.kick <- struct{}{}:
	default:
	}
}

// Page classes, for heat: a block page every token runs is used once a
// token, one whose block runs only for rows a request brings (MarkOwnUses)
// once each time it runs, a prediction block's once a draft step, and an
// expert page once each selection of it.
const (
	classText uint8 = iota
	classOwn
	classPredict
	classExpert
)

// heatOf is page i's heat in uses. Callers hold nothing: the counts are
// atomic.
func (k *frameCore) heatOf(i int) uint64 {
	if k.heat == nil {
		return 0
	}
	switch k.class[i] {
	case classExpert:
		return uint64(k.heat[i].Load())
	case classOwn:
		return uint64(k.heat[i].Load())
	case classPredict:
		return k.uses[2].Load()
	}
	return k.uses[0].Load()
}

// Tokens counts n tokens run over these frames' model: a use of every text
// block page, since a token runs every one of them. Drafts counts n draft
// steps the same way over the prediction block pages. UsePage counts one
// use of a single page, and UseExperts a selection of expert pages first+x
// for each x in sel. All are an atomic add; none allocates.
func (f *Frames) Tokens(n int) { f.addUses(0, n) }
func (f *Frames) Drafts(n int) { f.addUses(2, n) }

// UsePage counts one use of page p, n of them. A class whose pages are all
// used together counts per class, which a token's every block is; a page
// whose block runs only for rows a request brings is not such a class -- a
// model states several inputs, each reaching its own blocks -- so its pages
// count one by one. A class counter there would heat the blocks every input's rows cross
// whenever any one of them ran.
func (f *Frames) UsePage(p int, n uint32) {
	if f == nil || f.heat == nil || n == 0 || p < 0 || p >= len(f.heat) || f.class[p] != classOwn {
		return
	}
	f.heat[p].Add(n)
}

func (f *Frames) addUses(k, n int) {
	if f != nil && f.heat != nil && n > 0 {
		f.uses[k].Add(uint64(n))
	}
}

// UseExpert counts one selection of expert page p, UseExpertN n of them.
func (f *Frames) UseExpert(p int) { f.UseExpertN(p, 1) }

func (f *Frames) UseExpertN(p int, n uint32) {
	if f == nil || f.heat == nil || p < 0 || p >= len(f.heat) || n == 0 {
		return
	}
	if h := &f.heat[p]; h.Load() < ^uint32(0)-n {
		h.Add(n)
	}
}

// MarkOwnUses says pages [lo, hi) are read by blocks no token runs, only the
// rows a request brings: each counts its own uses (UsePage).
func (f *Frames) MarkOwnUses(lo, hi int) {
	if f == nil || f.class == nil {
		return
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	for p := max(lo, 0); p < min(hi, len(f.class)); p++ {
		if f.class[p] == classText {
			f.class[p] = classOwn
		}
	}
}

// MarkPredicting says pages [lo, hi) are prediction blocks, used once a
// draft step rather than once a token.
func (f *Frames) MarkPredicting(lo, hi int) {
	if f == nil || f.class == nil {
		return
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	for p := max(lo, 0); p < min(hi, len(f.class)); p++ {
		if f.class[p] == classText {
			f.class[p] = classPredict
		}
	}
}

// Heat is page p's heat, in uses since the last halvings.
func (f *Frames) Heat(p int) uint64 {
	if f == nil || p < 0 || p >= len(f.pages) {
		return 0
	}
	return f.heatOf(p)
}

// Halve halves every page's heat, every file's: once a half-life of wall
// time, so heat stays a rate and an idle model's pages cool while an active
// one's stay hot.
func (c *PageCache) Halve() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.cold.ok = false
	for _, k := range c.cores {
		for i := range k.uses {
			halve64(&k.uses[i])
		}
		for i := range k.heat {
			h := &k.heat[i]
			for {
				v := h.Load()
				if v == 0 || h.CompareAndSwap(v, v/2) {
					break
				}
			}
		}
	}
}

func halve64(u *atomic.Uint64) {
	for {
		v := u.Load()
		if v == 0 || u.CompareAndSwap(v, v/2) {
			return
		}
	}
}

// coldest is the page the cache lets go first: the lowest heat, ties by
// EvictsBefore over the cache's own use order; skip is a page not to pick.
// ok is false when the cache holds nothing it may pick. Callers hold c.mu.
func (c *PageCache) coldest(skipK *frameCore, skipI int) (k *frameCore, i int, heat uint64, ok bool) {
	var best Evictable
	// Block pages, a model's few, read every time: their order (Far) moves
	// forward as they are used.
	for _, o := range c.cores {
		for p := range min(o.nBlockPages(), len(o.inCache)) {
			if !o.inCache[p] || o.cLeaving[p] || o == skipK && p == skipI {
				continue
			}
			h := o.heatOf(p)
			e := Evictable{ID: p, Far: int(o.cUsed[p])}
			if !ok || colder(h, e, heat, best) {
				k, i, heat, best, ok = o, p, h, e, true
			}
		}
	}
	if xk, xi, xh, xe, xok := c.cold.coldestExpert(c, skipK, skipI); xok && (!ok || colder(xh, xe, heat, best)) {
		k, i, heat, ok = xk, xi, xh, true
	}
	return k, i, heat, ok
}

// admits reports whether the cache takes page i of k, n bytes, that no
// instance retains: with room, always; full, only over a colder page,
// which the settler then lets go. Callers hold k.mu and not c.mu.
func (c *PageCache) admits(k *frameCore, i int, n uint64) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	p := c.host()
	lim := p.limit(c.instances())
	if n > lim {
		c.st.Refused++
		return false
	}
	if p.held-min(p.held, p.leaving)+n <= lim {
		return true
	}
	if _, _, h, ok := c.coldest(k, i); ok && k.heatOf(i) > h {
		c.st.Over++
		c.wake()
		return true
	}
	c.st.Refused++
	return false
}

// add records page i of k, n bytes, as the cache's. Callers hold k.mu.
func (c *PageCache) add(k *frameCore, i int, n uint64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if k.inCache == nil || k.inCache[i] {
		return
	}
	k.inCache[i] = true
	k.cSize[i] = n
	c.tick++
	k.cUsed[i] = c.tick
	if k.class[i] == classExpert {
		c.cold.added(k, i)
	}
	c.host().held += n
	c.st.Admitted++
	// Admitted over a colder page (admits): the settler lets it go now that
	// the bytes are on the books.
	if c.over() > 0 {
		c.wake()
	}
}

// remove records page i of k, n bytes, no longer the cache's; hit says an
// instance took it. Callers hold k.mu.
func (c *PageCache) remove(k *frameCore, i int, n uint64, hit bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if k.inCache == nil || !k.inCache[i] {
		return
	}
	p := c.host()
	k.inCache[i] = false
	n = k.cSize[i]
	p.held = sat64(p.held, n)
	if k.cLeaving[i] {
		k.cLeaving[i] = false
		p.leaving = sat64(p.leaving, n)
	}
	if hit {
		c.st.Hits++
		c.st.HitBytes += int64(n)
	}
}

// used moves page i of k to the front of the cache's use order, and counts
// a hit of n bytes copied out of it. Callers hold k.mu.
func (c *PageCache) used(k *frameCore, i int, n uint64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if k.inCache != nil && k.inCache[i] {
		c.tick++
		k.cUsed[i] = c.tick
		c.st.Hits++
		c.st.HitBytes += int64(n)
	}
}

// leavingNow reports page i of k marked to go at its unpin. Callers hold
// k.mu.
func (c *PageCache) leavingNow(k *frameCore, i int) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return k.cLeaving != nil && k.cLeaving[i]
}

// over is how far the host pool holds past its effective size, what it
// has marked to go left out. Callers hold c.mu.
func (c *PageCache) over() uint64 {
	p := c.host()
	return sat64(p.held-min(p.held, p.leaving), p.limit(c.instances()))
}

// Settle evicts the coldest pages until the cache is within its size: a
// pinned one is marked to go at its unpin. It runs on the settler after an
// admission over a colder page, and on the caller of a resize.
func (c *PageCache) Settle() {
	for {
		c.mu.Lock()
		if c.over() == 0 {
			c.mu.Unlock()
			return
		}
		k, i, _, ok := c.coldest(nil, -1)
		c.mu.Unlock()
		if !ok {
			return
		}
		k.cacheView.letGo(i)
		c.idle(k)
	}
}

// letGo lets cached page i go by the cache's policy: at once, its frame's
// memory back to the system, or at its unpin where it is pinned. Callers
// hold nothing.
func (f *Frames) letGo(i int) {
	defer f.flushRecycled()
	f.mu.Lock()
	defer f.mu.Unlock()
	c := f.cache
	if c == nil || f.closed || f.pages[i] == nil || f.holders[i] != f.bit {
		// No longer the cache's alone: nothing to let go here. Take it off
		// the cache's books if they still had it, so Settle moves on.
		if c != nil && f.pages[i] == nil {
			c.remove(f.frameCore, i, f.cBytes(i), false)
		}
		return
	}
	if f.pinned(i) {
		c.mu.Lock()
		if !f.cLeaving[i] && f.inCache[i] {
			f.cLeaving[i] = true
			c.host().leaving += f.cSize[i]
		}
		c.mu.Unlock()
		return
	}
	f.evictCached(i, false)
}

// evictCached lets cached page i go: its frame to the free list for the
// caller's page-in (reuse), or its memory back to the system. Callers hold
// f.mu; f is the cache's view and page i is unpinned and the cache's alone.
func (f *Frames) evictCached(i int, reuse bool) {
	c := f.cache
	c.mu.Lock()
	c.st.Evicted++
	if !reuse {
		c.st.Resized++
	}
	c.mu.Unlock()
	b := f.pages[i]
	f.unspec(i)
	if f.recent == i {
		f.recent = -1
	}
	if reuse && !f.inExp(b) {
		f.putFree(uint64(cap(b)), b[:cap(b)])
		f.forget(i)
		return
	}
	f.forget(i)
	f.release(b)
}

// cBytes is page i's frame bytes, or its page size where it has no frame.
// Callers hold k.mu.
func (k *frameCore) cBytes(i int) uint64 {
	if b := k.pages[i]; b != nil {
		return uint64(cap(b))
	}
	_, n := k.file.pageAt(i)
	return n
}

// isCache reports f is its core's cache view.
func (f *Frames) isCache() bool { return f.cacheView == f }

// noteInst publishes the instances' retained bytes for the cache's
// arithmetic. Callers hold f.mu.
func (k *frameCore) noteInst() {
	if k.cacheView == nil {
		return
	}
	k.instHeld.Store(sat64(k.resident, k.cacheView.held))
}

// offerCache offers page i, which no instance view retains now, to the
// cache, and reports whether the cache keeps it. Callers hold f.mu.
func (f *Frames) offerCache(i int) bool {
	cv := f.cacheView
	if cv == nil || f.cache == nil || f.closed || f.pages[i] == nil {
		return false
	}
	if f.holders[i]&cv.bit != 0 {
		return true
	}
	n := uint64(cap(f.pages[i]))
	if !f.cache.admits(f.frameCore, i, n) {
		return false
	}
	f.holders[i] |= cv.bit
	cv.held += n
	cv.heldExpert(i)
	f.cache.add(f.frameCore, i, n)
	f.noteInst()
	return true
}

// yield makes room in the cache for size more bytes an instance pages in
// to f: cached pages of f's own file give their frames to the page-in, the
// coldest first; past those the settler takes other files'. Callers hold
// f.mu.
func (f *Frames) yield(size uint64) {
	c := f.cache
	if c == nil || f.isCache() {
		return
	}
	for {
		c.mu.Lock()
		p := c.host()
		lim := p.limit(c.instances() + size)
		over := p.held-min(p.held, p.leaving) > lim
		victim := -1
		var best Evictable
		var bestH uint64
		if over {
			for i, in := range f.inCache {
				if !in || f.cLeaving[i] || f.pinned(i) {
					continue
				}
				h := f.heatOf(i)
				e := Evictable{Expert: f.class[i] == classExpert, ID: i, Used: f.cUsed[i]}
				if !e.Expert {
					e.Used, e.Far = 0, int(f.cUsed[i])
				}
				if victim < 0 || h < bestH || h == bestH && EvictsBefore(e, best) {
					victim, bestH, best = i, h, e
				}
			}
		}
		// Another file's colder page goes first, on the settler: this
		// page-in takes a frame of its own file only where that is the
		// coldest the cache holds.
		if over && victim >= 0 {
			if _, _, h, ok := c.coldest(nil, -1); ok && h < bestH {
				victim = -1
			}
		}
		c.mu.Unlock()
		if !over {
			return
		}
		if victim < 0 {
			c.wake()
			return
		}
		f.evictCached(victim, true)
	}
}

// cacheLocked is the bytes of cached pages that are page-locked.
func (k *frameCore) cacheLocked() uint64 {
	k.mu.Lock()
	defer k.mu.Unlock()
	if k.lockSt == nil || k.cacheView == nil {
		return 0
	}
	var n uint64
	for i, st := range k.lockSt {
		if st == lockHeld && k.holders[i]&k.cacheView.bit != 0 && k.pages[i] != nil {
			n += uint64(cap(k.pages[i]))
		}
	}
	return n
}

// Cache is the cache these frames are a view of, nil for frames no cache
// serves; CacheView its view of them.
func (f *Frames) Cache() *PageCache  { return f.cache }
func (f *Frames) CacheView() *Frames { return f.cacheView }

// CacheHeld is the bytes of this file's pages the cache retains.
func (f *Frames) CacheHeld() uint64 {
	if f == nil || f.cacheView == nil {
		return 0
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.cacheView.held
}

// idle closes core k where no instance views it and the cache holds none
// of its pages: its frames and dense region go back as they did when the
// last instance let go before there was a cache.
func (c *PageCache) idle(k *frameCore) {
	if k.inUse() {
		return
	}
	c.mu.Lock()
	if k.closing {
		c.mu.Unlock()
		return
	}
	k.closing = true
	c.mu.Unlock()
	// Checked again with the core closing: a view made meanwhile keeps it.
	if k.inUse() {
		c.mu.Lock()
		k.closing = false
		c.mu.Unlock()
		return
	}
	k.ahead.Wait()
	k.cacheView.Close()
	c.mu.Lock()
	defer c.mu.Unlock()
	c.drop(k)
}

// inUse reports an instance views k or the cache holds a page of it.
func (k *frameCore) inUse() bool {
	k.mu.Lock()
	defer k.mu.Unlock()
	return !k.closed && (len(k.views) > 1 || k.cacheView.held > 0)
}

// SetElsewhere is how the cache asks whether a page is held on a device
// (read ahead skips it): nil, the default, holds none anywhere.
func (c *PageCache) SetElsewhere(fn func(f *File, p int) bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.elsewhere = fn
}

// HasElsewhere reports a residency hook installed. A read ahead with none
// reads the hottest pages held nowhere in HOST memory, which is a different
// measurement from the one this cache claims to make: the pages a card holds
// are the hottest there are.
func (c *PageCache) HasElsewhere() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.elsewhere != nil
}

// readAheadNow starts a read ahead into the room the cache has, where none
// runs.
func (c *PageCache) readAheadNow() {
	c.mu.Lock()
	if !c.readAhead || c.reading || !c.running {
		c.mu.Unlock()
		return
	}
	c.reading = true
	c.mu.Unlock()
	go func() {
		defer func() {
			c.mu.Lock()
			c.reading = false
			c.mu.Unlock()
		}()
		c.ReadAhead()
	}()
}

// ReadAhead reads into the cache's room the hottest pages held nowhere --
// not in host memory, not on a device (SetElsewhere) -- one at a time, each
// behind whatever demanded reads the file has queued, stopping at the first
// page the cache will not take: one with no uses, or full and not hotter
// than the coldest it holds. It returns the pages read.
func (c *PageCache) ReadAhead() int {
	c.mu.Lock()
	cores := append([]*frameCore(nil), c.cores...)
	elsewhere := c.elsewhere
	c.mu.Unlock()
	type cand struct {
		k    *frameCore
		p    int
		heat uint64
	}
	var cs []cand
	for _, k := range cores {
		k.mu.Lock()
		if !k.closed {
			for p := range k.pages {
				if h := k.heatOf(p); h > 0 && k.pages[p] == nil {
					cs = append(cs, cand{k, p, h})
				}
			}
		}
		k.mu.Unlock()
	}
	slices.SortFunc(cs, func(a, b cand) int { return cmp.Compare(b.heat, a.heat) })
	n := 0
	for _, x := range cs {
		if elsewhere != nil && elsewhere(x.k.file, x.p) {
			c.mu.Lock()
			c.st.ReadAheadElsewhere++
			c.mu.Unlock()
			continue
		}
		c.mu.Lock()
		on := c.readAhead && c.running && !x.k.closing
		if on {
			x.k.ahead.Add(1)
		}
		c.mu.Unlock()
		if !on {
			break
		}
		ok, err := x.k.cacheView.Admit(x.p)
		_, size := x.k.file.PageBounds(x.p)
		x.k.ahead.Done()
		if err != nil || !ok {
			break
		}
		c.mu.Lock()
		c.st.ReadAhead++
		c.st.ReadAheadBytes += int64(size)
		c.mu.Unlock()
		n++
	}
	return n
}

// HeatRange is the coldest heat the cache holds and the hottest of a page
// in no host memory, every file's.
func (c *PageCache) HeatRange() (coldestHeld, hottestOut uint64) {
	c.mu.Lock()
	if _, _, h, ok := c.coldest(nil, -1); ok {
		coldestHeld = h
	}
	cores := append([]*frameCore(nil), c.cores...)
	c.mu.Unlock()
	for _, k := range cores {
		k.mu.Lock()
		for p := range k.pages {
			if k.pages[p] == nil {
				hottestOut = max(hottestOut, k.heatOf(p))
			}
		}
		k.mu.Unlock()
	}
	return coldestHeld, hottestOut
}

// closer is a value that ends with the file it is kept with.
type closer interface{ Close() }

// Private is the value mk makes the first time it is asked for, kept with
// the file until it closes: a caller's per-file default (a page cache for
// an instance given none). A value with a Close method is closed with the
// file.
func (f *File) Private(mk func() any) any {
	f.closeMu.Lock()
	defer f.closeMu.Unlock()
	if f.private == nil {
		f.private = mk()
		if c, ok := f.private.(closer); ok {
			f.closers = append(f.closers, c.Close)
		}
	}
	return f.private
}

// Cores is how many files the cache serves now.
func (c *PageCache) Cores() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.cores)
}

// CopyPath is how a device's copy of a page is made.
type CopyPath uint8

const (
	// CopyRead reads the page from the file.
	CopyRead CopyPath = iota
	// CopyHost copies it out of host memory.
	CopyHost
	// CopyPeer copies it from another device's pool (a pool on a card, by
	// peer access; not built).
	CopyPeer
)

// PageSource is where a device's copy of a page comes from: the pool that
// holds it (From) and how it is copied.
type PageSource struct {
	From Location
	Copy CopyPath
}

// LinkCosts is the measured cost of moving bytes between two locations,
// in seconds a byte, kept by the hardware it was measured on; a pair it
// has no measure of reads 0.
type LinkCosts interface {
	Cost(from, to Location) float64
}

// SetLinkCosts is the costs Source ranks the pools holding a page by.
func (c *PageCache) SetLinkCosts(l LinkCosts) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.links = l
}

// Source is where page p of f comes from for a device at dst: of the
// pools holding it, the one whose link to dst costs least, else the file.
// The host pool is the only one built, and a page in host memory -- the
// cache's or an instance's -- is the host's.
func (c *PageCache) Source(f *File, p int, dst Location) PageSource {
	c.mu.Lock()
	var k *frameCore
	for _, o := range c.cores {
		if o.file == f && !o.closing {
			k = o
			break
		}
	}
	c.mu.Unlock()
	if k == nil || p < 0 {
		return PageSource{Copy: CopyRead}
	}
	k.mu.Lock()
	held := p < len(k.pages) && k.pages[p] != nil
	k.mu.Unlock()
	if !held {
		return PageSource{Copy: CopyRead}
	}
	return PageSource{From: Location{}, Copy: CopyHost}
}

// Retains reports whether this view retains page p.
func (f *Frames) Retains(p int) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return p >= 0 && p < len(f.pages) && f.retains(p)
}
