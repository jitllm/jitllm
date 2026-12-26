package main

import (
	"container/heap"
	"math"
)

// cache is an expert page space replayed against a routing trace: pages are
// block*nExpert+expert, each taking size(p) of the capacity. A call's pages
// (from begin to the next begin) are never evicted to make room for another
// page of the same call.
type cache interface {
	name() string
	begin(li int, call int64)
	has(p int32) bool
	// use marks resident p used; next is its next demand access (Belady).
	use(p int32, next int64, clock float64)
	// load makes p resident, evicting what the policy gives up.
	load(p int32, next int64, clock float64)
}

// space is what every policy shares: residency, the bytes held, the
// capacity, and the call each page was last part of.
type space struct {
	size     func(int32) int64
	capBytes int64
	used     int64
	in       []bool
	stamp    []int64
	call     int64
}

func newSpace(nPages int, capBytes int64, size func(int32) int64) space {
	return space{size: size, capBytes: capBytes, in: make([]bool, nPages), stamp: make([]int64, nPages)}
}

func (s *space) has(p int32) bool { return s.in[p] }

func (s *space) protected(p int32) bool { return s.stamp[p] == s.call }

// lru is a global least-recently-used space.
type lru struct {
	space
	prev, next []int32
	head, tail int32
}

func newLRU(n int, capBytes int64, size func(int32) int64) *lru {
	c := &lru{space: newSpace(n, capBytes, size), prev: make([]int32, n), next: make([]int32, n), head: -1, tail: -1}
	return c
}

func (c *lru) name() string             { return "lru" }
func (c *lru) begin(li int, call int64) { c.call = call }

func (c *lru) unlink(p int32) {
	if c.prev[p] >= 0 {
		c.next[c.prev[p]] = c.next[p]
	} else {
		c.head = c.next[p]
	}
	if c.next[p] >= 0 {
		c.prev[c.next[p]] = c.prev[p]
	} else {
		c.tail = c.prev[p]
	}
}

func (c *lru) pushBack(p int32) {
	c.prev[p], c.next[p] = c.tail, -1
	if c.tail >= 0 {
		c.next[c.tail] = p
	} else {
		c.head = p
	}
	c.tail = p
}

func (c *lru) use(p int32, next int64, clock float64) {
	c.stamp[p] = c.call
	c.unlink(p)
	c.pushBack(p)
}

func (c *lru) load(p int32, next int64, clock float64) {
	need := c.size(p)
	for v := c.head; c.used+need > c.capBytes && v >= 0; {
		nv := c.next[v]
		if !c.protected(v) {
			c.unlink(v)
			c.in[v] = false
			c.used -= c.size(v)
		}
		v = nv
	}
	c.in[p], c.stamp[p] = true, c.call
	c.used += need
	c.pushBack(p)
}

// engine mirrors expSpace.victim/take (engine/device/gpu/expspace.go): each
// block's pages a list in the order they were last used, a page's use
// counted in its block's own calls; the victim is a free slot, else among
// each block's least recently used page -- of the calling block's, one this
// call has not touched -- the one oldest in its block's calls, a tie going
// to the block the scan reaches furthest ahead (sched.NextUse from the
// block after the caller), then the lower id.
type engine struct {
	space
	nExpert      int
	nBlocks      int
	calls        []uint64
	usedAt       []uint64
	prev, next   []int32
	heads, tails []int32
	cur          int
	slotIDs      bool
}

func newEngine(n, nExpert, nBlocks int, capBytes int64, size func(int32) int64) *engine {
	c := &engine{space: newSpace(n, capBytes, size), nExpert: nExpert, nBlocks: nBlocks,
		calls: make([]uint64, nBlocks), usedAt: make([]uint64, n), prev: make([]int32, n), next: make([]int32, n),
		heads: make([]int32, nBlocks), tails: make([]int32, nBlocks)}
	for i := range c.heads {
		c.heads[i], c.tails[i] = -1, -1
	}
	return c
}

func (c *engine) name() string { return "engine" }

func (c *engine) begin(li int, call int64) {
	c.call, c.cur = call, li
	c.calls[li]++
}

func (c *engine) blockOf(p int32) int { return int(p) / c.nExpert }

func (c *engine) unlink(p int32) {
	b := c.blockOf(p)
	if c.prev[p] >= 0 {
		c.next[c.prev[p]] = c.next[p]
	} else {
		c.heads[b] = c.next[p]
	}
	if c.next[p] >= 0 {
		c.prev[c.next[p]] = c.prev[p]
	} else {
		c.tails[b] = c.prev[p]
	}
}

func (c *engine) pushBack(p int32) {
	b := c.blockOf(p)
	c.prev[p], c.next[p] = c.tails[b], -1
	if c.tails[b] >= 0 {
		c.next[c.tails[b]] = p
	} else {
		c.heads[b] = p
	}
	c.tails[b] = p
}

func (c *engine) use(p int32, next int64, clock float64) {
	c.stamp[p] = c.call
	c.usedAt[p] = c.calls[c.blockOf(p)]
	c.unlink(p)
	c.pushBack(p)
}

// nextUse is sched.NextUse(li, cur, 0, n).
func nextUse(li, cur, n int) int {
	d := (li - cur) % n
	if d < 0 {
		d += n
	}
	return d
}

func (c *engine) victim() int32 {
	v := int32(-1)
	var bestAge uint64
	bestFar := -1
	for b := range c.nBlocks {
		s := c.heads[b]
		if s < 0 || b == c.cur && c.usedAt[s] == c.calls[b] || c.protected(s) {
			continue
		}
		age := c.calls[b] - c.usedAt[s]
		far := nextUse(b, c.cur+1, c.nBlocks)
		switch {
		case v < 0, age > bestAge, age == bestAge && far > bestFar, age == bestAge && far == bestFar && s < v:
			v, bestAge, bestFar = s, age, far
		}
	}
	return v
}

func (c *engine) load(p int32, next int64, clock float64) {
	need := c.size(p)
	for c.used+need > c.capBytes {
		v := c.victim()
		if v < 0 {
			break
		}
		c.unlink(v)
		c.in[v] = false
		c.used -= c.size(v)
	}
	c.in[p], c.stamp[p] = true, c.call
	c.usedAt[p] = c.calls[c.blockOf(p)]
	c.used += need
	c.pushBack(p)
}

// keyed is a heap of resident pages by key, the smallest first.
type keyed struct {
	pages []int32
	at    []int32
	key   []float64
}

func (h *keyed) Len() int           { return len(h.pages) }
func (h *keyed) Less(i, j int) bool { return h.key[h.pages[i]] < h.key[h.pages[j]] }
func (h *keyed) Swap(i, j int) {
	h.pages[i], h.pages[j] = h.pages[j], h.pages[i]
	h.at[h.pages[i]], h.at[h.pages[j]] = int32(i), int32(j)
}
func (h *keyed) Push(x any) {
	p := x.(int32)
	h.at[p] = int32(len(h.pages))
	h.pages = append(h.pages, p)
}
func (h *keyed) Pop() any {
	p := h.pages[len(h.pages)-1]
	h.pages = h.pages[:len(h.pages)-1]
	h.at[p] = -1
	return p
}

// scored evicts the resident page of least key: decayed frequency (lfu,
// key = sum of 2^(t/half) over its uses, so a uniform decay never reorders
// it) or Belady's farthest next use (key = -next).
type scored struct {
	space
	h      keyed
	half   float64
	belady bool
	label  string
	stash  []int32
	// scan, decode, loading and tick are the scan-resistant orders' state.
	scan    scanMode
	decode  bool
	loading bool
	tick    float64
}

func newScan(n int, capBytes int64, size func(int32) int64, label string, mode scanMode) *scored {
	c := newScored(n, capBytes, size, label, 0, false)
	c.scan = mode
	return c
}

func newScored(n int, capBytes int64, size func(int32) int64, label string, half float64, belady bool) *scored {
	c := &scored{space: newSpace(n, capBytes, size), half: half, belady: belady, label: label}
	c.h.at, c.h.key = make([]int32, n), make([]float64, n)
	for i := range c.h.at {
		c.h.at[i] = -1
	}
	return c
}

func (c *scored) name() string             { return c.label }
func (c *scored) begin(li int, call int64) { c.call = call }

// scanMode is how a scored space orders pages when it is not counting: slru
// keeps a page on probation until it is touched again, then protected,
// each list oldest first, and a probation page goes before any protected
// one; promoteOnDecode lets only a decode step's touch promote, so a
// prompt's sweep of every block's experts, which touches a page more than
// once, protects nothing.
type scanMode int

const (
	scanOff scanMode = iota
	scanSLRU
	scanSLRUDecode
)

// phaser is a cache that is told whether the events that follow are a decode
// step's.
type phaser interface{ setPhase(bool) }

// setPhase says whether the events that follow are a decode step's.
func (c *scored) setPhase(decode bool) { c.decode = decode }

const protectedKey = 1e15

func (c *scored) bump(p int32, next int64, clock float64) {
	if c.scan != scanOff {
		c.tick++
		switch {
		case c.loading:
			c.h.key[p] = c.tick
		case c.scan == scanSLRU || c.decode:
			c.h.key[p] = protectedKey + c.tick
		default:
			// A prompt's touch of a page already held moves it along its
			// own list.
			if c.h.key[p] >= protectedKey {
				c.h.key[p] = protectedKey + c.tick
			} else {
				c.h.key[p] = c.tick
			}
		}
		return
	}
	if c.belady {
		c.h.key[p] = -float64(next)
		return
	}
	if math.IsInf(c.half, 1) {
		c.h.key[p]++
		return
	}
	c.h.key[p] += math.Exp2(clock / c.half)
}

func (c *scored) use(p int32, next int64, clock float64) {
	c.stamp[p] = c.call
	c.bump(p, next, clock)
	heap.Fix(&c.h, int(c.h.at[p]))
}

func (c *scored) load(p int32, next int64, clock float64) {
	need := c.size(p)
	c.stash = c.stash[:0]
	for c.used+need > c.capBytes && c.h.Len() > 0 {
		v := heap.Pop(&c.h).(int32)
		if c.protected(v) {
			c.stash = append(c.stash, v)
			continue
		}
		c.in[v] = false
		c.used -= c.size(v)
		if !c.belady {
			c.h.key[v] = 0
		}
	}
	for _, v := range c.stash {
		heap.Push(&c.h, v)
	}
	c.in[p], c.stamp[p] = true, c.call
	c.used += need
	if c.belady {
		c.h.key[p] = 0
	}
	c.loading = true
	c.bump(p, next, clock)
	c.loading = false
	heap.Push(&c.h, p)
}

// static holds a fixed set of pages and keeps nothing else: a miss is
// streamed through and given up.
type static struct {
	in    []bool
	label string
}

func (c *static) name() string                            { return c.label }
func (c *static) begin(li int, call int64)                {}
func (c *static) has(p int32) bool                        { return c.in[p] }
func (c *static) use(p int32, next int64, clock float64)  {}
func (c *static) load(p int32, next int64, clock float64) {}
