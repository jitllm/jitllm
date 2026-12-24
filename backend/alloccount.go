package backend

import "sync/atomic"

// AllocCounter is a device that counts what its Alloc'd buffers hold: added at
// Alloc, given back at the buffer's Free. An imported host buffer
// (HostImport) is not counted -- the device did not allocate it.
//
// Allocated is the bytes asked for, and Footprint what the card spends on
// them: a driver hands memory out in pages, so a buffer costs its size rounded
// up to the driver's granularity. The tier charges what it allocates for
// itself (the block scratches, the staging) by Allocated's difference across
// the build, and the rounding of every buffer by Footprint less Allocated,
// which on a model whose matrices are not page multiples is no small thing:
// a 2 GB model on CUDA spends 250 MB more than its buffers ask for.
//
// FootprintOf is what one n-byte buffer would cost the card, so a caller can
// price a buffer before asking for it.
//
// Idle is the part of Footprint that is free slots of the pieces small
// buffers are carved from: no buffer holds them, and the next buffer of
// their size takes one before a piece is made. A buffer freed into a piece
// another still holds gives its slot to Idle, not the card's free memory.
type AllocCounter interface {
	Allocated() uint64
	Footprint() uint64
	Idle() uint64
	FootprintOf(n int) uint64
	// Slack is the most buffers not yet made can spend beyond the sum of
	// their FootprintOf: the pieces small buffers are carved from cost more
	// than their first slot, a piece a slot class at most.
	Slack() uint64
}

// allocCount is the counter every backend embeds.
type allocCount struct{ n, foot, idle atomic.Int64 }

// Allocated implements AllocCounter.
func (a *allocCount) Allocated() uint64 { return nonNeg(a.n.Load()) }

// Footprint implements AllocCounter.
func (a *allocCount) Footprint() uint64 { return nonNeg(a.foot.Load()) }

// Idle implements AllocCounter.
func (a *allocCount) Idle() uint64 { return nonNeg(a.idle.Load()) }

func nonNeg(v int64) uint64 {
	if v > 0 {
		return uint64(v)
	}
	return 0
}

// Count is one owner's part of a device's count: the buffers allocated for
// it (CountedAlloc) and what they cost the card, each at its own footprint
// (FootprintOf), a small buffer at its slot. Where several owners spend one
// device, each reads what it allocated here, the device's count being
// every owner's.
type Count struct{ n, foot atomic.Int64 }

// Allocated is the bytes the owner's buffers asked for.
func (c *Count) Allocated() uint64 { return nonNeg(c.n.Load()) }

// Footprint is what the owner's buffers cost the card.
func (c *Count) Footprint() uint64 { return nonNeg(c.foot.Load()) }

// CountedAlloc is a device that counts a buffer for an owner beside its own
// count (AllocCounter), until the buffer's Free.
type CountedAlloc interface {
	AllocFor(n int, c *Count) (Buf, error)
}

// counted is one buffer's share of its device's count and of its owner's,
// given back once.
type counted struct {
	cnt           *allocCount
	n, foot       atomic.Int64
	own           *Count
	ownN, ownFoot atomic.Int64
}

// charge counts the buffer for owner o too, at foot.
func (c *counted) charge(o *Count, foot uint64) {
	if c == nil || o == nil {
		return
	}
	n := c.n.Load()
	c.own = o
	c.ownN.Store(n)
	c.ownFoot.Store(int64(foot))
	o.n.Add(n)
	o.foot.Add(int64(foot))
}

// take counts an n-byte buffer that costs the card foot bytes.
func (a *allocCount) take(n, foot int) *counted {
	a.n.Add(int64(n))
	a.foot.Add(int64(foot))
	c := &counted{cnt: a}
	c.n.Store(int64(n))
	c.foot.Store(int64(foot))
	return c
}

// give returns the buffer's bytes to the count; a second Free gives nothing.
func (c *counted) give() {
	if c == nil || c.cnt == nil {
		return
	}
	if n := c.n.Swap(0); n > 0 {
		c.cnt.n.Add(-n)
	}
	if f := c.foot.Swap(0); f > 0 {
		c.cnt.foot.Add(-f)
	}
	if c.own == nil {
		return
	}
	if n := c.ownN.Swap(0); n > 0 {
		c.own.n.Add(-n)
	}
	if f := c.ownFoot.Swap(0); f > 0 {
		c.own.foot.Add(-f)
	}
}

// roundUp rounds n up to a multiple of g.
func roundUp(n, g int) int { return (n + g - 1) / g * g }

// The drivers' granularity, measured by allocating 32 buffers of each size and
// reading the card's free memory either side:
//
//	           4 KiB   100 KiB   1 MiB   1 MiB+4 KiB   2 MiB+1   10.6 MiB
//	CUDA      64 KiB   128 KiB   1 MiB   2 MiB         4 MiB     12 MiB
//	Vulkan    64 KiB   128 KiB   1 MiB   1.06 MiB      2.06 MiB  10.63 MiB
//
// cuMemAlloc takes a large allocation in 2 MiB pages and a small one in 64
// KiB pieces; the Vulkan driver hands out 64 KiB pieces at every size.
const (
	smallPage = 64 << 10
	largePage = 2 << 20
)

// cudaFootprint is what an n-byte cuMemAlloc costs the card.
func cudaFootprint(n int) int {
	if n <= 1<<20 {
		return roundUp(n, smallPage)
	}
	return roundUp(n, largePage)
}

// vulkanFootprint is what an n-byte device allocation costs the card.
func vulkanFootprint(n int) int { return roundUp(n, smallPage) }

// FootprintOf implements AllocCounter.
func (c *cudaDev) FootprintOf(n int) uint64 {
	if n > 0 && n <= smallMax {
		return uint64(smallFootprint(n))
	}
	return uint64(cudaFootprint(n))
}

// Slack implements AllocCounter: a new piece a slot class.
func (c *cudaDev) Slack() uint64 { return smallClasses * smallPage }

// AllocFor implements CountedAlloc.
func (c *cudaDev) AllocFor(n int, o *Count) (Buf, error) {
	b, err := c.Alloc(n)
	if cb, ok := b.(*cudaBuf); ok {
		cb.acc.charge(o, c.FootprintOf(n))
	}
	return b, err
}

// FootprintOf implements AllocCounter.
func (v *vkDev) FootprintOf(n int) uint64 {
	if n > 0 && n <= smallMax {
		return uint64(smallFootprint(n))
	}
	return uint64(vulkanFootprint(n))
}

// Slack implements AllocCounter: a new piece a slot class.
func (v *vkDev) Slack() uint64 { return smallClasses * smallPage }

// AllocFor implements CountedAlloc.
func (v *vkDev) AllocFor(n int, o *Count) (Buf, error) {
	b, err := v.Alloc(n)
	if cb, ok := b.(*vkBuf); ok {
		cb.acc.charge(o, v.FootprintOf(n))
	}
	return b, err
}

// FootprintOf implements AllocCounter: counted as asked (see mtlDev.Alloc).
func (m *mtlDev) FootprintOf(n int) uint64 { return uint64(n) }

// Slack implements AllocCounter: every buffer is its own allocation.
func (m *mtlDev) Slack() uint64 { return 0 }

// AllocFor implements CountedAlloc.
func (m *mtlDev) AllocFor(n int, o *Count) (Buf, error) {
	b, err := m.Alloc(n)
	if cb, ok := b.(*mtlBuf); ok {
		cb.acc.charge(o, m.FootprintOf(n))
	}
	return b, err
}
