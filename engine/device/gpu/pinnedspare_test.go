package gpu

import "testing"

type countPinner struct{ pins, unpins int }

func (c *countPinner) PinHost(n int) ([]byte, error) {
	c.pins++
	return make([]byte, n), nil
}

func (c *countPinner) UnpinHost([]byte) { c.unpins++ }

// TestClosedFramesLeaveTheirLockedPagesSpare: a buffer frames give back as
// they close stays locked for the next frames, which take it instead of
// locking another; one given back outside a close, and every spare at
// release, is unlocked.
func TestClosedFramesLeaveTheirLockedPagesSpare(t *testing.T) {
	hp := &countPinner{}
	var set pinnedSet
	p := pinnedFrames{hp, &set}
	a, _ := p.Map(4096)
	b, _ := p.Map(8192)
	p.Unmap(a)
	if hp.unpins != 1 || set.spareBytes() != 0 {
		t.Fatalf("a buffer given back outside a close: %d unpinned, %d bytes spare", hp.unpins, set.spareBytes())
	}
	set.park(true)
	p.Unmap(b)
	set.park(false)
	if hp.unpins != 1 || set.spareBytes() != 8192 || set.some() {
		t.Fatalf("a buffer given back by a close: %d unpinned, %d bytes spare, held %v", hp.unpins, set.spareBytes(), set.some())
	}
	c, _ := p.Map(8192)
	if hp.pins != 2 || &c[0] != &b[0] || !set.holds(c) || set.spareBytes() != 0 {
		t.Fatalf("the next frames locked %d buffers, reused the spare %v", hp.pins, &c[0] == &b[0])
	}
	if _, err := p.Map(4096); err != nil || hp.pins != 3 {
		t.Fatalf("a size no spare has locked %d buffers", hp.pins)
	}
	set.park(true)
	p.Unmap(c)
	set.park(false)
	set.release(hp)
	if hp.unpins != 2 || set.spareBytes() != 0 {
		t.Fatalf("release: %d unpinned, %d bytes spare", hp.unpins, set.spareBytes())
	}
}
