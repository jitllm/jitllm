package gpu

import (
	"testing"
	"time"
)

// TestATierTellsItsRoomAndGrowsPastItsOpening: a tier given a notice
// (WithRoomNotify) says so at each free -- a device's refund, its pool's --
// and at a raise, a burst of frees one notice in the channel's slot. Grow
// raises a device and its pool past the budget it opened with; a floor's
// squeeze takes its shortfall from the grown budget, and the floor watch,
// with the memory back, raises no budget past the opening one: what grows it
// again is the server's windowed reading, and a growth after a squeeze
// raises the pool from its opening limit. Shrink lowers the budget, and the
// pool no lower than its opening limit.
//
// VIOLATION SIGNATURE. A tier without the notice ("violation-unnoticed")
// moves its room report and tells nothing.
func TestATierTellsItsRoomAndGrowsPastItsOpening(t *testing.T) {
	const opened, floor, grow = 4 << 30, 2 << 30, 3 << 30
	for _, mode := range []string{"noticed", "violation-unnoticed"} {
		t.Run(mode, func(t *testing.T) {
			fd := &fakeDev{free: 10 << 30, total: 16 << 30}
			ch := make(chan struct{}, 1)
			o := []Option{WithDeviceTune(TuneOff), WithoutKeepFreeWatch()}
			if mode == "noticed" {
				o = append(o, WithRoomNotify(ch))
			}
			g, err := New([]Slot{{Dev: fd, Bytes: opened, Floor: floor, Pool: NewPool("card", opened)}}, o...)
			if err != nil {
				t.Fatal(err)
			}
			defer g.Close()
			heard := func() bool {
				select {
				case <-ch:
					return true
				default:
					return false
				}
			}
			heard()
			d := g.devs[0]
			d.mu.Lock()
			d.used = 1 << 30
			d.pool.take(1 << 30)
			gen := g.RoomGen()
			for range 10 {
				d.refund(64 << 20)
			}
			d.mu.Unlock()
			got := heard()
			if g.RoomGen() == gen {
				t.Fatalf("ten refunds and the room report did not move")
			}
			if mode != "noticed" {
				if got {
					t.Fatalf("a tier given no notice told one")
				}
				t.Logf("unnoticed: the room report moved %d and nothing was told", g.RoomGen()-gen)
				return
			}
			if !got || heard() {
				t.Fatalf("ten refunds: told %v, then again %v; want one notice in the slot", got, heard())
			}

			if lim := g.Grow(0, grow); lim != opened+grow {
				t.Fatalf("grown by %d from %d: budget %d", uint64(grow), uint64(opened), lim)
			}
			r := g.Rooms()[0]
			if !heard() || r.Limit != opened+grow || r.PoolLimit != opened+grow || r.Opened != opened || !r.OK || r.Free != fd.free {
				t.Fatalf("after the growth: %+v, a notice %v", r, heard())
			}
			setWatched(g.devs, true)
			var since time.Time
			d.mu.Lock()
			d.used = opened + grow
			d.mu.Unlock()
			fd.free = floor - 1<<30
			g.keepFloor(d, &since, time.Now())
			squeezed := g.Budgets()[0].Limit
			if squeezed >= opened+grow || g.Stats().KeepFreeShrinks != 1 {
				t.Fatalf("under the floor the grown budget is %d (%d shrink(s))", squeezed, g.Stats().KeepFreeShrinks)
			}
			d.mu.Lock()
			d.used = d.limit
			d.mu.Unlock()
			fd.free = 12 << 30
			g.keepFloor(d, &since, time.Now())
			if b := g.Budgets()[0]; b.Limit != squeezed || g.Stats().KeepFreeGrows != 0 {
				t.Fatalf("the memory back: budget %d after %d raise(s), want the %d the squeeze left: the floor watch raises no budget past the %d it opened with",
					b.Limit, g.Stats().KeepFreeGrows, squeezed, uint64(opened))
			}
			if b := g.Budgets()[0]; b.PoolLimit >= opened {
				t.Fatalf("the squeeze left the pool at %d: the gate cannot see a growth from a squeezed pool", b.PoolLimit)
			}
			g.Grow(0, 1<<30)
			if b := g.Budgets()[0]; b.Limit != squeezed+1<<30 || b.PoolLimit != opened+1<<30 {
				t.Fatalf("grown by 1 GiB after the squeeze: budget %d, pool %d; want %d and the pool from its %d opening",
					b.Limit, b.PoolLimit, squeezed+1<<30, uint64(opened))
			}
			d.mu.Lock()
			d.used = opened
			d.mu.Unlock()
			g.Shrink(0, 1<<30)
			if b := g.Budgets()[0]; b.Limit != 1<<30 || !g.Squeezed() || b.PoolLimit != opened {
				t.Fatalf("shrunk to 1 GiB holding %d: budget %d, pool %d, squeezed %v; want the pool at its %d opening",
					uint64(opened), b.Limit, b.PoolLimit, g.Squeezed(), uint64(opened))
			}
		})
	}
}

// threadBoundDev is a fake whose free memory can also be read on a locked
// thread (backend.FreeReader), counting those reads.
type threadBoundDev struct {
	*fakeDev
	bound int
}

func (d *threadBoundDev) FreeMem() (free, total uint64, err error) {
	d.bound++
	return d.Mem()
}

// TestRoomsLeaveTheThreadsContext: Rooms runs on any goroutine -- the
// server's memory watch, its policy, a step -- so it reads Mem, which hands
// the calling thread back the context it found, and never FreeReader's read,
// which may leave the device's context current on a thread that outlives the
// device.
//
// VIOLATION SIGNATURE. Rooms reading FreeMem fails here; on a CUDA card the
// context it left current on a runtime thread faulted the next context swap
// there once its tier closed (the server package, SIGSEGV in cuda
// Device.Bind under a compile).
func TestRoomsLeaveTheThreadsContext(t *testing.T) {
	fd := &threadBoundDev{fakeDev: &fakeDev{free: 10 << 30, total: 16 << 30}}
	g, err := New([]Slot{{Dev: fd, Bytes: 4 << 30}}, WithDeviceTune(TuneOff), WithoutKeepFreeWatch())
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	reads := fd.memReads
	r := g.Rooms()[0]
	if fd.bound != 0 || fd.memReads == reads || !r.OK || r.Free != fd.free {
		t.Fatalf("Rooms read %d thread-bound and %d Mem; room %+v: want Mem alone", fd.bound, fd.memReads-reads, r)
	}
}
