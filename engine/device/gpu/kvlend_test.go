package gpu

import (
	"errors"
	"testing"
)

// TestHistoryGrowsIntoTheHeadroom: a budget read from the device's free
// memory holds back a headroom (budgetFor), and history that outgrows the
// budget takes it where the device, read at the growth, still has
// minHeadroom free past it -- rather than going to host memory and streaming
// back every call. The arms: with the headroom lent the pages are taken and
// the lend counted; with none lent (a figure the caller asked for, and main's
// tier) the same pages are refused; with the device's free memory too low
// the lend is refused; the lend goes back as the history does; and a budget
// the caller sets lends nothing past it.
func TestHistoryGrowsIntoTheHeadroom(t *testing.T) {
	const (
		budget = 1 << 20
		lend   = 1 << 20
		pages  = 160 // 1.25 MiB of 8 KiB pages: past the budget, inside the lend
	)
	type arm struct {
		name string
		lend uint64
		free uint64
		ok   bool
	}
	for _, a := range []arm{
		{"lent", lend, 4 << 30, true},
		{"none lent", 0, 4 << 30, false},
		{"the device has no room", lend, minHeadroom, false},
	} {
		t.Run(a.name, func(t *testing.T) {
			dev := &fakeDev{free: a.free, total: 16 << 30}
			g, err := New([]Slot{{Dev: dev, Bytes: budget, Lend: a.lend}}, WithDeviceTune(TuneOff))
			if err != nil {
				t.Fatal(err)
			}
			defer g.Close()
			d := g.devs[0]
			d.mu.Lock()
			defer d.mu.Unlock()
			kp := newKVPool(64, 0)
			if err := d.addKVLayer(kp, 0, kvGeom{kvRow: 16}, 1); err != nil {
				t.Fatal(err)
			}
			l := kp.layers[0]
			s := seqID{1, 0}
			err = d.allocPages(0, kp, l, s, pages)
			if !a.ok {
				if !errors.Is(err, ErrKVCapacity) {
					t.Fatalf("%d pages past a %d-byte budget, lend %d, %d free: %v, want ErrKVCapacity", pages, budget, a.lend, a.free, err)
				}
				if d.HeadroomLends != 0 || d.limit != budget || d.pool.Limit() != budget {
					t.Fatalf("a refused growth left %d lend(s), budget %d, pool %d", d.HeadroomLends, d.limit, d.pool.Limit())
				}
				return
			}
			if err != nil {
				t.Fatalf("%d pages past a %d-byte budget with %d lent: %v", pages, budget, a.lend, err)
			}
			if d.HeadroomLends == 0 || d.lent == 0 || d.limit != budget+d.lent || d.limit > budget+lend || d.used > d.limit {
				t.Fatalf("%d lend(s): %d lent, budget %d, %d used", d.HeadroomLends, d.lent, d.limit, d.used)
			}
			if d.pool.Limit() != d.limit {
				t.Fatalf("the pool's limit is %d, the device's %d", d.pool.Limit(), d.limit)
			}
			t.Logf("%d pages: %d used of a %d budget, %d of it lent in %d lend(s)", pages, d.used, d.limit, d.lent, d.HeadroomLends)
			// The history goes and the lend with it.
			l.releasePages(s)
			l.fence()
			if err := d.shrinkKVLayer(kp, l, 0); err != nil {
				t.Fatal(err)
			}
			if d.lent != 0 || d.limit != budget || d.pool.Limit() != budget {
				t.Fatalf("with the history gone: %d lent, budget %d, pool %d", d.lent, d.limit, d.pool.Limit())
			}
			// A budget the caller sets lends nothing past it.
			d.mu.Unlock()
			d.SetBudget(budget)
			d.mu.Lock()
			if err := d.allocPages(0, kp, l, seqID{2, 0}, pages); !errors.Is(err, ErrKVCapacity) {
				t.Fatalf("past a budget the caller set: %v, want ErrKVCapacity", err)
			}
		})
	}
}

// TestLendIsTheHeadroom: a budget read from free memory lends what it held
// back, and one the caller asked for lends nothing.
func TestLendIsTheHeadroom(t *testing.T) {
	d := &fakeDev{free: 15 << 30, total: 16 << 30}
	limit, _ := budgetFor(d, 0, "-vram", 0)
	if got := lendFor(d, 0, 0, limit); got != 15<<30-limit || got == 0 {
		t.Fatalf("a budget of %d from %d free lends %d", limit, d.free, got)
	}
	if got := lendFor(d, 4<<30, 0, 4<<30); got != 0 {
		t.Fatalf("a budget asked for lends %d", got)
	}
	floor := uint64(2 << 30)
	limit, _ = budgetFor(d, 20<<30, "-vram", floor)
	if got := lendFor(d, 20<<30, floor, limit); got != 15<<30-floor-limit {
		t.Fatalf("a floor's rule budget %d lends %d", limit, got)
	}
}

// TestAPromptsHistoryTakesTheHeadroomAhead: a prompt whose history passes
// the budget but not the headroom the device has free grows every layer once,
// ahead of its chunks (ExpectKV), the lend held until the last layer has
// grown. Given back after the first growth, the lend left the last layers no
// room: they grew chunk by chunk, each growth compacting the others (a
// 32k-token prompt on a 16 GB card: 256 growths, 13 through the host, 0.81
// of the rate the same prompt reads with its pools grown ahead). Lending
// nothing, the layers stop short of the prompt.
func TestAPromptsHistoryTakesTheHeadroomAhead(t *testing.T) {
	const p, pos, layers, short = 64, 64 * 40, 4, 4 * 3
	for _, lend := range []uint64{1 << 30, 0} {
		g, err := New([]Slot{{Dev: &fakeDev{free: 4 << 30, total: 16 << 30}, Bytes: 1 << 30, Lend: lend}}, WithDeviceTune(TuneOff))
		if err != nil {
			t.Fatal(err)
		}
		d := g.devs[0]
		d.mu.Lock()
		kp := newKVPool(p, 0)
		d.kvp, d.paged = kp, true
		for li := range layers {
			if err := d.addKVLayer(kp, li, kvGeom{kvRow: 16}, 2); err != nil {
				t.Fatal(err)
			}
		}
		pb := kp.pageBytes(kp.layers[0])
		var grown uint64
		for _, l := range kp.layers {
			grown += pb * uint64(pos/p-len(l.free))
		}
		d.limit = d.used + grown + pb*2 + d.scratch + d.reserved() + d.slack() - pb*short
		d.mu.Unlock()
		d.expectKV(pos)
		d.mu.Lock()
		for li, l := range kp.layers {
			if got := len(l.free) >= pos/p; got != (lend > 0) {
				t.Fatalf("lend %d: layer %d holds %d free page(s) of the %d-page prompt", lend, li, len(l.free), pos/p)
			}
		}
		// The last layer's few old pages may go through the host: the lend is
		// the growth, not a second pair beside it.
		if lend > 0 && (d.KVGrows != layers || d.KVHostCopies > 1 || d.lent == 0) {
			t.Fatalf("%d growth(s), %d through the host, over %d layers, %d lent", d.KVGrows, d.KVHostCopies, layers, d.lent)
		}
		t.Logf("lend %d: %d growth(s), %d lent, %d of %d free in layer 0", lend, d.KVGrows, d.lent, len(kp.layers[0].free), pos/p)
		d.mu.Unlock()
		g.Close()
	}
}
