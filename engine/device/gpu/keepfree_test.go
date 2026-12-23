package gpu

import (
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/sched"
)

func TestParseKeepFree(t *testing.T) {
	b, pc := sched.Bytes, sched.Percent
	for _, tc := range []struct {
		in    string
		every sched.Mem
		named map[string]sched.Mem
	}{
		{"", sched.Mem{}, nil},
		{"2G", b(2 << 30), nil},
		{"0", sched.Mem{}, nil},
		{"0%", sched.Mem{}, nil},
		{"10%", pc(10), nil},
		{" 12.5 % ", pc(12.5), nil},
		{"cuda:0=2G,cpu=4G", sched.Mem{}, map[string]sched.Mem{"cuda:0": b(2 << 30), "cpu": b(4 << 30)}},
		{"cuda:0=10%,cpu=5%", sched.Mem{}, map[string]sched.Mem{"cuda:0": pc(10), "cpu": pc(5)}},
		{"1G, vulkan:1=3G", b(1 << 30), map[string]sched.Mem{"vulkan:1": b(3 << 30)}},
		{"10%, cuda:1=2G", pc(10), map[string]sched.Mem{"cuda:1": b(2 << 30)}},
		{"cuda=512M", sched.Mem{}, map[string]sched.Mem{"cuda:0": b(512 << 20)}},
	} {
		k, err := ParseKeepFree(tc.in)
		if err != nil {
			t.Errorf("%q: %v", tc.in, err)
			continue
		}
		if k.Every != tc.every || len(k.Named) != len(tc.named) {
			t.Errorf("%q: %+v, want every %v and %v", tc.in, k, tc.every, tc.named)
			continue
		}
		for n, v := range tc.named {
			if k.For(n) != v {
				t.Errorf("%q: %s keeps %v, want %v", tc.in, n, k.For(n), v)
			}
		}
	}
	if k, _ := ParseKeepFree("1G,cuda:0=3G"); k.Host() != b(1<<30) || k.For("cuda:1") != b(1<<30) || k.For("cuda:0") != b(3<<30) {
		t.Errorf("a bare figure is every unnamed device's: %+v", k)
	}
	if k, _ := ParseKeepFree("10%,cuda:0=2G"); k.String() != "10%,cuda:0=2.00G" {
		t.Errorf("10%%,cuda:0=2G prints %q", k.String())
	}
	for _, tc := range []struct{ in, want string }{
		{"cuda:0=", "needs a figure"},
		{"cpu=", "needs a figure"},
		{"2G,3G", "two figures"},
		{"2G,10%", "two figures"},
		{"cuda:0=1G,cuda:0=2G", "twice"},
		{"gpu=1G", "no one device"},
		{"all=1G", "no one device"},
		{"bogus:7=1G", "names no device"},
		{"=1G", "no one device"},
		{"cuda:0=lots", ""},
		{"100%", "leaves it nothing"},
		{"cpu=150%", "leaves it nothing"},
		{"-5%", "not a share"},
		{"%", "not a share"},
		{"NaN%", "not a share"},
		{"ten%", "not a share"},
	} {
		if _, err := ParseKeepFree(tc.in); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%q: %v, want a refusal naming %q", tc.in, err, tc.want)
		}
	}
}

func TestParseMem(t *testing.T) {
	for _, tc := range []struct {
		in   string
		want sched.Mem
	}{
		{"3G", sched.Bytes(3 << 30)},
		{"80%", sched.Percent(80)},
		{"12.5%", sched.Percent(12.5)},
		{"99.9%", sched.Percent(99.9)},
	} {
		if m, err := ParseMem(tc.in); err != nil || m != tc.want {
			t.Errorf("%q: %v %v, want %v", tc.in, m, err, tc.want)
		}
	}
	for _, tc := range []struct{ in, want string }{
		{"100%", "no headroom"},
		{"250%", "no headroom"},
		{"0%", "no memory at all"},
		{"-1%", "not a share"},
		{"x%", "not a share"},
		{"", "not a byte count"},
	} {
		if _, err := ParseMem(tc.in); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%q: %v, want a refusal naming %q", tc.in, err, tc.want)
		}
	}
}

func TestDevicesTakeAFloor(t *testing.T) {
	b, pc := sched.Bytes, sched.Percent
	for _, tc := range []struct {
		in          string
		most, floor sched.Mem
	}{
		{"cuda:0=12G/2G", b(12 << 30), b(2 << 30)},
		{"cuda:0=/2G", sched.Mem{}, b(2 << 30)},
		{"vulkan:1=8G", b(8 << 30), sched.Mem{}},
		{"cpu=/4G", sched.Mem{}, b(4 << 30)},
		{"cuda:0=80%/10%", pc(80), pc(10)},
		{"cuda:0=/10%", sched.Mem{}, pc(10)},
		{"cuda:0=12G/10%", b(12 << 30), pc(10)},
		{"cuda:0=80%/2G", pc(80), b(2 << 30)},
		{"cpu=/5%", sched.Mem{}, pc(5)},
		{"cuda=50%", pc(50), sched.Mem{}},
	} {
		es, err := ParseDevices(tc.in)
		if err != nil || len(es) != 1 {
			t.Errorf("%q: %v %v", tc.in, es, err)
			continue
		}
		if es[0].Max != tc.most || es[0].Floor != tc.floor {
			t.Errorf("%q: max %v floor %v, want %v and %v", tc.in, es[0].Max, es[0].Floor, tc.most, tc.floor)
		}
	}
	for _, in := range []string{"cpu=4G", "cpu=50%", "cuda:0=12G/", "cuda:0=/", "cuda:0=12G/x",
		"cuda:0=100%", "cuda:0=/100%", "cuda:0=80%/100%", "cuda:0=0%", "cuda:0=-3%"} {
		if _, err := ParseDevices(in); err == nil {
			t.Errorf("%q was taken", in)
		}
	}
}

func TestAFloorComesOffFreeMemory(t *testing.T) {
	const free, total, floor = 16 << 30, 32 << 30, 4 << 30
	less, _ := budgetFrom("cuda", free-floor, total, 0, "", 0, 0)
	got, why := budgetFrom("cuda", free, total, 0, "", floor, 0)
	if got != less || !strings.Contains(why, "keeping 4.00 GiB free") {
		t.Errorf("a 4 GiB floor on 16 GiB free: %d (%s), want %d, the budget of 12 GiB free", got, why, less)
	}
	if all, _ := budgetFrom("cuda", free, total, 0, "", 0, 0); all <= got {
		t.Errorf("no floor gives %d, a floor %d: the floor took nothing", all, got)
	}
	if got, why := budgetFrom("cuda", free, total, 2<<30, "-devices", floor, 0); got != 2<<30 || !strings.Contains(why, "-devices") {
		t.Errorf("a 2 GiB maximum under the floor's budget: %d (%s)", got, why)
	}
	if got, _ := budgetFrom("cuda", free, total, 20<<30, "-devices", floor, 0); got != less {
		t.Errorf("a 20 GiB maximum over the floor's budget: %d, want %d", got, less)
	}
	if got, _ := budgetFrom("cuda", free, total, 0, "", free, 0); got != minBudget {
		t.Errorf("a floor of all the free memory: %d, want the smallest budget", got)
	}
}

func TestAFloorAboveTheDeviceIsRefused(t *testing.T) {
	d := &fakeDev{free: 8 << 30, total: 16 << 30}
	devs, none := []backend.Device{d}, []sched.Mem{{}}
	if _, _, err := resolveFigures(devs, none, []sched.Mem{sched.Bytes(16 << 30)}, sched.Mem{}); err == nil || !strings.Contains(err.Error(), "leaves it nothing") {
		t.Errorf("a floor of the whole device: %v", err)
	}
	if _, _, err := resolveFigures(devs, none, []sched.Mem{sched.Bytes(12 << 30)}, sched.Mem{}); err != nil {
		t.Errorf("a floor above the free memory and below the total is the watch's to keep: %v", err)
	}
	if _, _, err := resolveFigures(devs, none, []sched.Mem{sched.Percent(99.9999999999)}, sched.Mem{}); err != nil {
		t.Errorf("a share below 100%% of the device: %v", err)
	}
	blind := &fakeDev{}
	if _, _, err := resolveFigures([]backend.Device{blind}, none, []sched.Mem{sched.Percent(10)}, sched.Mem{}); err == nil || !strings.Contains(err.Error(), "reports no total memory") {
		t.Errorf("a floor's share of a device that reports no total: %v", err)
	}
	if _, _, err := resolveFigures([]backend.Device{blind}, none, none, sched.Percent(80)); err == nil || !strings.Contains(err.Error(), "reports no total memory") {
		t.Errorf("-vram's share of a device that reports no total: %v", err)
	}
	if _, _, err := resolveFigures([]backend.Device{blind}, []sched.Mem{sched.Bytes(1 << 30)}, none, sched.Percent(80)); err != nil {
		t.Errorf("the spec's bytes on a device that reports no total, -vram's share unused: %v", err)
	}
}

// TestAShareResolvesAgainstTheTotal: every share -- the floor, the spec's
// maximum, -vram -- is of the total the device reports, read once at open,
// and plans exactly as the bytes it resolves to. Resolving against free
// memory, the violation, plans a different budget on a device half full.
func TestAShareResolvesAgainstTheTotal(t *testing.T) {
	const free, total = 6 << 30, 16 << 30
	plan := func(asks, floors []sched.Mem, vram sched.Mem) Slot {
		t.Helper()
		d := &fakeDev{free: free, total: total}
		o := openOpts{budget: vram, host: 64 << 30, hostSet: true}
		var err error
		if o.totals, o.floors, err = resolveFigures([]backend.Device{d}, asks, floors, vram); err != nil {
			t.Fatal(err)
		}
		// The total is read once, and only for a figure that needs it.
		want := 0
		if fig := asks[0]; !floors[0].Zero() || fig.Share() || fig.Zero() && vram.Share() {
			want = 1
		}
		if d.memReads != want {
			t.Errorf("the total read %d time(s) at open, want %d", d.memReads, want)
		}
		return planSlots([]backend.Device{d}, asks, o)[0]
	}
	none := []sched.Mem{{}}
	for _, tc := range []struct {
		name               string
		asks, floors       []sched.Mem
		vram               sched.Mem
		bytesAsks, bytesFl []sched.Mem
		bytesVram          sched.Mem
	}{
		{"floor 25%", none, []sched.Mem{sched.Percent(25)}, sched.Mem{}, none, []sched.Mem{sched.Bytes(4 << 30)}, sched.Mem{}},
		{"max 12.5%", []sched.Mem{sched.Percent(12.5)}, none, sched.Mem{}, []sched.Mem{sched.Bytes(2 << 30)}, none, sched.Mem{}},
		{"max 12.5%/floor 12.5%", []sched.Mem{sched.Percent(12.5)}, []sched.Mem{sched.Percent(12.5)}, sched.Mem{},
			[]sched.Mem{sched.Bytes(2 << 30)}, []sched.Mem{sched.Bytes(2 << 30)}, sched.Mem{}},
		{"-vram 12.5%", none, none, sched.Percent(12.5), none, none, sched.Bytes(2 << 30)},
	} {
		got, want := plan(tc.asks, tc.floors, tc.vram), plan(tc.bytesAsks, tc.bytesFl, tc.bytesVram)
		if got.Bytes != want.Bytes || got.Floor != want.Floor {
			t.Errorf("%s: budget %d floor %d, its bytes plan %d and %d", tc.name, got.Bytes, got.Floor, want.Bytes, want.Floor)
		}
		if !tc.floors[0].Zero() && got.Floor != tc.floors[0].Of(total) {
			t.Errorf("%s: floor %d, want %v of the %d total", tc.name, got.Floor, tc.floors[0], uint64(total))
		}
		if tc.floors[0].Share() && got.Floor == tc.floors[0].Of(free) {
			t.Errorf("%s: the floor is the share of free memory", tc.name)
		}
		if tc.asks[0].Share() && !strings.Contains(got.Why, tc.asks[0].String()) {
			t.Errorf("%s: why %q does not name the share asked", tc.name, got.Why)
		}
	}
}

// TestTheWatchMovesTheBudget: free memory under the floor lowers the budget
// to what the device holds and the free memory past the floor and the band;
// back over it, the budget returns to what the device opened with, and no
// further. Free memory above the floor, the control, moves nothing.
func TestTheWatchMovesTheBudget(t *testing.T) {
	const floor, opened = 2 << 30, 4 << 30
	fd := &fakeDev{free: 10 << 30, total: 16 << 30}
	g, err := New([]Slot{{Dev: fd, Bytes: opened, Floor: floor}}, WithDeviceTune(TuneOff), WithoutKeepFreeWatch())
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	d := g.devs[0]
	var since time.Time
	limit := func() uint64 { return g.Budgets()[0].Limit }
	g.keepFloor(d, &since, time.Now())
	if limit() != opened || g.Stats().KeepFreeReads != 1 {
		t.Fatalf("free memory over the floor: budget %d, %d read(s)", limit(), g.Stats().KeepFreeReads)
	}
	held := g.Budgets()[0].Used
	fd.free = floor + keepBand + 1<<30
	g.keepFloor(d, &since, time.Now())
	if limit() != opened {
		t.Fatalf("free memory over the floor and its band: budget %d moved", limit())
	}
	fd.free = floor - 1<<30
	g.keepFloor(d, &since, time.Now())
	if want := max(sat(held+fd.free, floor+keepBand), 1); limit() != want || g.Stats().KeepFreeShrinks != 1 {
		t.Fatalf("1 GiB under the floor: budget %d, want %d (%d shrink(s))", limit(), want, g.Stats().KeepFreeShrinks)
	}
	fd.free = 12 << 30
	g.keepFloor(d, &since, time.Now())
	if limit() != opened || g.Stats().KeepFreeGrows != 1 {
		t.Fatalf("the memory back: budget %d, want the %d it opened with (%d grow(s))", limit(), opened, g.Stats().KeepFreeGrows)
	}
}

// TestACardKeepsOneFloorAcrossItsTiers: two tiers spending one card's pool,
// as a registry hands it, read the card's free memory once a period and give
// back the shortfall and the band once between them, in proportion to what
// each holds; once those bytes leave the card neither grows back, and when
// the memory returns both rise to what they opened with. The violation is
// two pools, each tier reading the card: each gives back the whole
// shortfall, twice it together, and they grow back.
func TestACardKeepsOneFloorAcrossItsTiers(t *testing.T) {
	const floor, opened, short = 2 << 30, 4 << 30, 1 << 30
	held := [2]uint64{3 << 30, 1 << 30}
	for _, shared := range []bool{true, false} {
		t.Run(map[bool]string{true: "one-pool", false: "violation-a-pool-each"}[shared], func(t *testing.T) {
			fd := &fakeDev{free: 10 << 30, total: 16 << 30}
			var pool *Pool
			if shared {
				pool = NewPool("card", 2*opened)
			}
			var gs [2]*GPU
			for i := range gs {
				p := pool
				if p == nil {
					p = NewPool("card", opened)
				}
				g, err := New([]Slot{{Dev: fd, Bytes: opened, Floor: floor, Pool: p}}, WithDeviceTune(TuneOff), WithoutKeepFreeWatch())
				if err != nil {
					t.Fatal(err)
				}
				defer g.Close()
				setWatched(g.devs, true)
				d := g.devs[0]
				d.mu.Lock()
				d.used = held[i]
				d.mu.Unlock()
				gs[i] = g
			}
			var since [2]time.Time
			tick := func() {
				for i, g := range gs {
					g.keepFloor(g.devs[0], &since[i], time.Now())
				}
			}
			sum := func(f func(Stats) int) (n int) {
				for _, g := range gs {
					n += f(g.Stats())
				}
				return n
			}
			fd.free = floor - short
			tick()
			var given uint64
			for i, g := range gs {
				b := g.Budgets()[0]
				given += sat(held[i], b.Limit)
				t.Logf("tier %d: holds %d, budget %d", i, held[i], b.Limit)
			}
			reads, shrinks := sum(func(s Stats) int { return s.KeepFreeReads }), sum(func(s Stats) int { return s.KeepFreeShrinks })
			t.Logf("%d bytes short: %d given back, %d read(s), %d shrink(s)", uint64(short), given, reads, shrinks)
			once := given >= short+keepBand && given <= short+keepBand+2
			if shared != once || shared != (reads == 1) || shrinks != 2 {
				t.Fatalf("one pool %v: %d given back for %d short and the band, %d read(s) of the card, %d shrink(s)",
					shared, given, uint64(short), reads, shrinks)
			}
			if shared {
				a, b := sat(held[0], gs[0].Budgets()[0].Limit), sat(held[1], gs[1].Budgets()[0].Limit)
				if a < 2*b || a > 4*b {
					t.Errorf("the tier holding three times the other gave back %d, the other %d", a, b)
				}
			}
			// The bytes leave the card: each holds its budget, and what
			// they gave back is free again.
			for i, g := range gs {
				d := g.devs[0]
				d.mu.Lock()
				d.used = d.limit
				d.mu.Unlock()
				held[i] = d.limit
			}
			fd.free += given
			for range 4 {
				tick()
			}
			grows := sum(func(s Stats) int { return s.KeepFreeGrows })
			if shared != (grows == 0) || sum(func(s Stats) int { return s.KeepFreeShrinks }) != 2 {
				t.Fatalf("one pool %v: the shortfall left the card and the budgets grew %d time(s), shrank %d",
					shared, grows, sum(func(s Stats) int { return s.KeepFreeShrinks }))
			}
			if !shared {
				t.Logf("a pool each: %d bytes given back for %d short, and %d grow(s) after", given, uint64(short), grows)
				return
			}
			fd.free = 12 << 30
			tick()
			for i, g := range gs {
				if b := g.Budgets()[0]; b.Limit != opened || g.Stats().KeepFreeGrows != 1 {
					t.Fatalf("tier %d: the memory back and its budget %d, want the %d it opened with (%d grow(s))", i, b.Limit, uint64(opened), g.Stats().KeepFreeGrows)
				}
			}
		})
	}
}

// TestACardsFloorPlanReadsWhatASqueezeGaveBack: a plan read while another
// tier on the card's pool holds its lock -- a squeeze giving its walks and
// blocks back -- waits for it, and reads the card's free memory after the
// bytes it gave left the card: they are not asked again, and with them the
// shortfall is met. The violation, free memory read before the holdings,
// asks the shortfall a second time; on a card those blocks moved off
// for nothing, the band passed, and the budgets grew back while the memory
// was still held (engine.TestASiblingTierKeepsItsParentsFloor).
func TestACardsFloorPlanReadsWhatASqueezeGaveBack(t *testing.T) {
	const floor, opened, short = 2 << 30, 4 << 30, 1 << 30
	fd := &fakeDev{free: floor - short, total: 16 << 30}
	pool := NewPool("card", 2*opened)
	var gs [2]*GPU
	for i := range gs {
		g, err := New([]Slot{{Dev: fd, Bytes: opened, Floor: floor, Pool: pool}}, WithDeviceTune(TuneOff), WithoutKeepFreeWatch())
		if err != nil {
			t.Fatal(err)
		}
		defer g.Close()
		setWatched(g.devs, true)
		d := g.devs[0]
		d.mu.Lock()
		d.used = 3 << 30
		d.mu.Unlock()
		gs[i] = g
	}
	read := make(chan struct{}, 4)
	fd.onMem = func() { read <- struct{}{} }
	squeezing := gs[1].devs[0]
	squeezing.mu.Lock()
	done := make(chan struct{})
	var since [2]time.Time
	go func() {
		defer close(done)
		gs[0].keepFloor(gs[0].devs[0], &since[0], time.Now())
	}()
	// The plan reads the card, or waits at the squeezing tier's lock.
	select {
	case <-read:
	case <-time.After(200 * time.Millisecond):
	}
	gave := uint64(short + keepBand)
	squeezing.used -= gave
	fd.free += gave
	squeezing.mu.Unlock()
	<-done
	gs[1].keepFloor(squeezing, &since[1], time.Now())
	for i, g := range gs {
		b, st := g.Budgets()[0], g.Stats()
		t.Logf("tier %d: budget %d, holds %d, %d shrink(s)", i, b.Limit, b.Used, st.KeepFreeShrinks)
		if b.Limit != opened || st.KeepFreeShrinks != 0 {
			t.Errorf("tier %d: the squeeze beside it gave the shortfall and the band back while the plan waited, and the plan asked it %d more (%d shrink(s))",
				i, sat(opened, b.Limit), st.KeepFreeShrinks)
		}
	}
}

// TestACardsFloorPlanCountsWhatIsOnItsWay: two tiers on one card's pool,
// one reading the card twice before the other has applied the first plan --
// its watch slower to read it ("unread"), or waiting for a step to end to
// apply it ("unapplied"), as under load: the second plan counts the other's
// squeeze as on its way, asks it again, and asks the first nothing more, so
// the shortfall and the band come off once, in proportion to what each
// holds. The violation, a plan that reads only the budgets applied, asks the
// first tier the other's part too.
func TestACardsFloorPlanCountsWhatIsOnItsWay(t *testing.T) {
	const floor, opened, short = 2 << 30, 4 << 30, 1 << 30
	for _, late := range []string{"unread", "unapplied"} {
		t.Run(late, func(t *testing.T) {
			held := [2]uint64{3 << 30, 1 << 30}
			fd := &fakeDev{free: floor - short, total: 16 << 30}
			pool := NewPool("card", 2*opened)
			var gs [2]*GPU
			for i := range gs {
				g, err := New([]Slot{{Dev: fd, Bytes: opened, Floor: floor, Pool: pool}}, WithDeviceTune(TuneOff), WithoutKeepFreeWatch())
				if err != nil {
					t.Fatal(err)
				}
				defer g.Close()
				setWatched(g.devs, true)
				d := g.devs[0]
				d.mu.Lock()
				d.used = held[i]
				d.mu.Unlock()
				gs[i] = g
			}
			var since [2]time.Time
			read := func(i int) { gs[i].keepFloor(gs[i].devs[0], &since[i], time.Now()) }
			read(0)
			switch late {
			case "unread":
				read(0)
				read(1)
			case "unapplied":
				d := gs[1].devs[0]
				op, to, free, fl, ok := d.pool.keepPlan(d)
				if !ok || op != keepSqueeze {
					t.Fatalf("tier 1's part of the plan: op %d, ok %v", op, ok)
				}
				read(0)
				gs[1].squeeze(d, to, free, fl)
				read(1)
			}
			a, b := sat(held[0], gs[0].Budgets()[0].Limit), sat(held[1], gs[1].Budgets()[0].Limit)
			t.Logf("%d bytes short: the tier holding %d gave back %d, the tier holding %d gave back %d", uint64(short), held[0], a, held[1], b)
			if a+b < short+keepBand || a+b > short+keepBand+2 {
				t.Errorf("%d given back for %d short and the band", a+b, uint64(short))
			}
			if a < 2*b || a > 4*b {
				t.Errorf("the tier holding three times the other gave back %d, the other %d", a, b)
			}
		})
	}
}
