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
	less, _ := budgetFrom(free-floor, total, 0, "", 0)
	got, why := budgetFrom(free, total, 0, "", floor)
	if got != less || !strings.Contains(why, "keeping 4.00 GiB free") {
		t.Errorf("a 4 GiB floor on 16 GiB free: %d (%s), want %d, the budget of 12 GiB free", got, why, less)
	}
	if all, _ := budgetFrom(free, total, 0, "", 0); all <= got {
		t.Errorf("no floor gives %d, a floor %d: the floor took nothing", all, got)
	}
	if got, why := budgetFrom(free, total, 2<<30, "-devices", floor); got != 2<<30 || !strings.Contains(why, "-devices") {
		t.Errorf("a 2 GiB maximum under the floor's budget: %d (%s)", got, why)
	}
	if got, _ := budgetFrom(free, total, 20<<30, "-devices", floor); got != less {
		t.Errorf("a 20 GiB maximum over the floor's budget: %d, want %d", got, less)
	}
	if got, _ := budgetFrom(free, total, 0, "", free); got != minBudget {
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
		if reads := d.memReads; reads != 1 {
			t.Errorf("the total read %d times at open, want once", reads)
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
		{"max 25%/floor 12.5%", []sched.Mem{sched.Percent(25)}, []sched.Mem{sched.Percent(12.5)}, sched.Mem{},
			[]sched.Mem{sched.Bytes(4 << 30)}, []sched.Mem{sched.Bytes(2 << 30)}, sched.Mem{}},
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
