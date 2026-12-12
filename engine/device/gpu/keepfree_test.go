package gpu

import (
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/backend"
)

func TestParseKeepFree(t *testing.T) {
	for _, tc := range []struct {
		in    string
		every uint64
		named map[string]uint64
	}{
		{"", 0, nil},
		{"2G", 2 << 30, nil},
		{"0", 0, nil},
		{"cuda:0=2G,cpu=4G", 0, map[string]uint64{"cuda:0": 2 << 30, "cpu": 4 << 30}},
		{"1G, vulkan:1=3G", 1 << 30, map[string]uint64{"vulkan:1": 3 << 30}},
		{"cuda=512M", 0, map[string]uint64{"cuda:0": 512 << 20}},
	} {
		k, err := ParseKeepFree(tc.in)
		if err != nil {
			t.Errorf("%q: %v", tc.in, err)
			continue
		}
		if k.Every != tc.every || len(k.Named) != len(tc.named) {
			t.Errorf("%q: %+v, want every %d and %v", tc.in, k, tc.every, tc.named)
			continue
		}
		for n, v := range tc.named {
			if k.For(n) != v {
				t.Errorf("%q: %s keeps %d, want %d", tc.in, n, k.For(n), v)
			}
		}
	}
	if k, _ := ParseKeepFree("1G,cuda:0=3G"); k.Host() != 1<<30 || k.For("cuda:1") != 1<<30 || k.For("cuda:0") != 3<<30 {
		t.Errorf("a bare figure is every unnamed device's: %+v", k)
	}
	for _, tc := range []struct{ in, want string }{
		{"cuda:0=", "needs a figure"},
		{"cpu=", "needs a figure"},
		{"2G,3G", "two figures"},
		{"cuda:0=1G,cuda:0=2G", "twice"},
		{"gpu=1G", "no one device"},
		{"all=1G", "no one device"},
		{"bogus:7=1G", "names no device"},
		{"=1G", "no one device"},
		{"cuda:0=lots", ""},
	} {
		if _, err := ParseKeepFree(tc.in); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%q: %v, want a refusal naming %q", tc.in, err, tc.want)
		}
	}
}

func TestDevicesTakeAFloor(t *testing.T) {
	for _, tc := range []struct {
		in           string
		bytes, floor uint64
	}{
		{"cuda:0=12G/2G", 12 << 30, 2 << 30},
		{"cuda:0=/2G", 0, 2 << 30},
		{"vulkan:1=8G", 8 << 30, 0},
		{"cpu=/4G", 0, 4 << 30},
	} {
		es, err := ParseDevices(tc.in)
		if err != nil || len(es) != 1 {
			t.Errorf("%q: %v %v", tc.in, es, err)
			continue
		}
		if es[0].Bytes != tc.bytes || es[0].Floor != tc.floor {
			t.Errorf("%q: max %d floor %d, want %d and %d", tc.in, es[0].Bytes, es[0].Floor, tc.bytes, tc.floor)
		}
	}
	for _, in := range []string{"cpu=4G", "cuda:0=12G/", "cuda:0=/", "cuda:0=12G/x"} {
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
	if err := refuseFloors([]backend.Device{d}, []uint64{16 << 30}); err == nil || !strings.Contains(err.Error(), "leaves it nothing") {
		t.Errorf("a floor of the whole device: %v", err)
	}
	if err := refuseFloors([]backend.Device{d}, []uint64{12 << 30}); err != nil {
		t.Errorf("a floor above the free memory and below the total is the watch's to keep: %v", err)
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
