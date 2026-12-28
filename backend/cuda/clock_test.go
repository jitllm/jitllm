package cuda

import (
	"os/exec"
	"strconv"
	"strings"
	"testing"
)

// TestTheClockIsTheCardsHighest holds each card's clock to the highest its
// multiprocessors reach as nvidia-smi reads it, matched by UUID: the
// figure a class's rate is derived from (cost.Derive). The driver's
// CU_DEVICE_ATTRIBUTE_CLOCK_RATE is the rated boost clock, under it on a
// GeForce card (an RTX 4070: 2490 MHz against 3120), so a card priced at
// the attribute fails here.
func TestTheClockIsTheCardsHighest(t *testing.T) {
	n, err := testCount()
	if err != nil || n < 1 {
		t.Skip("no CUDA device here")
	}
	out, err := exec.Command("nvidia-smi", "--query-gpu=uuid,clocks.max.sm", "--format=csv,noheader,nounits").Output()
	if err != nil {
		t.Skip("nvidia-smi is not here to cross-check with:", err)
	}
	most := map[string]int{}
	for _, ln := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		uuid, mhz, _ := strings.Cut(ln, ",")
		if v, err := strconv.Atoi(strings.TrimSpace(mhz)); err == nil {
			most[strings.TrimSpace(uuid)] = v
		}
	}
	ran := 0
	for i := range n {
		d, err := testOpenDevice(i)
		if err != nil {
			t.Fatalf("OpenDevice(%d): %v", i, err)
		}
		u, ok := d.UUID()
		mhz, listed := most[nvmlUUID(u)]
		if ok && listed {
			ran++
			if got := d.ClockHz(); got != float64(mhz)*1e6 {
				t.Errorf("%s: priced at %.0f MHz, its units reach %d MHz", d.Label(), got/1e6, mhz)
			}
		}
		d.Close()
	}
	if ran == 0 {
		t.Skipf("nvidia-smi lists none of the %d cards by the UUID the driver gives", n)
	}
}
