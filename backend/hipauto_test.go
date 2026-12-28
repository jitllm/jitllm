package backend

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testdevices"
)

// openedDevice is a device an earlier backend opened: only what the open
// loop asks of one.
type openedDevice struct {
	Device
	unified bool
}

func (d openedDevice) UnifiedMemory() bool { return d.unified }

// TestEnumerationDoesNotInitialiseHIPBesideADiscreteCard counts hipInit's
// callers rather than reading a result: a ROCm that is absent answers the same
// way whether it was asked or not.
func TestEnumerationDoesNotInitialiseHIPBesideADiscreteCard(t *testing.T) {
	missing := HIPConfig{Path: t.TempDir()}
	for _, c := range []struct {
		name   string
		opened []Device
		probes int64
	}{
		{"nothing open", nil, 1},
		{"integrated card open", []Device{openedDevice{unified: true}}, 1},
		{"discrete card open", []Device{openedDevice{}}, 0},
		{"integrated and discrete cards open", []Device{openedDevice{unified: true}, openedDevice{}}, 0},
	} {
		t.Run(c.name, func(t *testing.T) {
			ctr := &Counters{}
			steps := []backendStep{{"hip", openHIP}}
			for _, d := range c.opened {
				steps = append([]backendStep{{"opened", func(Opts) (Device, error) { return d, nil }}}, steps...)
			}
			openBackends(Opts{HIP: missing, Counters: ctr}, steps)
			if got := ctr.HIPProbes(); got != c.probes {
				t.Fatalf("HIP was reached for %d times, want %d", got, c.probes)
			}
		})
	}
}

// TestNamedHIPOpenIsNeverSkipped is the other half: a caller who names HIP
// gets it, or the reason it is absent, whatever else is open.
func TestNamedHIPOpenIsNeverSkipped(t *testing.T) {
	testdevices.SkipSelected(t, "it names hip:0, which the selection does not hold")
	ctr := &Counters{}
	path := t.TempDir()
	_, err := OpenHIPWith(0, Opts{HIP: HIPConfig{Path: path}, Counters: ctr, Admit: testdevices.Admit()})
	if err == nil {
		t.Fatal("a ROCm that is not there opened a device")
	}
	if !strings.Contains(err.Error(), "hip:0 requested but ROCm was not found (searched "+path) {
		t.Fatalf("err = %v, want the reason HIP is absent", err)
	}
}
