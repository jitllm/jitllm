package probe

import (
	"bytes"
	"math"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine/cost"
	"github.com/jitllm/jitllm/internal/testdevices"
)

// The band the derivation is held to against the probe, as the table's cards
// and a V100's live probe read: a documented peak is a ceiling, and a
// measurement reaches 0.62 to 0.97 of the memory's; a class's documented
// ceiling and the documented dependent-issue delay are measured within a few
// percent either way.
//
// A class's ceiling is a count a clock, and the derivation takes it at the
// clock the runtime states, which on CUDA is the highest its units reach as
// NVML gives it, and where no NVML answers the device's typical clock
// (CU_DEVICE_ATTRIBUTE_CLOCK_RATE): a card runs under the first and boosts
// past the second, or is clamped under it. So a class's rate and delay are
// held at the clock the card ran while the probe did, where nvidia-smi reads
// it.
//
// The index class is held to being a FLOOR, which is all the derivation
// claims of it (archs.json): an estimate counts address arithmetic a
// compiler folds into addressing modes, and a V100 measures twice the
// documented integer row for it.
const (
	bandwidthLeast, bandwidthMost = 0.5, 1.05
	rateLeast, rateMost           = 0.70, 1.05
	delayLeast, delayMost         = 0.75, 1.50
	floorMost                     = math.MaxFloat64
)

// TestTheDerivationTracksTheProbe holds what a device states of itself
// (cost.Derive over Stated) to what the probe measures on that same device:
// its resident threads, its units and its subgroup exactly, its memory rate
// and each documented class ceiling and delay inside the band above. A
// device whose API states too little to be derived at all must say which
// figure it lacks, not answer with one.
//
// It is the gate that catches a derivation drifting from the hardware: the
// figures come from a vendor's documentation and the probe from the device,
// and nothing else compares the two.
func TestTheDerivationTracksTheProbe(t *testing.T) {
	quiet(t)
	devs := backend.OpenWith(backend.Opts{Admit: testdevices.Admit()})
	defer func() {
		for _, d := range devs {
			d.Close()
		}
	}()
	if len(devs) == 0 {
		t.Skip("no device")
	}
	host := hostProfile(t)
	for _, dev := range devs {
		t.Run(dev.API(), func(t *testing.T) {
			s := Stated(dev, host)
			t.Logf("%s states: %s, %d units, %d resident threads, %d lanes, %.0f MHz, memory %.0f MHz over %d bits, L2 %d KiB",
				dev.Name(), s.Arch, s.Units, s.Threads(), s.Lanes, s.ClockHz/1e6, s.MemClockHz/1e6, s.MemBusBits, s.L2Bytes>>10)
			// The threads the probe launches with are read a second way
			// here -- the runtime's own figure, or the architecture's
			// documented bound over the device's own unit count -- so a
			// constant standing in for either fails this.
			want := dev.Slots()
			if want == 0 {
				a, err := backend.ArchOf(dev.API(), s.Arch)
				if err != nil {
					t.Fatalf("%s states no residency and no described architecture: %v", dev.API(), err)
				}
				u, ok := dev.(backend.MultiprocessorDevice)
				if !ok || u.Multiprocessors() == 0 {
					t.Fatalf("%s states neither residency nor a unit count", dev.API())
				}
				want = a.UnitThreads * u.Multiprocessors()
			}
			if got := Threads(dev); got != want {
				t.Errorf("the probe launches %d threads; this device and its architecture state %d", got, want)
			}
			// Nothing is refused: a device that states a figure not at
			// all is still priced, with that figure standing in and
			// Unstated naming it, and the figures it DOES state are still
			// held to the probe below.
			p := cost.Derive(s)
			if un := s.Unstated(); len(un) > 0 {
				t.Logf("its runtime states no %s; the derivation stands in (%s)", strings.Join(un, ", and no "), p.Source)
			}
			// A memory rate has a source where the device states its own
			// or a host profile stands in. A card stating no clock and no
			// bus, on a host the table holds no row of, has neither: its
			// rate is left at 0, which makes the profile unsound and has
			// its caller measure (tune.Store.Card).
			rated := s.MemoryStated() || host != nil
			if p.Device.Slots < 1 || p.Device.Lanes < 1 || (p.Device.Bandwidth > 0) != rated {
				t.Fatalf("%s is priced with %d slots, %d lanes and %g B/s, a rate stated or stood in: %v",
					dev.API(), p.Device.Slots, p.Device.Lanes, p.Device.Bandwidth, rated)
			}
			clock := watchClock(t, dev)
			m, err := GPU(dev)
			if err != nil {
				t.Fatal(err)
			}
			// ran is the clock the card ran over the clock it states, 1
			// where the running clock is not read.
			ran := 1.0
			if run, most := clock(); run > 0 && s.ClockHz > 0 {
				ran = run / s.ClockHz
				t.Logf("ran at %.0f MHz, %.0f at most, stated %.0f", run/1e6, most/1e6, s.ClockHz/1e6)
				// The stated clock is no higher than the card's maximum,
				// and above half of it on a card whose figure is in the
				// right unit; a card under rateLeast of it is clamped.
				if s.ClockHz > most || s.ClockHz < most/2 {
					t.Errorf("stated %.0f MHz, the card's maximum %.0f", s.ClockHz/1e6, most/1e6)
				}
				if ran < rateLeast {
					t.Errorf("the card ran at %.3f of its stated clock: it is clamped", ran)
				}
			}
			d := p.Device
			if d.Slots != m.Slots || d.Units != m.Units || d.Lanes != m.Lanes {
				t.Errorf("derived %d slots, %d units, %d lanes; measured %d, %d, %d",
					d.Slots, d.Units, d.Lanes, m.Slots, m.Units, m.Lanes)
			}
			ratio := func(what string, derived, measured, least, most float64) {
				if derived <= 0 {
					return
				}
				r := measured / derived
				t.Logf("%-22s derived %12.4g  measured %12.4g  measured/derived %.3f", what, derived, measured, r)
				if !(r >= least && r <= most) {
					t.Errorf("%s: measured/derived %.3f is outside [%.2f, %.2f]", what, r, least, most)
				}
			}
			// A device sharing the host's memory is priced from the host's
			// measured rate, which is a floor rather than an estimate: the
			// GPU reads more of the same DRAM than the host's cores do.
			switch {
			case s.Unified:
				ratio("memory (shared with the host)", d.Bandwidth, m.Bandwidth, 1.0, floorMost)
			case s.MemoryStated():
				ratio("memory", d.Bandwidth, m.Bandwidth, bandwidthLeast, bandwidthMost)
			default:
				// Nothing states this device's memory rate, so the figure
				// standing in is the host's and is not a claim about the
				// device: it is reported, not banded, and the store
				// replaces it with a measurement of this card
				// (tune.Store.Card).
				t.Logf("%-22s standing in %12.4g  measured %12.4g", "memory (unstated)", d.Bandwidth, m.Bandwidth)
			}
			names := [cost.NumClasses]string{"float", "special", "int", "index", "lanes", "group", "mem"}
			for cl := range d.Rates {
				most, delayLow := rateMost, delayLeast
				if cost.Class(cl) == cost.ClassIndex {
					most, delayLow = floorMost, 0
				}
				ratio(names[cl]+" a second", d.Rates[cl].Total*ran, m.Rates[cl].Total, rateLeast, most)
				ratio(names[cl]+" a thread", d.Rates[cl].Thread*ran, m.Rates[cl].Thread, rateLeast, most)
				ratio(names[cl]+" delay", d.Delay[cl]/ran, m.Delay[cl], delayLow, delayMost)
			}
			for l := range d.Caches {
				if d.Caches[l].Bytes > 0 && m.Caches[l].Bytes > 0 {
					ratio("cache "+string(rune('0'+l))+" bytes", float64(d.Caches[l].Bytes), float64(m.Caches[l].Bytes), 0.4, 1.0)
				}
			}
		})
	}
}

// hostProfile is this host's profile, which a device whose memory is the
// host's is priced from and a device that states no memory rate takes the
// rate of: the table's row of this CPU, else this CPU measured (Host), as
// the tune store keeps it; nil only where neither answers.
func hostProfile(t *testing.T) *cost.Device {
	t.Helper()
	name, err := HostName()
	if err != nil {
		return nil
	}
	if p, ok := cost.Known(name, runtime.GOARCH); ok {
		return &p.Device
	}
	d, err := Host()
	if err != nil {
		t.Logf("no row of this host (%s), and it was not measured: %v", name, err)
		return nil
	}
	t.Logf("no row of this host (%s): measured, memory %.4g B/s", name, d.Bandwidth)
	return &d
}

// watchClock samples dev's SM clock through nvidia-smi until the function it
// returns is called, which gives the highest sample and the card's maximum
// SM clock, in Hz; 0 and 0 where nvidia-smi does not answer for dev.
func watchClock(t *testing.T, dev backend.Device) func() (run, most float64) {
	none := func() (float64, float64) { return 0, 0 }
	hex, ok := strings.CutPrefix(backend.IdentityOf(dev).Key, "uuid:")
	if dev.API() != "ptx" || !ok || len(hex) != 32 {
		return none
	}
	id := "--id=GPU-" + hex[:8] + "-" + hex[8:12] + "-" + hex[12:16] + "-" + hex[16:20] + "-" + hex[20:]
	mhz := func(line string) float64 {
		v, err := strconv.ParseFloat(strings.TrimSpace(line), 64)
		if err != nil {
			return 0
		}
		return v * 1e6
	}
	out, err := exec.Command("nvidia-smi", id, "--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits").Output()
	most := mhz(string(out))
	if err != nil || most == 0 {
		t.Logf("nvidia-smi reads no maximum clock of %s: %v", dev.Name(), err)
		return none
	}
	var samples bytes.Buffer
	cmd := exec.Command("nvidia-smi", id, "--query-gpu=clocks.sm", "--format=csv,noheader,nounits", "-lms", "50")
	cmd.Stdout = &samples
	if err := cmd.Start(); err != nil {
		t.Logf("nvidia-smi does not sample %s: %v", dev.Name(), err)
		return none
	}
	stop := sync.OnceFunc(func() {
		cmd.Process.Kill()
		cmd.Wait()
	})
	t.Cleanup(stop)
	return func() (float64, float64) {
		stop()
		run := 0.0
		for line := range strings.Lines(samples.String()) {
			run = max(run, mhz(line))
		}
		return run, most
	}
}
