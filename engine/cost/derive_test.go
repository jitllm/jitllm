package cost

import (
	"math"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/composer"
)

// statedUnits is a multiprocessor count no row of the table holds a part of,
// so a gate over a device of it is a gate over a device with no row. (A
// device whose units, resident threads and memory rate ARE a row's is that
// row's hardware under another label, which TestARowOfTheSameHardwareWins
// holds to taking the row.)
const statedUnits = 47

// stated is a card that states what a CUDA driver and the CUDA Programming
// Guide state of a compute capability 9.0 part of units multiprocessors: the
// clocks, the bus, the caches and the documented throughputs. Its name is in
// no row of the table and nothing here depends on one.
func stated(name string, units int) Stated {
	s := Stated{
		API: "ptx", Arch: "sm_90", Name: name, Kind: composer.DeviceGPU,
		Units: units, Slots: units * 2048, UnitThreads: 2048, Lanes: 32, Partitions: 4,
		Shared: 233472, Regs: 32, ThreadRegs: 255,
		L1Bytes: 233472, L2Bytes: 50 << 20,
		ClockHz: 1.98e9, MemClockHz: 2.619e9, MemBusBits: 5120,
	}
	s.PerClock[ClassFloat], s.PerClock[ClassSpecial] = 128, 16
	s.PerClock[ClassInt], s.PerClock[ClassIndex], s.PerClock[ClassLanes] = 64, 64, 32
	s.DelayClocks[ClassFloat], s.DelayClocks[ClassInt], s.DelayClocks[ClassIndex] = 4, 4, 4
	return s
}

// TestADeviceOfNoRowIsDerived holds a device whose product name is in no row
// of the hardware table to being priced from what it states of itself: its
// resident threads from its units and its architecture's threads a unit, its
// memory rate from its memory clock over its bus, each class's ceiling from
// the results a unit retires a clock at the clock its runtime reports, a
// thread's share of that ceiling from the lanes and partitions a unit issues
// from, and its caches' capacities. The figures are asserted, not the call.
//
// Every figure only a measurement gives is left at zero, which the estimate
// reads as unmeasured: a derivation that filled one in would be a guess in a
// measurement's clothes.
//
// The violation: pricing by the name instead. A device of a name the table
// DOES hold and limits the row contradicts (half the units) must still be
// derived, so a Row that fell back to Known(name, api) fails here.
func TestADeviceOfNoRowIsDerived(t *testing.T) {
	s := stated("a card nothing has measured", statedUnits)
	if p, ok := Row(s); ok {
		t.Fatalf("the table paired %q with %s on %s", s.Name, p.Name, p.API)
	}
	p := Of(s)
	if !p.Derived() || p.Source != "derived: its memory clock over its bus" {
		t.Fatalf("source %q, want a derivation naming where the memory rate came from", p.Source)
	}
	d := p.Device
	for _, c := range []struct {
		what string
		have float64
		want float64
	}{
		{"slots", float64(d.Slots), statedUnits * 2048},
		{"units", float64(d.Units), statedUnits},
		{"lanes", float64(d.Lanes), 32},
		{"shared", float64(d.Shared), 233472},
		// 2.619 GHz over 5120 bits, two transfers a clock.
		{"bandwidth", d.Bandwidth, 2.619e9 * 5120 / 8 * 2},
		// 128 results a clock a unit, over the units, at 1.98 GHz.
		{"the float ceiling", d.Rates[ClassFloat].Total, 128 * statedUnits * 1.98e9},
		// A thread holds one of the 32 lanes of one of the 4 partitions.
		{"a thread's float rate", d.Rates[ClassFloat].Thread, 128 * 1.98e9 / (32 * 4)},
		{"the special ceiling", d.Rates[ClassSpecial].Total, 16 * statedUnits * 1.98e9},
		{"the shuffle ceiling", d.Rates[ClassLanes].Total, 32 * statedUnits * 1.98e9},
		{"the float delay", d.Delay[ClassFloat], 4 / 1.98e9},
		{"the L1 capacity", float64(d.Caches[0].Bytes), 233472},
		{"the L2 capacity", float64(d.Caches[1].Bytes), 50 << 20},
	} {
		if math.Abs(c.have-c.want) > 1e-9*math.Abs(c.want) {
			t.Errorf("%s is %g, want %g", c.what, c.have, c.want)
		}
	}
	if !d.Caches[0].Kernel {
		t.Error("a GPU's nearest cache is not marked as one a launch starts empty")
	}
	for _, c := range []struct {
		what string
		have float64
	}{
		{"a launch", d.Launch}, {"the floor", d.Floor}, {"the loads in flight", d.Overlap},
		{"the memory's latency", d.Latency}, {"a stream's start", d.Start},
		{"a thread's read rate", d.Thread}, {"the link", d.Link},
		{"the L1 rate", d.Caches[0].Rate.Total}, {"the L2 rate", d.Caches[1].Rate.Total},
		{"the L1 latency", d.Caches[0].Latency}, {"the group ceiling", d.Rates[ClassGroup].Total},
		{"the special delay", d.Delay[ClassSpecial]},
	} {
		if c.have != 0 {
			t.Errorf("%s is %g, and nothing states it: a derivation leaves it unmeasured", c.what, c.have)
		}
	}
	// A device of a row's name whose limits contradict it is not that row's.
	for _, p := range hardware() {
		if p.Device.Kind != composer.DeviceGPU {
			continue
		}
		q := stated(p.Name, max(1, p.Device.Units/2))
		if r, ok := Row(q); ok {
			t.Errorf("a %d-unit card named %q was paired with the %d-unit row of that name",
				q.Units, q.Name, r.Device.Units)
		}
		if r := Of(q); !r.Derived() {
			t.Errorf("a card named %q is priced from %q, want a derivation", q.Name, r.Source)
		}
	}
}

// TestARowOfTheSameHardwareWins holds a device whose stated limits ARE a
// row's to taking that row: a measurement of this hardware is better than
// any derivation of it, and the derivation is what a device with no row
// falls back to, not the other way round.
func TestARowOfTheSameHardwareWins(t *testing.T) {
	var ran int
	for _, p := range hardware() {
		if p.Device.Kind != composer.DeviceGPU || p.Device.Units == 0 {
			continue
		}
		// What that card's runtime would state of it, its memory rate taken
		// as the row's measurement (which sits inside the band a row is
		// paired on), under a name nothing matches.
		s := Stated{API: p.API, Arch: "sm_90", Name: "another label for the same part", Kind: composer.DeviceGPU,
			Units: p.Device.Units, Slots: p.Device.Slots, Lanes: p.Device.Lanes, Partitions: 4,
			MemClockHz: p.Device.Bandwidth / 2 / 512 * 8, MemBusBits: 512, ClockHz: 1e9}
		q := Of(s)
		if q.Source != "probe" || q.Device != p.Device {
			t.Errorf("%s on %s: priced from %q, want its measured row", p.Name, p.API, q.Source)
			continue
		}
		ran++
	}
	if ran == 0 {
		t.Fatal("no GPU row was paired with the hardware it was measured on")
	}
	// And a device whose runtime states NO memory clock and no bus still
	// takes its row: the rate a derivation would stand in for it is the
	// host's, which is not this device's, and pairing a row against that
	// rejects every row of every card under an API that names no clock.
	for _, p := range hardware() {
		if p.Device.Kind != composer.DeviceGPU || p.Device.Units == 0 {
			continue
		}
		s := Stated{API: p.API, Name: "a card under an API that states no clocks", Kind: composer.DeviceGPU,
			Units: p.Device.Units, Slots: p.Device.Slots, Lanes: p.Device.Lanes,
			Host: &Device{Bandwidth: 5.565e10}}
		q := Of(s)
		if q.Source != "probe" || q.Device != p.Device {
			t.Errorf("%s on %s stating no memory clock is priced from %q, want its measured row",
				p.Name, p.API, q.Source)
		}
	}
}

// TestTwoIdenticalCardsDoNotCollapse holds two devices of one product name
// to being priced apart where they state different hardware, and alike
// where they state the same: the name is not what pairs a device with a
// profile. A card's own measurement is kept under its identity instead
// (tune.CardKey, the device UUID), which no name reaches.
func TestTwoIdenticalCardsDoNotCollapse(t *testing.T) {
	one, other := stated("two cards share this name", statedUnits), stated("two cards share this name", 2*statedUnits)
	a, b := Of(one), Of(other)
	if a.Device.Slots == b.Device.Slots || a.Device.Rates[ClassFloat].Total == b.Device.Rates[ClassFloat].Total {
		t.Fatalf("two differently sized parts of one name are priced alike: %d and %d slots",
			a.Device.Slots, b.Device.Slots)
	}
	if same := Of(stated("two cards share this name", statedUnits)); same.Device != a.Device {
		t.Fatal("one hardware stated twice is priced differently")
	}
}

// TestADeviceStatingTooLittleIsStillPriced holds a device that states no
// resident threads, no subgroup or no memory rate to being PRICED anyway,
// with a figure standing in and Unstated naming it. jitllm does not refuse a
// device: a discrete card under Vulkan states no memory clock and no bus,
// and the engine has to run on it. A profile that stands a figure in says so
// in Source, and the first measurement of the device replaces it.
//
// The violation: a refusal, or a figure of zero left where the estimate
// would read it as free. Each case asserts a positive figure and a non-empty
// Unstated, so neither a refusal nor a silent zero passes.
func TestADeviceStatingTooLittleIsStillPriced(t *testing.T) {
	// The host's row a device whose memory nothing states is priced from
	// until it is measured.
	host := &Device{Bandwidth: 7.4e10}
	for _, c := range []struct {
		what string
		edit func(*Stated)
		says string
	}{
		{"its resident threads", func(s *Stated) { s.Slots, s.UnitThreads = 0, 0 }, "resident threads"},
		{"its subgroup", func(s *Stated) { s.Lanes = 0 }, "subgroup width"},
		{"its memory rate", func(s *Stated) { s.MemClockHz, s.MemBusBits = 0, 0 }, "memory rate"},
	} {
		s := stated("a card with no row", 40)
		s.Host = host
		c.edit(&s)
		un := s.Unstated()
		if len(un) != 1 || !strings.Contains(un[0], c.says) {
			t.Errorf("a device stating nothing of %s names %v as unstated, want the one figure", c.what, un)
		}
		p := Derive(s)
		if !p.Derived() {
			t.Errorf("a device stating nothing of %s is priced from %q, want a derivation", c.what, p.Source)
		}
		d := p.Device
		if d.Slots < 1 || d.Lanes < 1 || !(d.Bandwidth > 0) {
			t.Errorf("a device stating nothing of %s is priced with %d slots, %d lanes, %g B/s: a figure the estimate reads as free",
				c.what, d.Slots, d.Lanes, d.Bandwidth)
		}
	}
	// A device whose memory is the host's states its rate through the host,
	// and says so; one that shares nothing takes the host's rate as a figure
	// standing in, and says that instead.
	s := stated("an integrated part", 8)
	s.MemClockHz, s.MemBusBits, s.Unified = 0, 0, true
	if s.MemoryStated() {
		t.Error("a unified device with no host profile claims to state its memory rate")
	}
	s.Host = host
	if !s.MemoryStated() {
		t.Error("a unified device with a host profile states its memory rate through the host")
	}
	p := Derive(s)
	if p.Device.Bandwidth != 7.4e10 || !strings.Contains(p.Source, "which it shares") {
		t.Fatalf("a unified device reads %g from %q, want the host's rate as its own", p.Device.Bandwidth, p.Source)
	}
	disc := stated("a discrete card under an API that states no clock", 40)
	disc.MemClockHz, disc.MemBusBits, disc.ClockHz, disc.Arch = 0, 0, 0, ""
	disc.Host = host
	if disc.MemoryStated() {
		t.Error("a card stating no clock and no bus claims to state its memory rate")
	}
	if p := Derive(disc); p.Device.Bandwidth != 7.4e10 || !strings.Contains(p.Source, "standing in") {
		t.Fatalf("a card stating no memory rate reads %g from %q, want the host's standing in", p.Device.Bandwidth, p.Source)
	}
	// And with nothing at all to stand in, it is still a profile rather than
	// a refusal: every figure the estimate reads as free is the one thing
	// this must not produce, and that is what Unstated reports.
	bare := Stated{API: "spirv", Kind: composer.DeviceGPU}
	q := Derive(bare)
	if q.Device.Slots < 1 || q.Device.Lanes < 1 {
		t.Fatalf("a device stating nothing is priced with %d slots and %d lanes", q.Device.Slots, q.Device.Lanes)
	}
	if len(bare.Unstated()) != 3 {
		t.Fatalf("a device stating nothing names %v as unstated, want all three figures", bare.Unstated())
	}
}

// TestEveryClassIsNamed holds each class to a name the vendors' throughput
// tables are read into (backend.Arch's ops and delays), so a class added
// here cannot be silently unreachable from one.
func TestEveryClassIsNamed(t *testing.T) {
	for i := range int(NumClasses) {
		name := strings.ToLower(strings.TrimPrefix(className(i), "Class"))
		cl, ok := ClassNamed(name)
		if !ok || cl != Class(i) {
			t.Errorf("class %d is named %q, which reads back as %d %v", i, name, cl, ok)
		}
	}
	if _, ok := ClassNamed("tensor"); ok {
		t.Error("a name no class has was read as one")
	}
}

// TestADerivedDevicePrices prices the board's fixture on a device the table
// holds no row of, the whole model on it, as a router would before sending a
// request there: the estimate is positive, finite, decides every loop, and
// its memory time is the one a documented peak gives rather than zero. A
// derivation that left the memory rate unstated would price a step at no
// time at all and win every comparison.
func TestADerivedDevicePrices(t *testing.T) {
	f := composing(t, composeModel()+".jlm")
	p := Derive(stated("a card nothing has measured", statedUnits))
	s := composer.Step{Rows: 1, Page: 64, Keys: 9}
	c, err := Estimate(composer.Default(), f, s, func(composer.Part) Device { return p.Device })
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%9.1f us a step, %8.1f us of it memory, %8.1f us compute", c.Seconds*1e6, c.MemSeconds*1e6, c.ComputeSeconds*1e6)
	if !(c.Seconds > 0) || math.IsInf(c.Seconds, 0) || c.Unknown > 0 {
		t.Fatalf("a derived device prices the step at %+v", c)
	}
	if !(c.MemSeconds > 0) || !(c.ComputeSeconds > 0) {
		t.Fatalf("memory %g s, compute %g s: a derived device must price both", c.MemSeconds, c.ComputeSeconds)
	}
}
