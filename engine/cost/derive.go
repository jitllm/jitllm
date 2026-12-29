package cost

import (
	"math"
	"strings"

	"github.com/jitllm/jitllm/composer"
)

// Stated is what a device states of itself before anything is run on it: the
// API that reaches it, the architecture its runtime names, and the figures
// the runtime reports and that architecture's vendor documents
// (backend.Limits, which engine/probe states a device as). It is how a
// device is identified here.
//
// A product name is not an identity. It states nothing a kernel's cost
// follows from, two parts of one architecture share one, and a device whose
// name is in no table is not a device nothing is known about: its runtime
// states its units, its resident threads, its subgroup, its caches and its
// clocks, and its architecture's documentation states the rest. Name is
// carried for messages and for the table's label, and nothing is selected
// by it.
type Stated struct {
	API, Arch, Name string
	Kind            composer.DeviceKind
	// Units is the multiprocessors it runs workgroups on, Slots the threads
	// its runtime says it holds resident, UnitThreads the threads the
	// architecture states one unit holds, Lanes a subgroup's width and
	// Partitions the scheduler partitions a unit issues from.
	Units, Slots, UnitThreads, Lanes, Partitions int
	// Shared is the workgroup memory a unit holds, Regs a thread's registers
	// at the most resident threads, ThreadRegs the most one thread addresses.
	Shared, Regs, ThreadRegs int
	// GroupShared is the workgroup memory one workgroup may declare.
	GroupShared int
	// L1Bytes is the data cache one unit holds, L2Bytes the last cache.
	L1Bytes, L2Bytes int64
	// ClockHz is the clock its units issue at, MemClockHz its memory's and
	// MemBusBits the bits that memory transfers at once.
	ClockHz, MemClockHz float64
	MemBusBits          int
	// PerClock is the results one unit retires a clock of each class and
	// DelayClocks the clocks an instruction of a class takes before one
	// using its result issues, as the architecture's vendor documents them;
	// 0 for a class nothing states.
	PerClock, DelayClocks [NumClasses]float64
	// Unified is a device whose memory is the host's, and Host the host's
	// profile where one is held: the two together state a unified device's
	// memory rate, since it is the host's memory that serves it.
	Unified bool
	Host    *Device
}

// Threads is the threads s states the device holds resident: its runtime's
// own answer, else its units times the threads its architecture states one
// unit holds. 0 where neither states it.
func (s Stated) Threads() int {
	if s.Slots > 0 {
		return s.Slots
	}
	return s.Units * s.UnitThreads
}

// MemoryRate is the bytes a second s states its memory serves, and where the
// figure comes from: the memory clock over the bus it reports, counting the
// two transfers a clock DDR and HBM both make -- the peak the vendor
// documents and the toolkit's deviceQuery prints -- or the host's measured
// rate where the device's memory IS the host's.
//
// Neither figure is the rate a kernel reaches, and they miss it from
// opposite sides. A documented peak is a ceiling: the table's cards measure
// 0.62 to 0.97 of theirs. The host's rate is a floor for a device sharing
// its memory: an M4's GPU reads 94 GB/s of the same DRAM its cores read 74
// GB/s of, and nothing states a GPU's share of a shared bus.
//
// Where a device states neither -- a discrete card under Vulkan, which
// reports no clock and no bus -- the host's rate stands in, which is an
// approximation and not a bound in either direction: a card's own memory is
// usually faster than the host's and a low-end one is slower. MemoryStated
// is false for it, and a caller that can run on the device measures the rate
// instead (probe.ReadRate, kept by the card's UUID in the tune store). 0 and
// "" only where nothing states even that.
func (s Stated) MemoryRate() (float64, string) {
	if s.MemClockHz > 0 && s.MemBusBits > 0 {
		return s.MemClockHz * float64(s.MemBusBits) / 8 * 2, "its memory clock over its bus"
	}
	if s.Unified && s.Host != nil && s.Host.Bandwidth > 0 {
		return s.Host.Bandwidth, "the host's memory, which it shares"
	}
	if s.Host != nil && s.Host.Bandwidth > 0 {
		return s.Host.Bandwidth, "the host's memory rate, standing in until this device is measured"
	}
	return 0, "nothing: its memory rate is unmeasured"
}

// MemoryStated reports that the rate MemoryRate gives is this device's own:
// the peak its vendor documents from the clock and bus its runtime reports,
// or the host's where the device's memory IS the host's. False where the
// rate is the host's standing in for a figure nothing states, which only a
// measurement of the device itself replaces (tune.Store.Card).
func (s Stated) MemoryStated() bool {
	return (s.MemClockHz > 0 && s.MemBusBits > 0) || (s.Unified && s.Host != nil && s.Host.Bandwidth > 0)
}

// Unstated names each figure nothing states of s, in the order a message
// lists them, and that only a measurement of the device gives: for a caller
// deciding what to measure, and for saying where a profile's figures came
// from. Empty where the device states every figure the derivation reads.
func (s Stated) Unstated() []string {
	var out []string
	if s.Threads() <= 0 {
		out = append(out, "resident threads (its units, and the threads a unit holds)")
	}
	if s.Lanes <= 0 {
		out = append(out, "subgroup width")
	}
	if !s.MemoryStated() {
		out = append(out, "memory rate (neither a memory clock over a bus, nor a host whose memory it shares)")
	}
	return out
}

// Derive is the profile s states: the figures the device's runtime reports
// and its architecture's vendor documents, and nothing else. Every figure
// only a measurement gives -- what a launch costs, what a kernel holds the
// device for beyond its work, the caches' rates, the loads a thread keeps in
// flight, the memory's latency -- is left at zero, which the estimate reads
// as unmeasured rather than as free. Source says "derived" and what the
// memory rate came from, so a caller can tell a derivation from a
// measurement.
//
// It never refuses. A device that states one of these figures and not
// another is still a device the engine must run on, and a profile that
// stands a figure in -- saying so, in Source -- lets a placement be priced
// where a refusal would leave it unpriced: a subgroup nothing guarantees is
// one lane, a residency nothing states is one subgroup on each unit it does
// state, and a memory rate nothing states is the host's until the device is
// measured. Each is replaced by the first real measurement of the device
// (tune.Store.Card, probe.GPU), and Unstated names them.
func Derive(s Stated) Profile {
	rate, from := s.MemoryRate()
	// A floor stands in for each figure nothing states, so that nothing is
	// priced as free: one lane where no subgroup is guaranteed, and one
	// subgroup on each unit the runtime does report where no residency is.
	// Both underprice a device's parallelism rather than over it, and the
	// probe measures the count on a device that states none (probe.Threads).
	lanes, threads := s.Lanes, s.Threads()
	if lanes <= 0 {
		lanes = 1
	}
	if threads <= 0 {
		threads = max(1, s.Units*lanes)
	}
	d := Device{
		Device: composer.Device{
			Kind: s.Kind, Slots: threads, Lanes: lanes, Units: s.Units,
			Regs: s.Regs, ThreadRegs: s.ThreadRegs, Shared: s.Shared, GroupShared: s.GroupShared,
			ExactDiv: composer.ExactDivOn(s.API), VectorLoads: composer.VectorLoadsOn(s.API),
		},
		Units:     s.Units,
		Bandwidth: rate,
	}
	// The caches' capacities, which decide what a re-read is served from.
	// Their rates are not documented anywhere, so a byte served from one is
	// charged at the memory's rate: over its cost, never under it.
	if s.L1Bytes > 0 {
		d.Caches[0] = Cache{Bytes: s.L1Bytes, Kernel: s.Kind == composer.DeviceGPU}
	}
	if s.L2Bytes > 0 {
		d.Caches[1] = Cache{Bytes: s.L2Bytes}
	}
	// A class's ceiling is the results a unit retires a clock over every
	// unit at the clock the runtime reports.
	//
	// A thread's share of it is that ceiling over the lanes of the partition
	// it issues from, which is the issue model the vendor documents for the
	// classes it also gives a dependent-issue delay: one instruction every
	// lanes/(results a clock a partition) clocks. It is derived for those
	// classes only. A V100's measured shuffle rate a thread is 0.55 of what
	// the same arithmetic gives, so the crossbar holds a subgroup longer than
	// its throughput implies and nothing documents by how much; a thread's
	// share of an undocumented class is left unstated.
	alone := float64(s.Units * lanes * s.Partitions)
	for cl := range d.Rates {
		if s.PerClock[cl] <= 0 || s.ClockHz <= 0 || s.Units <= 0 {
			continue
		}
		total := s.PerClock[cl] * float64(s.Units) * s.ClockHz
		d.Rates[cl] = Rate{Total: total}
		if s.DelayClocks[cl] > 0 {
			d.Delay[cl] = s.DelayClocks[cl] / s.ClockHz
			if alone > 0 {
				d.Rates[cl].Thread = total / alone
			}
		}
	}
	return Profile{Name: s.Name, API: s.API, Arch: s.Arch, Source: "derived: " + from, Device: d}
}

// Measured is p with the memory rate a measurement of the device gave, from
// naming where it was measured: the answer for a device whose runtime states
// no clock and no bus, which a derivation can only stand a figure in for
// (tune.Store.Card).
func (p Profile) Measured(rate float64, from string) Profile {
	p.Device.Bandwidth = rate
	p.Source = "derived: " + from
	return p
}

// ClassNamed is the class a name stands for where a vendor's throughput table
// is read into these classes (backend.Arch's ops and delays): each class's
// constant without its prefix, lower-cased.
func ClassNamed(name string) (Class, bool) {
	for i := range int(NumClasses) {
		if strings.EqualFold(name, strings.TrimPrefix(className(i), "Class")) {
			return Class(i), true
		}
	}
	return 0, false
}

// Derived reports p is a derivation from stated limits rather than a
// measurement of hardware (Derive).
func (p Profile) Derived() bool { return strings.HasPrefix(p.Source, "derived") }

// The band a measured row must sit in against the memory rate a device
// states, for the row to be a measurement OF that device: no measurement
// exceeds the documented peak (rowCeiling leaves the clock the runtime
// reports its boost headroom), and the measured share of peak across the
// table's cards is 0.62 to 0.97, so a row under rowFloor of it was measured
// on different memory.
const (
	rowFloor   = 0.5
	rowCeiling = 1.05
)

// Row is the table's measurement of the hardware s states, where it holds
// one. A device that states its limits is paired with a row by those limits
// -- its API, its units, the threads its runtime says it holds resident, its
// subgroup, and a memory rate inside the band above -- never by its product
// name: two parts share a name, and the limits say which part this is.
//
// The memory rate it is paired on is the one the device STATES (its clock
// over its bus, or the host's where its memory is the host's); where nothing
// states one, the rate is not compared at all and the other limits say which
// part this is.
//
// A CPU is paired by its model, which is the only thing it states: an x86
// states its model through CPUID and no architecture, and the table's CPU
// rows carry nothing else to compare. A GPU that states no unit count is
// paired with nothing -- a name would pair it with any card of its backend --
// and is priced from what it does state, or refused (Derive).
func Row(s Stated) (Profile, bool) {
	if s.Kind == composer.DeviceCPU {
		return Known(s.Name, s.API)
	}
	if s.Units <= 0 {
		return Profile{}, false
	}
	// Only a rate the device itself states can say which part a row was
	// measured on. The figure a derivation stands in for an unstated one --
	// the host's -- is not this device's, and comparing a row against it
	// would reject every row of a card whose runtime names no memory clock.
	peak := 0.0
	if s.MemoryStated() {
		peak, _ = s.MemoryRate()
	}
	best, found := Profile{}, false
	for _, p := range hardware() {
		switch {
		case p.API != s.API || p.Device.Kind != s.Kind:
			continue
		case p.Device.Units != s.Units:
			continue
		case s.Slots > 0 && p.Device.Slots != s.Slots:
			continue
		case s.Lanes > 0 && p.Device.Lanes != s.Lanes:
			continue
		case peak > 0 && !(p.Device.Bandwidth >= rowFloor*peak && p.Device.Bandwidth <= rowCeiling*peak):
			continue
		case found && math.Abs(best.Device.Bandwidth-peak) <= math.Abs(p.Device.Bandwidth-peak):
			continue
		}
		best, found = p, true
	}
	return best, found
}

// Of is the profile the device s states is priced with: the table's
// measurement of that hardware where it holds one, which is better than any
// derivation, and otherwise the derivation from what s states. The store's
// own measurement of this very device, keyed by its identity -- and, for the
// memory rate, by the card's identity under any backend -- is ahead of both
// (tune.Store.Card). It is never a refusal: every device gets a profile.
func Of(s Stated) Profile {
	if p, ok := Row(s); ok {
		return p
	}
	return Derive(s)
}
