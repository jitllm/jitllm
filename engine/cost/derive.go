package cost

import (
	"fmt"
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
// rate where the device's memory IS the host's. 0 and "" where nothing
// states it.
//
// Neither figure is the rate a kernel reaches, and they miss it from
// opposite sides. A documented peak is a ceiling: the table's cards measure
// 0.62 to 0.97 of theirs. The host's rate is a floor for a device sharing
// its memory: an M4's GPU reads 94 GB/s of the same DRAM its cores read 74
// GB/s of, and nothing states a GPU's share of a shared bus.
func (s Stated) MemoryRate() (float64, string) {
	if s.MemClockHz > 0 && s.MemBusBits > 0 {
		return s.MemClockHz * float64(s.MemBusBits) / 8 * 2, "its memory clock over its bus"
	}
	if s.Unified && s.Host != nil && s.Host.Bandwidth > 0 {
		return s.Host.Bandwidth, "the host's memory, which it shares"
	}
	return 0, ""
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
// It refuses a device that states too little to be priced at all, naming
// each figure nothing states and the command that measures the device
// instead: an estimate resting on a number no device states would be a guess
// wearing a measurement's clothes.
func Derive(s Stated) (Profile, error) {
	threads := s.Threads()
	rate, from := s.MemoryRate()
	var missing []string
	if threads <= 0 {
		missing = append(missing, "resident threads (its units, and the threads a unit holds)")
	}
	if s.Lanes <= 0 {
		missing = append(missing, "subgroup width")
	}
	if rate <= 0 {
		missing = append(missing, "memory rate (neither a memory clock over a bus, nor a host whose memory it shares)")
	}
	if len(missing) > 0 {
		return Profile{}, fmt.Errorf("cost: %s states no %s, so it cannot be priced without measuring it (%s)",
			s.where(), strings.Join(missing, ", and no "), HardwareCommand)
	}
	d := Device{
		Device: composer.Device{
			Kind: s.Kind, Slots: threads, Lanes: s.Lanes, Units: s.Units,
			Regs: s.Regs, ThreadRegs: s.ThreadRegs, Shared: s.Shared,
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
	alone := float64(s.Units * s.Lanes * s.Partitions)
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
	return Profile{Name: s.Name, API: s.API, Source: "derived: " + from, Device: d}, nil
}

// where names the device a refusal is about: its architecture where it
// states one, its name beside it.
func (s Stated) where() string {
	what := s.API
	if s.Arch != "" {
		what += " " + s.Arch
	}
	if s.Name != "" {
		what += " (" + s.Name + ")"
	}
	return what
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
	peak, _ := s.MemoryRate()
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
// own measurement of this very device, keyed by its identity, is ahead of
// both (tune.Store.Card).
func Of(s Stated) (Profile, error) {
	if p, ok := Row(s); ok {
		return p, nil
	}
	return Derive(s)
}
