package backend

import "github.com/jitllm/jitllm/composer/ir"

// Architected is a Device that states the architecture its runtime names
// ("sm_70", "gfx90a"), which an architecture's documented figures are keyed
// on (ArchOf). A Device without it states none, and only what its runtime
// reports of the part is known of it.
type Architected interface{ Arch() string }

// Clocked is a Device whose runtime states the clocks and the memory bus its
// vendor documents its peak rates as: the clock its units issue at, its
// memory's clock, and the bits that memory transfers at once. Each is 0 where
// the runtime would not say, and a Device without the interface states none.
type Clocked interface {
	ClockHz() float64
	MemoryClockHz() float64
	MemoryBusBits() int
}

// Limits is what a device's runtime reports of it and its architecture's
// vendor documents of that architecture, before anything is run on it: what a
// cost estimate may price a device from without measuring it.
//
// It carries no product name for anything to be chosen by. A name states
// nothing a kernel's cost follows from, two parts of one architecture share
// one, and a table keyed on names has nothing to say about a device whose
// name is not in it.
type Limits struct {
	// API is which of PTX/SPIR-V/MSL reaches the device and Arch the
	// architecture its runtime names, "" where it names none. Name is the
	// product name, for messages: nothing is selected by it.
	API, Arch, Name string
	// Units is the multiprocessors (compute units, GPU cores) it runs
	// workgroups on, Slots the threads its runtime says it holds resident,
	// UnitThreads the threads the architecture states one unit holds,
	// GroupThreads the widest workgroup and Lanes a subgroup's width. Each is
	// 0 where neither the runtime nor the architecture states it.
	Units, Slots, UnitThreads, GroupThreads, Lanes int
	// Partitions is the scheduler partitions a unit issues from, as the
	// architecture states them: an instruction of a subgroup occupies one.
	Partitions int
	// Shared is the workgroup memory one unit holds, Regs a thread's
	// registers where a unit holds the most threads it can, and ThreadRegs
	// the registers one thread addresses at most.
	Shared, Regs, ThreadRegs int
	// GroupShared is the workgroup memory ONE workgroup may declare, 0 where
	// the device states no such limit. A device may state it and not the
	// unit's pool (Vulkan does) or the pool and not it (CUDA, Metal).
	GroupShared int
	// L1Bytes is the data cache one unit reads through, as its architecture
	// documents one (never the workgroup memory a unit holds, which is a
	// different array on every vendor but NVIDIA), and L2Bytes the device's
	// last cache as its runtime states it.
	L1Bytes, L2Bytes int64
	// ClockHz is the clock its units issue at, MemClockHz its memory's clock
	// and MemBusBits the bits its memory bus carries at once (Clocked).
	ClockHz, MemClockHz float64
	MemBusBits          int
	// Unified is a device whose memory is the host's (Unified).
	Unified bool
	// Ops is the results one unit retires a clock of each kind of
	// instruction and Delays the clocks one takes before an instruction
	// using its result issues, as the architecture's vendor documents them
	// (Arch.Ops, Arch.Delays); nil for an architecture that is not
	// described.
	Ops, Delays map[string]float64
}

// LimitsOf is what device d states of itself: what its runtime reports
// through the optional interfaces above, over the figures archs.json states
// for the architecture it names. The runtime's own answer wins wherever it
// has one -- it reports the part, the architecture describes the family.
func LimitsOf(d Device) Limits {
	l := Limits{API: d.API(), Name: d.Name(), Slots: d.Slots()}
	if a, ok := d.(Architected); ok {
		l.Arch = a.Arch()
	}
	if a, err := ArchOf(l.API, l.Arch); err == nil {
		l.UnitThreads, l.GroupThreads, l.Lanes = a.UnitThreads, a.GroupThreads, a.Lanes
		l.L1Bytes = int64(a.UnitL1)
		l.Partitions, l.Shared, l.ThreadRegs = a.SubPartitions, a.UnitShared, a.ThreadRegs
		l.Ops, l.Delays = a.Ops, a.Delays
		if a.UnitThreads > 0 {
			l.Regs = a.UnitRegs / a.UnitThreads
		}
	}
	if u, ok := d.(MultiprocessorDevice); ok {
		l.Units = u.Multiprocessors()
	}
	if s, ok := d.(SharedMemoryDevice); ok && s.SharedPerMultiprocessor() > 0 {
		l.Shared = s.SharedPerMultiprocessor()
	}
	l.GroupShared = GroupShared(d)
	if r, ok := d.(RegisterDevice); ok {
		if n := r.ThreadRegisters(); n > 0 {
			l.Regs = n
		}
		if n := r.MostThreadRegisters(); n > 0 {
			l.ThreadRegs = n
		}
	}
	if c, ok := d.(L2Device); ok && c.L2Bytes() > 0 {
		l.L2Bytes = int64(c.L2Bytes())
	}
	if c, ok := d.(Clocked); ok {
		l.ClockHz, l.MemClockHz, l.MemBusBits = c.ClockHz(), c.MemoryClockHz(), c.MemoryBusBits()
	}
	if u, ok := d.(Unified); ok {
		l.Unified = u.UnifiedMemory()
	}
	if l.Lanes == 0 {
		if ok, _ := GuaranteedLanes(d, ir.SubgroupLanes); ok {
			l.Lanes = ir.SubgroupLanes
		}
	}
	return l
}
