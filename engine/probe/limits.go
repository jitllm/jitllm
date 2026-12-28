package probe

import (
	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/engine/cost"
)

// Stated is device d as the estimator identifies it: what its runtime
// reports of it and what its architecture's vendor documents
// (backend.LimitsOf), read into the classes an estimate counts instructions
// in. host is the host's profile, which a device whose memory IS the host's
// is priced from; nil where none is held.
//
// Nothing here is the device's product name: the name is carried for
// messages only (cost.Stated).
func Stated(d backend.Device, host *cost.Device) cost.Stated {
	l := backend.LimitsOf(d)
	s := cost.Stated{
		API: l.API, Arch: l.Arch, Name: GPUName(d), Kind: composer.DeviceGPU,
		Units: l.Units, Slots: l.Slots, UnitThreads: l.UnitThreads, Lanes: l.Lanes,
		Partitions: l.Partitions, Shared: l.Shared, GroupShared: l.GroupShared, Regs: l.Regs, ThreadRegs: l.ThreadRegs,
		L1Bytes: l.L1Bytes, L2Bytes: l.L2Bytes,
		ClockHz: l.ClockHz, MemClockHz: l.MemClockHz, MemBusBits: l.MemBusBits,
		Unified: l.Unified, Host: host,
	}
	for name, v := range l.Ops {
		if cl, ok := cost.ClassNamed(name); ok {
			s.PerClock[cl] = v
		}
	}
	for name, v := range l.Delays {
		if cl, ok := cost.ClassNamed(name); ok {
			s.DelayClocks[cl] = v
		}
	}
	return s
}
