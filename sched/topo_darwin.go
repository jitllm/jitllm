//go:build darwin

package sched

import (
	"runtime"
	"sync"
	"syscall"
)

// Apple Silicon reports its clusters through perflevel sysctls: level 0 is the
// performance cluster, level 1 the efficiency one.
//
// The indices are placeholders, not CPU ids: macOS exposes no processor
// affinity, and QoS schedules busy default-class threads on performance cores.
// Dynamic chunk claiming lets a thread that lands on an E-core simply claim
// fewer chunks.
//
// They are read ONCE. The counts are hardware and macOS narrows them by no
// affinity mask, so nothing can change them while the process runs, while a
// read is two sysctls and a slice -- five heap allocations a call, which a
// served prefill was paying on every chunk (engine/device/cpu's
// BeginPrefillE and Pool.Max, through QoS.CanSplitE's ECores) where a warm
// step allocates nothing (AGENTS.md RULE 2f). The slices are the host's own
// and nothing writes them: each one's length is its capacity, so a caller
// that appends (coreSet) copies it.
func (m machine) pCores() []int { return clusters().p }

func (m machine) eCores() []int { return clusters().e }

// smtSiblings has nothing to add: no Apple Silicon core is SMT.
func (m machine) smtSiblings() []int { return m.pCores() }

// cluster is the performance and efficiency cores' placeholder indices.
type cluster struct{ p, e []int }

// clusters reads the perflevel sysctls at its first call and holds what they
// said; see machine.pCores.
var clusters = sync.OnceValue(func() cluster {
	p := seq(perfLevel(0, runtime.NumCPU()))
	e := make([]int, perfLevel(1, 0))
	for i := range e {
		e[i] = len(p) + i
	}
	return cluster{p: p, e: e}
})

func perfLevel(level, dflt int) int {
	name := "hw.perflevel0.physicalcpu"
	if level == 1 {
		name = "hw.perflevel1.physicalcpu"
	}
	if v, err := syscall.SysctlUint32(name); err == nil && v > 0 {
		return int(v)
	}
	return dflt
}

// coreSource says where the pool's CPUs came from, for a report.
func (m machine) coreSource() string { return "perflevel sysctls" }
