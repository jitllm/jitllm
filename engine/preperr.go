package engine

import (
	"time"

	"github.com/jitllm/jitllm/engine/device/cpudev"
)

// prepErr is the first error the CPU device met preparing what it was
// offered, nil for none.
func (s *Instance) prepErr() error { return s.cpu.PrepErr() }

// notePrep tells the device whose memory holds the history that preparing it
// failed: the history's arenas are the device's that runs the lanes.
func (s *Instance) notePrep(err error) { s.cpu.NotePrep(err) }

// storage is the history storage of the device whose memory holds the
// sessions' history: the lanes' device's.
func (s *Instance) storage() *cpudev.Exec { return s.cpu }

// setSpinning tells the CPU device whether the step read from storage.
func (s *Instance) setSpinning(on bool) { s.cpu.SetSpinning(on) }

// crossCall is a call a card makes to the CPU device inside a step starting:
// the time since the last one returned (crossReturned) is the card's, and the
// longest of a token's is the wait its workers spin across (spinAcross).
func (s *Instance) crossCall() {
	if !s.crossEnd.IsZero() {
		s.crossGap = max(s.crossGap, time.Since(s.crossEnd))
	}
}

// crossReturned is the call crossCall noted returning.
func (s *Instance) crossReturned() { s.crossEnd = time.Now() }

// spinAcross has the CPU device's idle workers spin across the longest wait
// this token measured between its card's calls to the CPU device, a quarter
// over for the next token's tail: a worker that parks there is woken at
// every call, and the wait uses no core. A token with no such calls leaves
// the pool's own budget.
func (s *Instance) spinAcross() {
	if d := s.spinWait(); d > 0 {
		s.cpu.SpinFor(d)
	}
}

// spinWait is the wait spinAcross spins across, 0 for none.
func (s *Instance) spinWait() time.Duration {
	if s.crossGap <= 0 {
		return 0
	}
	return s.crossGap + s.crossGap/4
}
