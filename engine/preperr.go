package engine

import (
	"time"

	"github.com/jitllm/jitllm/nn"
)

// prepErr is the first error a device of the instance's routes met preparing
// what it was offered (nn.PrepReporter), nil for none.
func (s *Instance) prepErr() error {
	for _, p := range s.places {
		if r, ok := p.(nn.PrepReporter); ok {
			if err := r.PrepErr(); err != nil {
				return err
			}
		}
	}
	return nil
}

// notePrep tells the device whose memory holds the history that preparing it
// failed: the history's arenas are the device's that runs the lanes.
func (s *Instance) notePrep(err error) {
	if n, ok := s.places[routeLanes].(nn.PrepNoter); ok {
		n.NotePrep(err)
	}
}

// storage is the history storage of the device whose memory holds the
// sessions' history: the lanes' device's.
func (s *Instance) storage() nn.HistoryStorage {
	return s.places[routeLanes].(nn.HistoryStorage)
}

// setSpinning tells each device whether the step read from storage.
func (s *Instance) setSpinning(on bool) {
	for _, p := range s.places {
		if sp, ok := p.(nn.Spinner); ok {
			sp.SetSpinning(on)
		}
	}
}

// spinFrom opens a step's choice of how the devices' idle workers wait for
// the next one (spinAfter): the pages its frames have faulted in so far, and
// no wait yet between its card's calls to the CPU device.
func (s *Instance) spinFrom() int64 {
	s.crossGap, s.crossEnd = 0, time.Time{}
	in, _ := s.fr.Faults()
	return in
}

// spinAfter is that choice once the step has run: a step that faulted
// nothing in spins, across the longest wait between its card's calls
// (spinAcross), and one that did parks.
func (s *Instance) spinAfter(in0 int64) {
	in1, _ := s.fr.Faults()
	s.setSpinning(in1 == in0)
	if in1 == in0 {
		s.spinAcross()
	}
}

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

// spinAcross has each device's idle workers spin across the longest wait
// this token measured between its card's calls to the CPU device, a quarter
// over for the next token's tail: a worker that parks there is woken at
// every call, and the wait uses no core. A token with no such calls leaves
// the pool's own budget.
func (s *Instance) spinAcross() {
	if s.crossGap <= 0 {
		return
	}
	d := s.crossGap + s.crossGap/4
	for _, p := range s.places {
		if sp, ok := p.(nn.Spinner); ok {
			sp.SpinFor(d)
		}
	}
}
