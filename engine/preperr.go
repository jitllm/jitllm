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

// hostCall is a call a card makes to the CPU device inside a step starting:
// the time since the last one returned (hostReturned) is the card's, and the
// longest of a token's is the wait its workers spin across (spinAcross).
func (s *Instance) hostCall() {
	if !s.hostEnd.IsZero() {
		s.hostGap = max(s.hostGap, time.Since(s.hostEnd))
	}
}

// hostReturned is the call hostCall noted returning.
func (s *Instance) hostReturned() { s.hostEnd = time.Now() }

// spinAcross has each device's idle workers spin across the longest wait
// this token measured between its card's calls to the CPU device, a quarter
// over for the next token's tail: a worker that parks there is woken at
// every call, and the wait uses no core (on Qwen3.8-Flash-Next over a V100,
// 48 such calls a token). A token with no such calls leaves the pool's own
// budget.
func (s *Instance) spinAcross() {
	if s.hostGap <= 0 {
		return
	}
	d := s.hostGap + s.hostGap/4
	for _, p := range s.places {
		if sp, ok := p.(nn.Spinner); ok {
			sp.SpinFor(d)
		}
	}
}
