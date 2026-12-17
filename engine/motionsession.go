package engine

import (
	"context"
	"errors"
	"fmt"
)

// NewMotionSession opens a session that holds a motion request
// (BeginMotion) leased from the pool: its request-lived tensors are the
// session's, its denoiser the leased instance's. It composes nothing.
func (pl *Pool) NewMotionSession() (*Session, error) {
	in := pl.first()
	if in == nil {
		return nil, fmt.Errorf("model: no instance is served (Serve)")
	}
	sess, err := in.newMotionSession()
	if err != nil {
		return nil, err
	}
	sess.sched = pl
	return sess, nil
}

// NewMotionSession is Pool.NewMotionSession for a session leased by s's
// model's scheduler.
func (s *Instance) NewMotionSession() (*Session, error) {
	sess, err := s.newMotionSession()
	if err != nil {
		return nil, err
	}
	sess.sched = s.opt.sched
	return sess, nil
}

// newMotionSession is a session laid out as s's instance is, holding a
// motion request's state and no history.
func (s *Instance) newMotionSession() (*Session, error) {
	v := s.m.Container.Vision()
	if v == nil || v.Motion == nil {
		return nil, errors.New("model: the model has no motion denoiser")
	}
	st := newMotionState(v.Motion)
	return &Session{model: s.m, span: [2]int{s.lo, s.hi}, motion: &st}, nil
}

// iterate is Acquire for PhaseIterate, then the instance leased locked.
func (s *Session) iterate(ctx context.Context) (*Instance, *motionRun, error) {
	if s.motion == nil {
		return nil, nil, errors.New("model: the session holds no motion (NewMotionSession)")
	}
	if err := s.Acquire(ctx, PhaseIterate); err != nil {
		return nil, nil, err
	}
	in := s.lease.Instance
	s.leave(in)
	in.mu.Lock()
	mr, err := in.motionRun()
	if err != nil {
		in.mu.Unlock()
		return nil, nil, err
	}
	return in, mr, nil
}

// BeginMotion starts req in the session: its step input -- the noise drawn
// or given, the text's feature encoded once by the leased instance's text
// model, the heading, the guidance weights -- is the session's, read by
// every step and moved by nothing. It holds an iterate lease after.
func (s *Session) BeginMotion(ctx context.Context, req MotionRequest) error {
	in, mr, err := s.iterate(ctx)
	if err != nil {
		return err
	}
	defer in.mu.Unlock()
	return in.motionBeginOn(mr, s.motion, &req)
}

// MotionProgress is the steps the session's motion has run and the steps
// it takes in all.
func (s *Session) MotionProgress() (done, total int) {
	if s.motion == nil {
		return 0, 0
	}
	return s.motion.steps - 1 - s.motion.next, s.motion.steps
}

// RefineMotion runs the session's motion's denoising steps, n of them at
// most (n < 1: every one left), each under the session's iterate lease --
// which a Preempter may end between steps, and which the session then asks
// for again -- stopping between steps where ctx ends. It is MotionProgress
// after, and ctx's error where it stopped it.
func (s *Session) RefineMotion(ctx context.Context, n int) (done, total int, err error) {
	for k := 0; s.motion != nil && s.motion.next >= 0 && (n < 1 || k < n); k++ {
		if err := ctx.Err(); err != nil {
			done, total = s.MotionProgress()
			return done, total, err
		}
		in, mr, err := s.iterate(ctx)
		if err != nil {
			done, total = s.MotionProgress()
			return done, total, err
		}
		mr.group = append(mr.group[:0], s.motion)
		err = in.stepGroup(mr)
		in.mu.Unlock()
		if err != nil {
			done, total = s.MotionProgress()
			return done, total, err
		}
	}
	if s.motion == nil || s.motion.steps == 0 {
		return 0, 0, errors.New("model: the session has begun no motion (BeginMotion)")
	}
	done, total = s.MotionProgress()
	return done, total, nil
}

// StepMotions runs one denoising step of each session's motion, each at its
// own step: as many requests a pass as the denoiser's form has rows for,
// their frame counts their own, the chained blocks once over all of their
// rows, each row attending only its own window's, each request's timestep
// and schedule its own. Each
// session holds an iterate lease on s (Acquire, BeginMotion); one whose
// every step has run is passed over.
func (s *Instance) StepMotions(ss []*Session) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	mr, err := s.motionRun()
	if err != nil {
		return err
	}
	mr.group = mr.group[:0]
	for _, x := range ss {
		switch {
		case x.motion == nil || x.motion.steps == 0:
			return errors.New("model: a session that has begun no motion (BeginMotion)")
		case x.lease == nil || x.lease.Instance != s || x.lease.Phase != PhaseIterate:
			return errors.New("model: a session that holds no iterate lease on the instance")
		case x.motion.next >= 0:
			mr.group = append(mr.group, x.motion)
		}
	}
	return s.stepGroup(mr)
}

// stepGroup runs mr's group's next steps, the instance locked.
func (s *Instance) stepGroup(mr *motionRun) error {
	if len(mr.group) == 0 {
		return nil
	}
	defer s.fr.Enter()()
	return mr.stepAll(mr.group)
}

// Motion is the session's motion once every step has run: the readout of
// its last step's frames on the CPU device, the session's rows until its
// next motion.
func (s *Session) Motion(ctx context.Context) (MotionRows, error) {
	if s.motion != nil && (s.motion.steps == 0 || s.motion.next >= 0) {
		return MotionRows{}, fmt.Errorf("model: the motion has run %d of its %d steps", s.motion.steps-1-s.motion.next, s.motion.steps)
	}
	in, mr, err := s.iterate(ctx)
	if err != nil {
		return MotionRows{}, err
	}
	defer in.mu.Unlock()
	defer in.fr.Enter()()
	r, err := mr.readoutOf(s.motion)
	if err != nil {
		return MotionRows{}, err
	}
	s.motionRows = append(s.motionRows[:0], r.Rows...)
	r.Rows = s.motionRows
	return r, nil
}

// MotionBatched is how many of the instance's denoising passes have carried
// more than one motion request.
func (s *Instance) MotionBatched() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	mr, err := s.motionRun()
	if err != nil {
		return 0
	}
	return mr.batched
}
