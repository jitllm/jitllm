package server

import (
	"context"
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/format/npz"
)

// Motions: a motion from a motion denoiser's container, the arrays
// `jitllm motion` writes for the same request.
//
// A request is a motion session of the model's pool (engine.Session): its
// text encoded once by the instance's text model and its noise drawn when
// it begins, then its denoising steps run beside every other motion request
// of the model's -- one step of each a pass, each at its own step -- until
// its last, a request that arrives meanwhile joining at the next pass and a
// cancelled one leaving at it.

// MotionOptions is Motion's input.
type MotionOptions struct {
	// Model is a loaded model's id, or the file name it was loaded from.
	Model string
	Text  string
	// Frames is the motion's length; zero is Seconds at the container's
	// frame rate, and Seconds zero the publisher's five.
	Frames  int
	Seconds float64
	// Steps zero is the container's default; CFG nil its guidance weights.
	Steps       int
	Seed        uint32
	CFG         []float32
	Heading     float32
	EveryWindow bool
	// Progress, where set, is told the steps run and the steps in all after
	// each step.
	Progress func(done, total int)
}

// MotionResult is the motion as the motion file's arrays.
type MotionResult struct {
	ModelID        string
	Frames, Joints int
	FPS            int
	Arrays         []npz.Array
	Took           time.Duration
}

// motionSeconds is a motion's length where the request states none, the
// publisher's default.
const motionSeconds = 5

// Motion makes o's motion through a motion session of the model's pool,
// its steps shared with every other motion request of the model's.
func (e *Engine) Motion(ctx context.Context, o MotionOptions) (*MotionResult, error) {
	lm, err := e.resolveModel(o.Model)
	if err != nil {
		return nil, err
	}
	v := lm.m.Container.Vision()
	if v == nil || v.Motion == nil {
		return nil, fmt.Errorf("%w: model %q is not a motion model: its container states no motion denoiser", ErrInvalid, lm.id)
	}
	frames := o.Frames
	if frames == 0 {
		s := o.Seconds
		if s == 0 {
			s = motionSeconds
		}
		frames = int(math.Round(s * float64(v.Motion.FPS)))
	}
	if frames < 2 || frames > int(v.Motion.MaxFrames) {
		return nil, fmt.Errorf("%w: a motion of %d frames, and model %q makes 2 to %d", ErrInvalid, frames, lm.id, v.Motion.MaxFrames)
	}
	if o.Steps < 0 || o.Steps > int(v.Motion.Steps) {
		return nil, fmt.Errorf("%w: %d denoising steps, and model %q's schedule has 1 to %d", ErrInvalid, o.Steps, lm.id, v.Motion.Steps)
	}
	if o.CFG != nil && len(o.CFG) != 2 {
		return nil, fmt.Errorf("%w: %d guidance weights, and a motion takes the text's and the constraint's", ErrInvalid, len(o.CFG))
	}
	t0 := time.Now()
	lm.attachMu.RLock()
	sess, err := lm.pool.NewMotionSession()
	lm.attachMu.RUnlock()
	if err != nil {
		return nil, err
	}
	defer sess.Close()
	req := engine.MotionRequest{Text: o.Text, Frames: frames, Steps: o.Steps, Seed: o.Seed, CFG: o.CFG, Heading: o.Heading, EveryWindow: o.EveryWindow}
	if err := sess.BeginMotion(ctx, req); err != nil {
		return nil, err
	}
	j := &motionJob{sess: sess, ctx: ctx, progress: o.Progress, done: make(chan struct{})}
	lm.motionQueued(j)
	<-j.done
	if j.err != nil {
		return nil, j.err
	}
	rows, err := sess.Motion(ctx)
	if err != nil {
		return nil, err
	}
	return &MotionResult{ModelID: lm.id, Frames: rows.Frames, Joints: rows.Joints, FPS: int(v.Motion.FPS), Arrays: rows.Arrays(), Took: time.Since(t0)}, nil
}

// motionJob is one request's motion session waiting in the model's motion
// queue: done is closed once its last step has run, or err says why not.
type motionJob struct {
	sess     *engine.Session
	ctx      context.Context
	progress func(done, total int)
	err      error
	done     chan struct{}
}

// motionQueue is a model's motion requests: those waiting to join the
// steps, and whether a loop runs them.
type motionQueue struct {
	mu      sync.Mutex
	jobs    []*motionJob
	running bool
}

// motionQueued puts j in the model's motion queue, the request that finds
// no loop running leading one.
func (lm *LoadedModel) motionQueued(j *motionJob) {
	q := &lm.motQ
	q.mu.Lock()
	q.jobs = append(q.jobs, j)
	lead := !q.running
	q.running = true
	q.mu.Unlock()
	if lead {
		go lm.motionLoop()
	}
}

// motionLoop runs the model's motion requests a step of each at a time,
// on the instance each one's iterate lease names: the requests that joined
// since the last pass join, a request whose context has ended or whose
// last step has run leaves; it ends when none is left.
func (lm *LoadedModel) motionLoop() {
	q := &lm.motQ
	var active []*motionJob
	var ss []*engine.Session
	finish := func(j *motionJob, err error) {
		j.err = err
		close(j.done)
	}
	for {
		q.mu.Lock()
		active = append(active, q.jobs...)
		q.jobs = q.jobs[:0]
		if len(active) == 0 {
			q.running = false
			q.mu.Unlock()
			return
		}
		q.mu.Unlock()
		kept := active[:0]
		for _, j := range active {
			if err := j.ctx.Err(); err != nil {
				finish(j, err)
				continue
			}
			kept = append(kept, j)
		}
		active = kept
		for len(kept) > 0 {
			in := kept[0].sess.Lease().Instance
			ss = ss[:0]
			rest := kept[:0:0]
			var group []*motionJob
			for _, j := range kept {
				if j.sess.Lease().Instance == in {
					ss = append(ss, j.sess)
					group = append(group, j)
				} else {
					rest = append(rest, j)
				}
			}
			err := in.StepMotions(ss)
			for _, j := range group {
				if err != nil {
					finish(j, err)
					continue
				}
				d, n := j.sess.MotionProgress()
				if j.progress != nil {
					j.progress(d, n)
				}
				if d == n {
					finish(j, nil)
				}
			}
			kept = rest
		}
		left := active[:0]
		for _, j := range active {
			select {
			case <-j.done:
			default:
				left = append(left, j)
			}
		}
		active = left
	}
}
