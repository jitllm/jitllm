package engine

import (
	"fmt"
	"sync/atomic"
	"time"

	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"
)

// WithKeepFree keeps floor of the host's memory free -- bytes, or a share of
// the host's total memory as sched.HostFree reports it, resolved once when
// the instance is made -- the instance's
// page quota is what the host would give were its free memory that much
// smaller (sched.GCPlan.BudgetLeaving), under WithPageBudget's where one is
// given, and while the instance runs a watch reads the host's free memory and
// lowers the quota when another process takes it below the floor -- the
// frames evict -- and raises it back, to at most what was asked, when the
// memory returns. A card's floor is the tier's (gpu.WithKeepFree). Zero, the
// default, keeps none and starts no watch.
func WithKeepFree(floor sched.Mem) Option {
	return func(l *loadOpts) { l.opt.keepFree = floor }
}

// WithKeepFreeEvery is how often the host's watch reads its free memory;
// zero is keepFreeEvery.
func WithKeepFreeEvery(d time.Duration) Option {
	return func(l *loadOpts) { l.opt.keepEvery = d }
}

// keepFreeEvery and keepBand are the host watch's period and hysteresis, the
// tier's (gpu.keepFreeEvery, gpu.keepBand): a squeeze leaves keepBand above
// the floor and a raise waits for twice it.
const (
	keepFreeEvery = time.Second
	keepBand      = 256 << 20
)

// pageWatch is an instance's watch over the host's free memory.
type pageWatch struct {
	floor uint64
	// read is the host's free and total memory, a MemWatch's or a test's.
	read func() (free, total uint64)
	// asked is the quota the caller set (SetPageBudget), which a raise
	// never passes; 0 is no cap.
	asked                 atomic.Uint64
	reads, shrinks, grows atomic.Int64
	stop, done            chan struct{}
}

// KeepFreeStats is the host watch's reads of free memory, the quota cuts its
// floor made and the raises when the memory came back (WithKeepFree).
type KeepFreeStats struct {
	Reads, Shrinks, Grows int64
}

// KeepFreeStats is this instance's host watch's counts; zero without a floor.
func (s *Instance) KeepFreeStats() KeepFreeStats {
	k := s.pageKeep
	if k == nil {
		return KeepFreeStats{}
	}
	return KeepFreeStats{Reads: k.reads.Load(), Shrinks: k.shrinks.Load(), Grows: k.grows.Load()}
}

// keepQuota is the instance's page quota and the host's floor, in bytes:
// WithPageBudget's figure where the caller set one, else the model's plan
// (g.Budget), and under a floor what the host would give were its free memory
// floor smaller (sched.GCPlan.BudgetLeaving), under the caller's figure. A
// share of the host's total is resolved here, once, against the total the
// host reports; a share of a host that reports none is refused. A floor at
// or above the host's whole memory is refused: it is not keeping memory free
// but not running.
func keepQuota(opt modelOpts, g sched.GCPlan) (quota, floor uint64, err error) {
	asked, set := opt.pageBudget, opt.pageBudgetSet
	if opt.keepFree.Zero() && !asked.Share() {
		if set {
			return asked.Bytes, 0, nil
		}
		return g.Budget(), 0, nil
	}
	read := opt.hostFree
	if read == nil {
		read = sched.HostFree
	}
	free, total := read()
	for _, m := range []sched.Mem{opt.keepFree, asked} {
		if m.Share() && total == 0 {
			return 0, 0, fmt.Errorf("engine: the host reports no total memory, so %s of it is no figure; give it in bytes", m)
		}
	}
	quota = g.Budget()
	if set {
		quota = asked.Of(total)
	}
	floor = opt.keepFree.Of(total)
	if floor == 0 {
		return quota, 0, nil
	}
	if total > 0 && floor >= total {
		return 0, 0, fmt.Errorf("engine: keeping %.2f GiB of the host's memory free leaves it nothing: it has %.2f GiB",
			float64(floor)/(1<<30), float64(total)/(1<<30))
	}
	q := max(sat(free, floor)/10*8, 1)
	if cap := g.Cap(); cap > 0 && cap < q {
		q = cap
	}
	if b := g.Budget(); b > 0 && b < q {
		q = b
	}
	if set && quota > 0 && quota < q {
		q = quota
	}
	return q, floor, nil
}

// sat is a-b, or 0 below it.
func sat(a, b uint64) uint64 {
	if a > b {
		return a - b
	}
	return 0
}

// watchPageFloor starts the host watch over floor, in bytes, with the quota
// the caller asked.
func (s *Instance) watchPageFloor(asked, floor uint64) {
	if floor == 0 {
		return
	}
	k := &pageWatch{floor: floor, read: s.opt.hostFree, stop: make(chan struct{}), done: make(chan struct{})}
	k.asked.Store(asked)
	var w *sched.MemWatch
	if k.read == nil {
		w = sched.NewMemWatch()
		k.read = w.Read
	}
	every := s.opt.keepEvery
	if every <= 0 {
		every = keepFreeEvery
	}
	s.pageKeep = k
	go func() {
		defer close(k.done)
		if w != nil {
			defer w.Close()
		}
		t := time.NewTicker(every)
		defer t.Stop()
		for {
			select {
			case <-k.stop:
				return
			case <-t.C:
			}
			s.keepPageFloor(k)
		}
	}()
}

// keepPageFloor reads the host's free memory once and moves the quota to what
// the frames hold and the free memory past the floor and keepBand: down when
// free memory is under the floor, to a page at least; up, to at most what the
// caller asked, when that is keepBand past the quota.
func (s *Instance) keepPageFloor(k *pageWatch) {
	free, _ := k.read()
	k.reads.Add(1)
	if free == 0 {
		return
	}
	q := s.pageQuota.Load()
	t := sat(s.fr.Held()+free, k.floor+keepBand)
	switch {
	case free < k.floor:
		t = max(t, s.m.PageSize())
		if q == 0 || t < q {
			s.setPageQuota(t)
			k.shrinks.Add(1)
		}
	case free > k.floor+2*keepBand && q != 0:
		if a := k.asked.Load(); a != 0 {
			t = min(t, a)
		}
		if t > q+keepBand || t > q && t == k.asked.Load() {
			s.setPageQuota(t)
			k.grows.Add(1)
		}
	}
}

// setPageQuota is the CPU device's share of SetPageBudget: the quota its
// frames keep, the caller's own figure left as it asked.
func (s *Instance) setPageQuota(bytes uint64) {
	s.pageQuota.Store(bytes)
	s.applyQuota()
}

// stopPageFloor ends the host watch and waits for it.
func (s *Instance) stopPageFloor() {
	if k := s.pageKeep; k != nil {
		close(k.stop)
		<-k.done
		s.pageKeep = nil
	}
}

// settleSqueeze has the device page its weights to the budget a floor
// lowered, where no block can move off it (nn.Squeezer).
func (s *Instance) settleSqueeze() {
	if q, ok := s.ld.(nn.Squeezer); ok && q.Squeezed() {
		q.SettleSqueeze()
	}
}
