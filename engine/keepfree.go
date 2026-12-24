package engine

import (
	"fmt"
	"slices"
	"sync"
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
// memory returns. Instances given one PageFloor keep the floor together
// (WithPageFloor); each without one reacts to the whole shortfall. A card's
// floor is the tier's (gpu.WithKeepFree). Zero, the default, keeps none and
// starts no watch.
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
	in    *Instance
	floor uint64
	// read is the host's free and total memory, a MemWatch's or a test's.
	read func() (free, total uint64)
	// asked is the quota the caller set (SetPageBudget), which a raise
	// never passes; 0 is no cap.
	asked                 atomic.Uint64
	reads, shrinks, grows atomic.Int64
	stop, done            chan struct{}
	// set is the floor this watch keeps with the others of its PageFloor;
	// seen is the last of its plans this watch took, and gen, op and to the
	// plan's answer for it from the frames' held bytes, the quota and the
	// asked quota it read, held, quota and most (PageFloor.divide). Under
	// set.mu.
	set           *PageFloor
	seen, gen, to uint64
	op            floorOp
	// held, quota and most are PAGE bytes: a quota covers the
	// always-resident dense region too, and no squeeze can give those bytes
	// back, so the division works in the bytes it can move and dense is
	// added again when a quota is written (divide).
	held, quota, most, dense uint64
}

// floorOp is what a floor's plan asks of one instance's quota.
type floorOp int8

const (
	floorNone floorOp = iota
	floorSqueeze
	floorRaise
)

// PageFloor is the host's one floor across every instance opened with it
// (WithPageFloor): the host's free memory read once a period, and the
// shortfall below the floor, or the memory past it that came back, divided
// between the instances' page quotas (divide). Instances without one each
// react to the whole shortfall, so a process holding several models -- a
// server -- passes one to every instance it makes. The zero value is
// ready.
type PageFloor struct {
	mu      sync.Mutex
	gen     uint64
	members []*pageWatch
}

// NewPageFloor is a floor no instance keeps yet.
func NewPageFloor() *PageFloor { return &PageFloor{} }

// WithPageFloor has the instance keep its host floor (WithKeepFree) with
// every other instance f was given: one reading of the host's free memory a
// period, its shortfall given back once between them.
func WithPageFloor(f *PageFloor) Option {
	return func(l *loadOpts) { l.opt.pageFloor = f }
}

// caches is the members' page caches, each once. Under mu.
func (f *PageFloor) caches() []*PageCache {
	var cs []*PageCache
	for _, m := range f.members {
		if c := m.in.pc; c != nil && !slices.Contains(cs, c) {
			cs = append(cs, c)
		}
	}
	return cs
}

func (f *PageFloor) join(k *pageWatch) {
	f.mu.Lock()
	defer f.mu.Unlock()
	k.set = f
	f.members = append(f.members, k)
}

func (f *PageFloor) leave(k *pageWatch) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if i := slices.Index(f.members, k); i >= 0 {
		f.members = slices.Delete(f.members, i, i+1)
	}
}

// plan is k's part of the floor's plan: a watch that took the last plan
// reads the host's free memory for the next and divides it between every
// member; the others take what it gave them. So the host is read once a
// period however many instances keep its floor, and they together give the
// shortfall back once.
func (f *PageFloor) plan(k *pageWatch) (floorOp, uint64) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if k.seen == f.gen {
		free, _ := k.read()
		k.reads.Add(1)
		if free == 0 {
			return floorNone, 0
		}
		f.divide(free)
	}
	k.seen = f.gen
	if k.gen != f.gen {
		return floorNone, 0
	}
	return k.op, k.to
}

// divide divides the host's shortfall below its floor, or the memory past
// it, between the members' quotas, from one reading of its free memory. The
// floor is the strictest member's. Under mu.
//
// Below the floor, what the members' quotas already take below what their
// frames hold is on its way out and is not asked again; the rest, the
// shortfall and keepBand, comes off each member's held bytes in proportion
// to them, to a page at least. Past the floor and twice keepBand, the members
// whose quota is under what was asked are raised: what their quotas grant
// past what they hold is on its way in, and the rest of the free memory past
// the floor and keepBand is divided in proportion to what each lacks of what
// it asked, never past it. With one member this is the instance's own
// watch: the frames it holds and the free memory past the floor and
// keepBand.
func (f *PageFloor) divide(free uint64) {
	f.gen++
	ms := f.members
	var floor uint64
	for _, m := range ms {
		m.dense = m.in.fr.DenseHeld()
		m.held, m.quota, m.most = m.in.fr.Held(), m.pages(m.in.pageQuota.Load()), m.pages(m.asked.Load())
		m.gen, m.op, m.to = f.gen, floorNone, 0
		floor = max(floor, m.floor)
	}
	switch {
	case free < floor:
		var pending, base uint64
		for _, m := range ms {
			b := m.under()
			pending += m.held - b
			base += b
		}
		need := sat(sat(floor+keepBand, free), pending)
		// The page cache gives way first: its pages are no instance's
		// working set.
		for _, c := range f.caches() {
			need -= c.squeeze(need)
		}
		left := need
		for i, m := range ms {
			if need == 0 {
				break
			}
			b := m.under()
			share := left
			if i < len(ms)-1 && base > 0 {
				share = min(left, uint64(float64(need)*float64(b)/float64(base)))
			}
			left -= share
			if to := max(sat(b, share), m.in.m.PageSize()); m.quota == 0 || to < m.quota {
				m.op, m.to = floorSqueeze, m.total(to)
			}
		}
	case free > floor+2*keepBand:
		var claim uint64
		for _, m := range ms {
			if m.short() {
				claim += max(m.quota, m.held) - m.held
			}
		}
		avail := sat(free-floor-keepBand, claim)
		var lack uint64
		for _, m := range ms {
			if m.short() {
				lack += m.lack(avail)
			}
		}
		// The page cache grows back last: once no quota lacks anything.
		if lack == 0 && claim == 0 && avail > 0 {
			for _, c := range f.caches() {
				c.relax(avail)
			}
		}
		left, grant, capped := avail, uint64(0), false
		for i, m := range ms {
			if !m.short() || avail == 0 || lack == 0 {
				continue
			}
			b, l := max(m.quota, m.held), m.lack(avail)
			g := min(left, l)
			if avail < lack && i < len(ms)-1 {
				g = min(g, uint64(float64(avail)*float64(l)/float64(lack)))
			}
			left -= g
			to := b + g
			if m.most != 0 {
				to = min(to, m.most)
			}
			if to > m.quota {
				m.op, m.to = floorRaise, m.total(to)
				grant += to - m.quota
				capped = capped || to == m.most
			}
		}
		// A raise waits for keepBand of quota across the instances, or for
		// a member's whole asked quota, so a host at its floor does not
		// grow and shrink on every read.
		if grant <= keepBand && !capped {
			for _, m := range ms {
				if m.op == floorRaise && m.to != m.total(m.most) {
					m.op = floorNone
				}
			}
		}
	}
}

// pages is the page bytes a quota of q leaves the member: the
// always-resident dense region comes off the top (jlm.Frames.SetBudget), and
// a quota the region takes whole still leaves the one-frame floor. 0 --
// unlimited, or no cap asked -- stays 0.
func (k *pageWatch) pages(q uint64) uint64 {
	if q == 0 {
		return 0
	}
	return max(sat(q, k.dense), 1)
}

// total is the quota that leaves the member to of page bytes: to and the
// always-resident dense region, never past what the caller asked.
func (k *pageWatch) total(to uint64) uint64 {
	q := to + k.dense
	if a := k.asked.Load(); a != 0 && q > a {
		return a
	}
	return q
}

// under is what the member's frames hold within its quota, as divide read
// them: a quota of 0 is none.
func (k *pageWatch) under() uint64 {
	if k.quota == 0 {
		return k.held
	}
	return min(k.held, k.quota)
}

// short reports that the member's quota is below what was asked of it: a
// raise could give it more.
func (k *pageWatch) short() bool { return k.quota != 0 && (k.most == 0 || k.quota < k.most) }

// lack is what the member's quota, or the frames past it, lack of what was
// asked; a member asked no cap lacks all of avail.
func (k *pageWatch) lack(avail uint64) uint64 {
	if k.most == 0 {
		return avail
	}
	return sat(k.most, max(k.quota, k.held))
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
func keepQuota(opt modelOpts, g sched.GCPlan, cached uint64) (quota, floor uint64, err error) {
	asked, set := opt.pageBudget, opt.pageBudgetSet
	if opt.keepFree.Zero() && !asked.Share() {
		if set {
			return asked.Bytes, 0, nil
		}
		return g.BudgetPlus(cached), 0, nil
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
	quota = g.BudgetPlus(cached)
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
	q := max(sat(free+cached, floor)/10*8, 1)
	if cap := g.Cap(); cap > 0 && cap < q {
		q = cap
	}
	if b := g.BudgetPlus(cached); b > 0 && b < q {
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
// the caller asked, keeping it with the instances of WithPageFloor's set or
// alone.
func (s *Instance) watchPageFloor(asked, floor uint64) {
	if floor == 0 {
		return
	}
	k := &pageWatch{in: s, floor: floor, read: s.opt.hostFree, stop: make(chan struct{}), done: make(chan struct{})}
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
	set := s.opt.pageFloor
	if set == nil {
		set = NewPageFloor()
	}
	set.join(k)
	s.pageKeep = k
	go func() {
		defer close(k.done)
		defer set.leave(k)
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

// keepPageFloor moves the quota as the floor's plan asks (PageFloor.plan):
// down when the host's free memory is under the floor; up, to at most what
// the caller asked, when the memory came back.
func (s *Instance) keepPageFloor(k *pageWatch) {
	switch op, to := k.set.plan(k); op {
	case floorSqueeze:
		s.setPageQuota(to)
		k.shrinks.Add(1)
	case floorRaise:
		s.setPageQuota(to)
		k.grows.Add(1)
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
