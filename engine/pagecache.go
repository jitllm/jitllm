package engine

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"
)

// PageCache is the process's host page cache (jlm.PageCache): one per
// process, made by the front end and passed to every instance it opens
// (WithPageCache), whatever devices each lists. It keeps the pages no
// instance retains -- a card's blocks, an instance's evictions, a closed
// instance's working set -- by their heat, within its size, and gives way
// to the instances' page-ins and to the host's floor before either gives
// way. Its size is resizable at run time (SetSize). An instance opened
// without one has a private one per model, at the default size.
type PageCache struct {
	jc *jlm.PageCache
	mu sync.Mutex
	// size is the asked size, half the heat's half-life, and floorCap what
	// a host floor squeezed the cache to (math.MaxUint64: none).
	size     sched.Mem
	half     time.Duration
	floorCap uint64
	// insts is every instance opened with the cache, for the devices'
	// reservations and the plan the ceiling is read under.
	insts map[*Instance]struct{}
	// running says the maintenance tick runs; stop ends it.
	running    bool
	stop, done chan struct{}
	lastHalve  time.Time
	// resv is update's scratch: the devices' reservers seen, each once.
	resv []nn.HostReserver
	// askMu makes deviceHolds' walk one at a time; ask and segs are its
	// scratch, the instances over a file and their segments' instances, so
	// the residency hook allocates nothing per page.
	askMu     sync.Mutex
	ask, segs []*Instance
	// watch reads the host's free memory for update without allocating;
	// watchMu makes its reads one at a time.
	watchMu sync.Mutex
	watch   *sched.MemWatch
	// ceiling and total, a test's, replace the host's weight budget and
	// total memory.
	ceiling func(ours uint64) uint64
	total   func() uint64
}

// DefaultHalfLife is how long a page's heat takes to halve.
const DefaultHalfLife = time.Minute

// cacheEvery is the maintenance tick's period: the ceiling read again,
// the heat halved when a half-life has passed. The keep-free watch's.
const cacheEvery = keepFreeEvery

// NewPageCache is a host page cache of size: bytes, a share of the host's
// memory, sched.Auto() -- the room the host's weight budget grants and
// nothing holds -- or zero for none, which is the pager as it was before
// the cache.
func NewPageCache(size sched.Mem) *PageCache {
	c := &PageCache{jc: jlm.NewPageCache(0), size: size, half: DefaultHalfLife, floorCap: math.MaxUint64}
	c.jc.SetSize(c.resolve())
	// The residency hook goes in with the cache, not with the first read
	// ahead: a read ahead without it spends host bytes on the pages the
	// cards hold, which are the hottest there are (RULE 11d -- a probe
	// wired to nothing is worse than no probe).
	c.jc.SetElsewhere(c.deviceHolds)
	return c
}

// deviceHolds is the cache's residency hook (jlm.PageCache.SetElsewhere):
// whether a device holds page p of f, so a read ahead passes over it. It is
// asked off any token's path, on the cache's own read-ahead goroutine.
//
// The instances over f answer: each is asked under its own lock, the cache's
// released first, so a running call blocks the hook and never the other way
// round.
func (c *PageCache) deviceHolds(f *jlm.File, p int) bool {
	if f == nil {
		return false
	}
	c.askMu.Lock()
	defer c.askMu.Unlock()
	c.mu.Lock()
	c.ask = c.ask[:0]
	for s := range c.insts {
		if s.m != nil && s.m.Container == f {
			c.ask = append(c.ask, s)
		}
	}
	c.mu.Unlock()
	// A segment's blocks are placed by the instance that runs them (the
	// tower's), which is not one the cache joined: collected under its
	// parent's lock and asked under its own.
	c.segs = c.segs[:0]
	for _, s := range c.ask {
		s.With(func(in *Instance) { c.segs = in.segmentRuns(c.segs) })
	}
	c.ask = append(c.ask, c.segs...)
	for _, s := range c.ask {
		held := false
		s.With(func(in *Instance) { held = in.holdsPage(f, p) })
		if held {
			return true
		}
	}
	return false
}

// WithPageCache opens the instance's model's pages through c, the
// process's cache, shared with every instance opened with it.
func WithPageCache(c *PageCache) Option { return func(l *loadOpts) { l.opt.pageCache = c } }

// ParsePageCache is a page cache size as a flag spells it: off (or 0),
// auto, a byte count (64G) or a share of the host's memory (25%).
func ParsePageCache(s string) (sched.Mem, error) {
	switch t := strings.ToLower(strings.TrimSpace(s)); t {
	case "", "auto":
		return sched.Auto(), nil
	case "off", "0", "0%":
		return sched.Mem{}, nil
	}
	m, err := gpu.ParseMem(s)
	if err != nil {
		return sched.Mem{}, fmt.Errorf("host page cache %q: want off, auto, bytes (64G) or a share (25%%): %w", s, err)
	}
	return m, nil
}

// resolve is the asked size in bytes for the jlm cache, under the floor's
// cap. Callers hold c.mu or own c.
func (c *PageCache) resolve() uint64 {
	var n uint64
	switch {
	case c.size.Auto:
		n = jlm.AutoSize
	case c.size.Share():
		total := uint64(0)
		if c.total != nil {
			total = c.total()
		} else {
			_, total = sched.HostFree()
		}
		n = c.size.Of(total)
	default:
		n = c.size.Bytes
	}
	return min(n, c.floorCap)
}

// SetSize resizes the cache: a smaller size evicts down to it now, the
// memory going back as each page goes (a page a reader holds at its
// release); a larger one raises the cap.
func (c *PageCache) SetSize(size sched.Mem) {
	c.mu.Lock()
	c.size = size
	n := c.resolve()
	c.mu.Unlock()
	c.jc.SetSize(n)
}

// Size is the asked size.
func (c *PageCache) Size() sched.Mem {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.size
}

// SetHalfLife is how long a page's heat takes to halve; 0 is
// DefaultHalfLife.
func (c *PageCache) SetHalfLife(d time.Duration) {
	if d <= 0 {
		d = DefaultHalfLife
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.half = d
}

// SetReadAhead says whether room the cache gains is filled with the hottest
// pages held nowhere, read behind the demanded ones.
func (c *PageCache) SetReadAhead(on bool) { c.jc.SetReadAhead(on) }

// segmentRuns appends the instances running this one's segments: a tower's
// blocks are placed by the instance that runs them, which is not one the
// cache joined. Callers hold s.mu.
func (s *Instance) segmentRuns(dst []*Instance) []*Instance {
	for i := range s.encoders {
		if r := s.encoders[i].run; r != nil && r.s != nil && r.s != s {
			dst = append(dst, r.s)
		}
	}
	return dst
}

// holdsPage reports a device of this instance holding page p of f, its
// model's container: every block of its range reading the page placed on a
// device that took the host page back (nn.HostPageReleaser), and, for an
// expert page, that device holding the block's routed bank
// (nn.ExpertHolder). They are the two questions releasePlacedPage asks
// before the host gives the page up, asked the other way round -- from a
// page to its blocks (jlm.File.WeightsPage) rather than from a block to its
// pages. Callers hold s.mu.
func (s *Instance) holdsPage(f *jlm.File, p int) bool {
	wp := f.WeightsPage(p)
	if wp < 0 {
		return false
	}
	ld := s.dev()
	if ld == nil {
		return false
	}
	rel, ok := ld.(nn.HostPageReleaser)
	if !ok {
		return false
	}
	eh, _ := ld.(nn.ExpertHolder)
	if wp != p && eh == nil {
		return false
	}
	readers := 0
	for li := s.lo; li < s.hi; li++ {
		if f.PageOf(li) != wp {
			continue
		}
		readers++
		if !s.devAt(li) || !rel.ReleasesHostPage(li) {
			return false
		}
		if wp != p && !eh.HoldsExperts(li) {
			return false
		}
	}
	return readers > 0
}

// PageCacheStats is the cache's figures: its asked size, its pools
// (jlm.PoolStats, the host's first), its counts, and the heat's half-life
// with the coldest page it holds and the hottest it does not, in uses a
// second.
type PageCacheStats struct {
	Size     sched.Mem
	Pools    []jlm.PoolStats
	Counts   jlm.CacheStats
	HalfLife time.Duration
	// ColdestHeld and HottestOut are heats in uses a second; HottestOut
	// counts pages in no host memory.
	ColdestHeld, HottestOut float64
}

// Stats is the cache's figures now.
func (c *PageCache) Stats() PageCacheStats {
	c.mu.Lock()
	st := PageCacheStats{Size: c.size, HalfLife: c.half}
	c.mu.Unlock()
	st.Pools, st.Counts = c.jc.Pools(), c.jc.Stats()
	cold, hot := c.jc.HeatRange()
	// A count halved every half-life h holds rate*h/ln 2 uses at a steady
	// rate.
	per := st.HalfLife.Seconds() / math.Ln2
	st.ColdestHeld, st.HottestOut = float64(cold)/per, float64(hot)/per
	return st
}

// Held is the bytes the cache holds, every pool's.
func (c *PageCache) Held() uint64 { return c.jc.Held() }

// Cache is the jlm cache beneath c.
func (c *PageCache) Cache() *jlm.PageCache { return c.jc }

// Close stops the cache's tick and settler. Every instance and model it
// serves is closed first.
func (c *PageCache) Close() {
	c.mu.Lock()
	running, stop, done := c.running, c.stop, c.done
	c.running = false
	c.mu.Unlock()
	if running {
		close(stop)
		<-done
	}
	c.watchMu.Lock()
	if c.watch != nil {
		c.watch.Close()
		c.watch = nil
	}
	c.watchMu.Unlock()
	c.jc.Close()
}

// pageCacheOf is the cache an instance of m pages through: the caller's,
// or m's private one, made at the default size the first time.
func pageCacheOf(opt modelOpts, m *model.Model) *PageCache {
	if opt.pageCache != nil {
		return opt.pageCache
	}
	return m.Container.Private(func() any { return NewPageCache(sched.Auto()) }).(*PageCache)
}

// framesOf is m's frames through c: the cache's view, the frames themselves
// made the first time.
func (c *PageCache) framesOf(m *model.Model) func(...jlm.FramesOption) (*jlm.Frames, error) {
	return func(...jlm.FramesOption) (*jlm.Frames, error) { return c.jc.Frames(m.Container, m.NewFrames) }
}

// join counts s among the cache's instances and starts the tick.
func (c *PageCache) join(s *Instance) {
	c.mu.Lock()
	if c.insts == nil {
		c.insts = map[*Instance]struct{}{}
	}
	c.insts[s] = struct{}{}
	// One reserver an instance at most: the tick never grows it.
	c.resv = slices.Grow(c.resv[:0], len(c.insts))
	start := !c.running
	if start {
		c.running = true
		c.stop, c.done = make(chan struct{}), make(chan struct{})
		c.lastHalve = time.Now()
		go c.tick(c.stop, c.done)
	}
	c.mu.Unlock()
	c.update()
}

// leave is s gone.
// setReserver is s.sysRes set to r under the cache's lock: the tick reads
// every joined instance's (update).
func (c *PageCache) setReserver(s *Instance, r nn.HostReserver) {
	c.mu.Lock()
	s.sysRes = r
	c.mu.Unlock()
}

func (c *PageCache) leave(s *Instance) {
	c.mu.Lock()
	delete(c.insts, s)
	c.mu.Unlock()
}

func (c *PageCache) tick(stop, done chan struct{}) {
	defer close(done)
	t := time.NewTicker(cacheEvery)
	defer t.Stop()
	for {
		select {
		case <-stop:
			return
		case <-t.C:
		}
		c.update()
		// Nothing left to keep: the tick ends, and the next instance starts
		// it again (join).
		c.mu.Lock()
		if len(c.insts) == 0 && c.jc.Cores() == 0 {
			c.running = false
			c.mu.Unlock()
			return
		}
		c.mu.Unlock()
	}
}

// update reads the host's weight budget again -- the ceiling the cache
// gives way below, with the bytes the process's weights hold counted as
// available -- and the devices' reservations, and halves the heat once a
// half-life has passed.
func (c *PageCache) update() { c.updateWith(false) }

// opening reads the ceiling for an instance of m about to read its first
// page: an auto size under an unknown ceiling holds nothing, so a page its
// open reads and lets go (a card's upload, a preload) would be read again.
func (c *PageCache) opening(m *model.Model) { c.updateWith(m.Gc.OnHeap) }

func (c *PageCache) updateWith(onHeap bool) {
	c.mu.Lock()
	var reserved uint64
	plan := sched.GCPlan{OnHeap: onHeap}
	c.resv = c.resv[:0]
	for s := range c.insts {
		plan.OnHeap = plan.OnHeap || s.m.Gc.OnHeap
		if r := s.sysRes; r != nil && !slices.Contains(c.resv, r) {
			c.resv = append(c.resv, r)
			reserved += r.HostReserved()
		}
	}
	halve := time.Since(c.lastHalve) >= c.half
	if halve {
		c.lastHalve = time.Now()
	}
	ceil := c.ceiling
	c.mu.Unlock()
	held, inst := c.jc.HostFigures()
	ours := held + inst + reserved
	var ceiling uint64
	if ceil != nil {
		ceiling = ceil(ours)
	} else if free := c.hostFree(); free > 0 {
		ceiling = plan.BudgetOf(free + ours)
	} else {
		ceiling = plan.BudgetPlus(ours)
	}
	c.jc.SetCeiling(ceiling, reserved)
	if halve {
		c.jc.Halve()
	}
}

// hostFree is the host's free memory now, 0 where the platform has no watch.
func (c *PageCache) hostFree() uint64 {
	c.watchMu.Lock()
	defer c.watchMu.Unlock()
	if c.watch == nil {
		c.watch = sched.NewMemWatch()
	}
	free, _ := c.watch.Read()
	return free
}

// squeeze takes up to need bytes off the cache for the host's floor, before
// any instance's quota gives way, and returns what it took.
func (c *PageCache) squeeze(need uint64) uint64 {
	held := c.jc.Held()
	take := min(need, held)
	if take == 0 {
		return 0
	}
	c.mu.Lock()
	c.floorCap = held - take
	n := c.resolve()
	c.mu.Unlock()
	c.jc.SetSize(n)
	return take
}

// relax gives the cache room back past a floor, once no instance's quota
// lacks any: grows last.
func (c *PageCache) relax(avail uint64) {
	c.mu.Lock()
	if c.floorCap == math.MaxUint64 {
		c.mu.Unlock()
		return
	}
	if c.floorCap+avail < c.floorCap || c.floorCap+avail >= jlm.AutoSize-1 {
		c.floorCap = math.MaxUint64
	} else {
		c.floorCap += avail
	}
	n := c.resolve()
	c.mu.Unlock()
	c.jc.SetSize(n)
}

// useBlocks counts n rows run through the instance's blocks as their
// pages' heat: a use of every text block page, or of every prediction
// block page for an instance over prediction blocks. A tower's pages count
// a picture each (encodePicture).
func (s *Instance) useBlocks(n int) {
	switch {
	case s.predicting:
		s.fr.Drafts(n)
	case s.lo < s.m.Cfg.NLayer:
		s.fr.Tokens(n)
	}
}

// markPredicting marks an instance over prediction blocks, and their pages
// as used once a draft step.
func (s *Instance) markPredicting() {
	if s.hi <= s.lo || s.layer(s.lo).Mtp == nil || s.m.Container == nil {
		return
	}
	s.predicting = true
	for li := s.lo; li < s.hi; li++ {
		p := s.m.Container.PageOf(li)
		s.fr.MarkPredicting(p, p+1)
	}
}

// PageCache is the cache the instance pages through.
func (s *Instance) PageCache() *PageCache { return s.pc }

// String is the cache's status line: each pool's size and bytes held, the
// pages it served and read, and the heat that ranks them.
func (st PageCacheStats) String() string {
	gib := func(n uint64) float64 { return float64(n) / (1 << 30) }
	var b strings.Builder
	fmt.Fprintf(&b, "host page cache %s", st.Size)
	for _, p := range st.Pools {
		where := p.Loc.Device
		if where == "" {
			where = "host"
		}
		fmt.Fprintf(&b, "; %s %.2f of %.2f GiB held", where, gib(p.Held), gib(p.Effective))
		if p.Locked > 0 {
			fmt.Fprintf(&b, " (%.2f locked)", gib(p.Locked))
		}
	}
	c := st.Counts
	fmt.Fprintf(&b, "; %d hit(s) %.2f GiB, %d read(s) %.2f GiB, %.2f GiB read again; %d admitted, %d refused, %d evicted",
		c.Hits, float64(c.HitBytes)/(1<<30), c.Misses, float64(c.MissBytes)/(1<<30), float64(c.RereadBytes)/(1<<30),
		c.Admitted, c.Refused, c.Evicted)
	if c.ReadAhead > 0 || c.ReadAheadElsewhere > 0 {
		fmt.Fprintf(&b, ", %d read ahead, %d passed over as a device's", c.ReadAhead, c.ReadAheadElsewhere)
	}
	fmt.Fprintf(&b, "; heat half-life %s, coldest held %.2f/s, hottest out %.2f/s", st.HalfLife, st.ColdestHeld, st.HottestOut)
	return b.String()
}
