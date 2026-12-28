package gpu

import (
	"fmt"
	"runtime"
	"sort"
	"strings"
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"
)

// KeepFree is how much of each device's memory jitllm leaves free, the CPU's
// included: Every for a device Named does not name, Named by the name a
// placement calls the device ("cuda:0", "vulkan:1", "metal", "cpu").
//
// A card is one floor, whichever tiers spend it: every tier a PoolRegistry
// hands the card's pool keeps it together, its free memory read once a
// period and the shortfall, or the memory that came back, divided between
// them (Pool.planKeep). Tiers on one card without a registry share no pool,
// so each reacts to the whole shortfall: a server always passes one. A
// sibling tier (ForModel) spends its parent's pools and keeps its floors.
//
// A floor is bytes, or a share of the device's total memory (sched.Mem),
// resolved once against the total the device reports when it opens. A floor
// is memory the device does not have: the budget is what the device would be
// given were its free memory that much smaller, and a maximum (-devices'
// =MAX, -vram) caps it. While the tier runs, a device whose free
// memory falls below its floor -- another process took memory -- lowers its
// budget and its blocks leave it; when free memory returns, the budget rises
// again and the blocks are offered back.
type KeepFree struct {
	Every sched.Mem
	Named map[string]sched.Mem
}

// For is the floor of the device a placement calls name.
func (k KeepFree) For(name string) sched.Mem {
	if n, ok := k.Named[DeviceName(name)]; ok {
		return n
	}
	return k.Every
}

// Host is the CPU's floor: the host memory jitllm leaves free.
func (k KeepFree) Host() sched.Mem { return k.For("cpu") }

// Zero reports that no floor is set anywhere.
func (k KeepFree) Zero() bool {
	if !k.Every.Zero() {
		return false
	}
	for _, n := range k.Named {
		if !n.Zero() {
			return false
		}
	}
	return true
}

func (k KeepFree) String() string {
	var parts []string
	if !k.Every.Zero() || len(k.Named) == 0 {
		parts = append(parts, k.Every.String())
	}
	names := make([]string, 0, len(k.Named))
	for n := range k.Named {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		parts = append(parts, n+"="+k.Named[n].String())
	}
	return strings.Join(parts, ",")
}

// ParseKeepFree reads -keep-free: one figure for every device ("2G", "10%"),
// or NAME=FLOOR entries, comma-separated ("cuda:0=2G,cpu=5%"), a bare figure
// among them being every device's that is not named. NAME is cpu or a device
// as -devices names one; FLOOR is ParseMem's, or 0. A share is of each
// device's own total, so "10%" keeps a tenth of every device free.
func ParseKeepFree(s string) (KeepFree, error) {
	var k KeepFree
	s = strings.TrimSpace(s)
	if s == "" {
		return k, nil
	}
	bare := false
	for _, raw := range strings.Split(s, ",") {
		text := strings.TrimSpace(raw)
		name, fig, named := strings.Cut(text, "=")
		if !named {
			if bare {
				return KeepFree{}, fmt.Errorf("tier: -keep-free %q: two figures for every device; name the device each is for (cuda:0=2G)", s)
			}
			n, err := parseFloor(text)
			if err != nil {
				return KeepFree{}, fmt.Errorf("tier: -keep-free %q: %w", s, err)
			}
			k.Every, bare = n, true
			continue
		}
		dev, err := floorName(name)
		if err != nil {
			return KeepFree{}, fmt.Errorf("tier: -keep-free %q: %w", s, err)
		}
		n, err := parseFloor(fig)
		if err != nil {
			return KeepFree{}, fmt.Errorf("tier: -keep-free %q: %s: %w", s, dev, err)
		}
		if k.Named == nil {
			k.Named = map[string]sched.Mem{}
		}
		if _, dup := k.Named[dev]; dup {
			return KeepFree{}, fmt.Errorf("tier: -keep-free %q names %s twice", s, dev)
		}
		k.Named[dev] = n
	}
	return k, nil
}

// parseFloor is ParseMem, where 0 (or 0%) is a floor: none, and a share is
// refused at 100%, which would leave the device nothing.
func parseFloor(s string) (sched.Mem, error) {
	t := strings.TrimSpace(s)
	switch {
	case t == "0":
		return sched.Mem{}, nil
	case t == "":
		return sched.Mem{}, fmt.Errorf("a floor needs a figure; want a number with an optional K/M/G/T, or a percent")
	}
	if p, ok := strings.CutSuffix(t, "%"); ok {
		f, err := parsePercent(s, p)
		switch {
		case err != nil:
			return sched.Mem{}, err
		case f >= 100:
			return sched.Mem{}, fmt.Errorf("keeping %q of a device free leaves it nothing; a floor is a share below 100%%", s)
		}
		return sched.Percent(f), nil
	}
	n, err := ParseBytes(s)
	if err != nil {
		return sched.Mem{}, err
	}
	return sched.Bytes(n), nil
}

// floorName is the name a floor is for, as a placement calls the device: cpu,
// or one device -devices can name.
func floorName(s string) (string, error) {
	t := strings.ToLower(strings.TrimSpace(s))
	if t == "cpu" {
		return "cpu", nil
	}
	es, err := ParseDevices(t)
	if err != nil || len(es) != 1 {
		return "", fmt.Errorf("%q names no device; want cpu or one device as -devices names it (cuda:0, vulkan:1, metal, hip:0)", s)
	}
	e := es[0]
	switch {
	case e.API == "auto" || e.API == "all" || e.API == "gpu" && !e.HasSel:
		return "", fmt.Errorf("%q names no one device; give the figure alone for every device", s)
	case e.API == "cpu":
		return "cpu", nil
	}
	return DeviceName(e.name(1)), nil
}

// WithKeepFree sets the memory each device keeps free (see KeepFree). The
// tier reads the devices' own floors; the CPU's is the engine's
// (engine.WithKeepFree), and a unified device's memory is the host's, so its
// floor applies at placement and the host's watch keeps it after.
func WithKeepFree(k KeepFree) Option { return func(o *openOpts) { o.keep = k } }

// WithKeepFreeEvery is how often the tier reads the free memory of each
// device with a floor; zero is keepFreeEvery.
func WithKeepFreeEvery(d time.Duration) Option { return func(o *openOpts) { o.keepEvery = d } }

// WithKeepFreeTicks makes the watch read at each time c delivers, taken as
// the time, instead of at a period: a caller's clock, which the squeeze's
// settle (keepSettleAfter) is measured on too. A send on an unbuffered c
// returns once the watch has finished the read before it; a closed c ends
// the reads. A sibling tier's watch reads the same c, each time driving one
// of them.
func WithKeepFreeTicks(c <-chan time.Time) Option { return func(o *openOpts) { o.keepTicks = c } }

// WithoutKeepFreeWatch applies the floors at placement and never reads free
// memory again: a gate's violation, where nothing must move.
func WithoutKeepFreeWatch() Option { return func(o *openOpts) { o.keepNoWatch = true } }

// keepFreeEvery is the watch's default period: a driver's free-memory query
// costs microseconds, and a second is well inside what another process takes
// to fill a card.
const keepFreeEvery = time.Second

// keepSettleAfter is how long a squeeze waits for a step to move blocks off
// the device before the watch pages them out itself.
const keepSettleAfter = 2 * time.Second

// keepBand is the watch's hysteresis: a squeeze leaves this much above the
// floor, and a raise waits for twice it, so a device at its floor does not
// shrink and grow on every read.
const keepBand = 256 << 20

// floorOf is the floor of the device s opened, named in the spec (=MAX/FLOOR)
// or by WithKeepFree, by the placement's name or the backend's ("cuda:1").
func floorOf(o openOpts, d backend.Device, name string, spec sched.Mem) sched.Mem {
	if !spec.Zero() {
		return spec
	}
	if name != "" {
		if n, ok := o.keep.Named[DeviceName(name)]; ok {
			return n
		}
	}
	if n, ok := o.keep.Named[deviceRef(d)]; ok {
		return n
	}
	return o.keep.Every
}

// deviceRef is the backend and ordinal a device was reached by ("cuda:1",
// "vulkan:0", "metal"), the backend and name where it reports no ordinal.
func deviceRef(d backend.Device) string {
	if o := ordinalOf(d); o >= 0 {
		return DeviceName(d.API() + ":" + fmt.Sprint(o))
	}
	return nn.BackendName(d.API()) + ":" + d.Name()
}

// keepWatch is the tier's reading of its floored devices' free memory.
type keepWatch struct {
	stop, done chan struct{}
}

// watchFloors starts the watch over every discrete device with a floor, at
// the period New was given, unless it was told not to watch.
func (g *GPU) watchFloors() {
	if g.keepOff {
		return
	}
	every := g.keepEvery
	var ds []*devTier
	for _, d := range g.devs {
		if d.floor > 0 && !unified(d.dev) {
			ds = append(ds, d)
		}
	}
	if len(ds) == 0 {
		return
	}
	if every <= 0 {
		every = keepFreeEvery
	}
	setWatched(ds, true)
	w := &keepWatch{stop: make(chan struct{}), done: make(chan struct{})}
	g.keep = w
	go func() {
		defer close(w.done)
		// A driver's free-memory query answers for the context current on
		// the calling thread (cuda.Device.Mem binds it first): the read
		// and the bind must be one thread's. The thread is never unlocked,
		// so it ends with the watch: handed back to the runtime it would
		// keep this tier's context current after the tier destroys it, and
		// the next driver call that swaps contexts there faults.
		runtime.LockOSThread()
		ticks := g.keepTicks
		if ticks == nil {
			t := time.NewTicker(every)
			defer t.Stop()
			ticks = t.C
		}
		since := make([]time.Time, len(ds))
		for {
			select {
			case <-w.stop:
				return
			case now, ok := <-ticks:
				if !ok {
					ticks = nil
					continue
				}
				for i, d := range ds {
					g.keepFloor(d, &since[i], now)
				}
			}
		}
	}()
}

// stopWatch ends the watch and waits for it.
func (g *GPU) stopWatch() {
	if w := g.keep; w != nil {
		close(w.stop)
		<-w.done
		g.keep = nil
		setWatched(g.devs, false)
	}
}

// setWatched marks ds watched or not in their pools' plans.
func setWatched(ds []*devTier, on bool) {
	for _, d := range ds {
		d.pool.keepMu.Lock()
		d.keepWatched = on && d.floor > 0
		d.pool.keepMu.Unlock()
	}
}

// keepOp is what a floor plan asks of one device.
type keepOp int8

const (
	keepNone keepOp = iota
	keepSqueeze
	keepRaise
)

// keepPlan is d's part of its card's floor plan: the budget to squeeze or
// raise d to, the card's free memory as the plan read it and the floor it
// keeps. A device that took the last plan reads the card's free memory for
// the next and divides it between every watched member of the pool; the
// others take what it gave them. So each card is read once a period
// however many tiers spend it, and the members together give back the
// shortfall once. ok is false when the read failed.
func (p *Pool) keepPlan(d *devTier) (op keepOp, to, free, floor uint64, ok bool) {
	p.keepMu.Lock()
	defer p.keepMu.Unlock()
	if d.keepSeen == p.keepGen {
		if !p.planKeep(d.dev, d.devShared) {
			return keepNone, 0, 0, 0, false
		}
		d.mu.Lock()
		d.KeepFreeReads++
		d.mu.Unlock()
	}
	d.keepSeen = p.keepGen
	if d.keepGen != p.keepGen {
		return keepNone, 0, p.keepFree, p.keepFloor, true
	}
	return d.keepOp, d.keepTo, p.keepFree, p.keepFloor, true
}

// planKeep divides the card's shortfall below its floor, or the memory past
// it, between the pool's watched members, from one reading of its free
// memory. The floor is the strictest member's; by is the device reading,
// a member whether a watch runs for it or a caller asks. Under keepMu.
//
// Below the floor, what the members' budgets already take below what they
// hold is on its way off the card and is not asked again; the rest, the
// shortfall and keepBand, comes off each member's held bytes in proportion
// to them. A squeeze planned that a member has not applied yet -- its watch
// has not read the plan, or waits for a step to end -- is on its way as one
// applied is, and is asked of it again: planned anew beside it, the
// member that applied its part would be asked the other's part too. Past the floor and twice keepBand, the members squeezed below the
// budget they opened with are raised: what their budgets already grant past
// what they hold is on its way back, and the rest of the free memory past
// the floor and keepBand is divided in proportion to what each lacks of its
// opening budget. With one member this is the device's own watch: the
// budget it holds and the free memory past the floor and keepBand.
//
// The members' holdings are read before the card's free memory, dev's
// reading: a member's lock is held for the whole of its squeeze, and free
// memory read before the plan waited for it would not show the bytes the
// squeeze gave back while the holdings do, so the plan would ask for them
// a second time. It reports false where the read failed.
func (p *Pool) planKeep(dev backend.Device, by *devShared) bool {
	p.mu.Lock()
	ms := p.keepMs[:0]
	for _, m := range p.members {
		if m.keepWatched || m == by {
			ms = append(ms, m)
		}
	}
	p.mu.Unlock()
	var floor uint64
	for _, m := range ms {
		floor = max(floor, m.floor)
		m.mu.Lock()
		m.keepUsed, m.keepLimit = m.used, m.limit
		m.mu.Unlock()
	}
	free, err := freeOf(dev)
	if err != nil {
		clear(ms)
		p.keepMs = ms
		return false
	}
	p.keepGen++
	for _, m := range ms {
		m.keepGen, m.keepOp, m.keepTo = p.keepGen, keepNone, 0
		if free >= floor || m.keepLimit <= m.keepPlanned {
			m.keepPlanned = 0
		}
	}
	p.keepFree, p.keepFloor = free, floor
	switch {
	case free < floor:
		var pending, base uint64
		for _, m := range ms {
			b := min(m.keepUsed, m.keepLimit)
			if m.keepPlanned > 0 {
				b = min(b, m.keepPlanned)
			}
			pending += m.keepUsed - b
			base += b
		}
		need := sat(sat(floor+keepBand, free), pending)
		left := need
		for i, m := range ms {
			b := min(m.keepUsed, m.keepLimit)
			if m.keepPlanned > 0 {
				b = min(b, m.keepPlanned)
			}
			share := left
			if i < len(ms)-1 && base > 0 {
				share = min(left, uint64(float64(need)*float64(b)/float64(base)))
			}
			left -= share
			switch to := max(sat(b, share), 1); {
			case need > 0 && to < m.keepLimit:
				m.keepOp, m.keepTo, m.keepPlanned = keepSqueeze, to, to
			case m.keepPlanned > 0:
				m.keepOp, m.keepTo = keepSqueeze, m.keepPlanned
			}
		}
	case free > floor+2*keepBand:
		var claim, lack uint64
		for _, m := range ms {
			if m.keepLimit < m.keepCap {
				b := max(m.keepLimit, m.keepUsed)
				claim += b - m.keepUsed
				lack += sat(m.keepCap, b)
			}
		}
		avail := sat(free-floor-keepBand, claim)
		left, grant, capped := avail, uint64(0), false
		for i, m := range ms {
			if m.keepLimit >= m.keepCap || avail == 0 || lack == 0 {
				continue
			}
			b := max(m.keepLimit, m.keepUsed)
			l := sat(m.keepCap, b)
			g := min(left, l)
			if avail < lack && i < len(ms)-1 {
				g = min(g, uint64(float64(avail)*float64(l)/float64(lack)))
			}
			left -= g
			if to := b + g; to > m.keepLimit {
				m.keepOp, m.keepTo = keepRaise, to
				grant += to - m.keepLimit
				capped = capped || to == m.keepCap
			}
		}
		// A raise waits for keepBand of budget across the card, or for a
		// member's whole opening budget, so a card at its floor does not
		// grow and shrink on every read.
		if grant <= keepBand && !capped {
			for _, m := range ms {
				if m.keepOp == keepRaise && m.keepTo != m.keepCap {
					m.keepOp = keepNone
				}
			}
		}
	}
	clear(ms)
	p.keepMs = ms
	return true
}

// keepFloor moves d's budget as its card's floor plan asks (Pool.keepPlan):
// down when the card's free memory is under the floor; up, to at most the
// budget it opened with, when the memory came back.
// A squeeze no step has moved blocks off for keepSettleAfter -- a model
// nobody is running -- pages its weights out where they are, so the floor
// holds without a token; since is when d's squeeze began, zero for none.
func (g *GPU) keepFloor(d *devTier, since *time.Time, now time.Time) {
	switch {
	case !d.squeezed.Load():
		*since = time.Time{}
	case since.IsZero():
		*since = now
	case now.Sub(*since) >= keepSettleAfter:
		g.exclusive(d, func() {
			d.mu.Lock()
			defer d.mu.Unlock()
			d.pageToBudget()
			d.squeezed.Store(false)
			d.KeepFreePaged++
		})
		*since = time.Time{}
	}
	switch op, to, free, floor, ok := d.pool.keepPlan(d); {
	case !ok:
	case op == keepSqueeze:
		g.squeeze(d, to, free, floor)
	case op == keepRaise:
		g.raise(d, to, free, floor)
	}
}

// freeOf is d's free memory as a watch reads it: without allocating where
// the backend can (backend.FreeReader).
func freeOf(d backend.Device) (uint64, error) {
	if r, ok := d.(backend.FreeReader); ok {
		free, _, err := r.FreeMem()
		return free, err
	}
	free, _, err := d.Mem()
	return free, err
}

// sat is a-b, or 0 below it.
func sat(a, b uint64) uint64 {
	if a > b {
		return a - b
	}
	return 0
}

// exclusive runs f with no step of any session on the tier.
func (g *GPU) exclusive(d *devTier, f func()) {
	g.calls.Lock()
	defer g.calls.Unlock()
	d.busy.Lock()
	defer d.busy.Unlock()
	f()
}

// squeeze lowers d's budget to target without paging: its history pools give
// back their free pages, its optional parts their room, and while it holds
// more than target it refuses the history a step reserves, so the engine
// moves its blocks off (relocation, naming the CPU or a later card) or, with
// nowhere to move them, pages them (SettleSqueeze).
func (g *GPU) squeeze(d *devTier, target, free, floor uint64) {
	g.exclusive(d, func() {
		if p := d.pool; p != nil && !p.Host() {
			p.keepLower(free, floor)
		}
		d.mu.Lock()
		defer d.mu.Unlock()
		d.setBudget(target, false)
		// The optional parts are the first room a squeeze takes, on every
		// tier alike, before any block is asked to move; then what a card
		// holding no block keeps for the blocks that come back.
		if !d.giveOptional(d.squeezeMet) && d.idleKept() {
			d.giveKept()
		}
		d.squeezed.Store(d.over())
		d.KeepFreeShrinks++
	})
}

// raise gives d back budget up to target, and the room it reports brings the
// blocks that left back (the engine's reclaim).
func (g *GPU) raise(d *devTier, target, free, floor uint64) {
	g.exclusive(d, func() {
		if p := d.pool; p != nil && !p.Host() && d.keepPool > 0 {
			p.keepLift(d.keepPool, free, floor)
		}
		d.mu.Lock()
		defer d.mu.Unlock()
		d.setBudget(target, true)
		d.squeezed.Store(d.over())
		d.KeepFreeGrows++
		d.leakFault()
	})
}

// keepLower lowers the pool's limit to what it holds and the free memory
// past the floor and keepBand, the check and the set in one step: the
// watches of every tier spending one card's pool move it at once, and a
// check made on a limit another watch has since moved would undo its move.
func (p *Pool) keepLower(free, floor uint64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if pt := max(sat(p.used+free, floor+keepBand), 1); pt < p.limit || p.limit == 0 {
		p.setLimit(pt)
	}
}

// keepLift raises the pool's limit, up to opened, to what it holds and the
// free memory past the floor and keepBand; one step, as keepLower.
func (p *Pool) keepLift(opened, free, floor uint64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if pt := min(opened, p.used+sat(free, floor+keepBand)); pt > p.limit {
		p.setLimit(pt)
	}
}

// Squeezed reports that a floor lowered a device's budget below what it
// holds and its blocks have not left yet (nn.Squeezer).
func (g *GPU) Squeezed() bool {
	for _, d := range g.devs {
		if d.squeezed.Load() {
			return true
		}
	}
	return false
}

// SettleSqueeze pages every squeezed device's weights out to its budget: the
// caller had nowhere to move its blocks (nn.Squeezer).
func (g *GPU) SettleSqueeze() {
	for _, d := range g.devs {
		if d.squeezed.Load() {
			d.settleSqueeze()
		}
	}
}

// settleSqueeze is SettleSqueeze on d, for a caller not holding d.mu.
func (d *devTier) settleSqueeze() {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.pageToBudget()
	d.squeezed.Store(false)
}

// squeezeRefuses reports, under g.mu, that a floor's squeeze still has this
// device over its budget, so a reservation refuses and the caller moves a
// block; once under, the squeeze is over. A device of a pool other devices
// spend answers for its own budget, its part of the card's shortfall
// (planKeep): the pool is over until every member has moved, and the first
// to step would give the others' parts too. The optional parts give their
// room first (giveOptional), as they do at the squeeze: no block moves while
// they hold any.
func (g *devTier) squeezeRefuses() bool {
	if !g.squeezed.Load() {
		return false
	}
	if g.squeezeMet() || g.giveOptional(g.squeezeMet) {
		g.squeezed.Store(false)
		return false
	}
	g.failRoom(fmt.Sprintf("%.2f GiB held over a %.2f GiB budget its free-memory floor left",
		float64(g.used)/(1<<30), float64(g.limit)/(1<<30)))
	return true
}

// pagesStarve reports, under g.mu, that a block placed on the card is paged
// out and its page-in finds no room even with every other page out, the
// history pools' free pages and the optional parts given back: the budget
// holds no slot to swap through (a floor's squeeze settled in place, a budget
// lowered below one). A step would fail at that block, so the reservation
// refuses for room and the caller moves blocks off the card; a caller with
// nowhere to move them meets the same refusal at the step.
func (g *devTier) pagesStarve() bool {
	var widest uint64
	for _, l := range g.layers {
		if l != nil && l.ok && l.pg != nil && !l.pg.in {
			widest = max(widest, l.pg.bytes+l.pg.round)
		}
	}
	if widest == 0 {
		return false
	}
	fits := func() bool { return sat(g.used, g.pageBytes)+widest+g.reserved()+g.slack() <= g.limit }
	if fits() {
		return false
	}
	g.kvCompact(widest, nil)
	if g.giveOptional(fits) {
		return false
	}
	g.failRoom(fmt.Sprintf("a paged-out block needs %d bytes and the budget holds no slot for it beside the %d that stay (%d of %d used)",
		widest, sat(g.used, g.pageBytes), g.used, g.limit))
	return true
}

// squeezeMet says the device holds no more than a squeeze left it: its own
// budget where other devices spend its pool, the pool's too where none does
// (squeezeRefuses). Callers hold g.mu.
func (g *devTier) squeezeMet() bool {
	return (g.shared() || g.pool.spentBeside()) && g.used <= g.limit || !g.over()
}

// DeviceRef is the name a floor finds a device by when -devices did not name
// it ("cuda:1", "vulkan:0", "metal").
func DeviceRef(d backend.Device) string { return deviceRef(d) }

// PlannedBudget is what the tier would budget device d at open, and why:
// most its maximum (zero none) and floor what it keeps free (zero none),
// shares resolved against the total d reports.
func PlannedBudget(d backend.Device, most, floor sched.Mem) (uint64, string) {
	var total uint64
	if most.Share() || floor.Share() {
		if _, t, err := d.Mem(); err == nil {
			total = t
		}
	}
	return budgetFor(d, most.Of(total), "the maximum asked", floor.Of(total), 0)
}

// BudgetFrom is PlannedBudget on a device of the named backend ("cuda",
// "vulkan", "metal") that reported free of total.
func BudgetFrom(backendName string, free, total, floor uint64) (uint64, string) {
	return budgetFrom(backendName, free, total, 0, "", floor, 0)
}

// HostFloor is the host memory jitllm keeps free under a -devices spec and
// a -keep-free: the spec's cpu=/FLOOR, else k's cpu figure.
func HostFloor(spec string, k KeepFree) (sched.Mem, error) {
	es, err := ParseDevices(spec)
	if err != nil {
		return sched.Mem{}, err
	}
	for _, e := range es {
		if e.API == "cpu" && !e.Floor.Zero() {
			return e.Floor, nil
		}
	}
	return k.Host(), nil
}
