package gpu

// WithRoomNotify has the tier tell c whenever one of its devices or pools may
// have gained room -- a block released, history pages given back, a budget
// raised -- the moments GPU.RoomGen moves. The send never blocks: a c whose
// slot is full is already told, so a burst of frees is one notice. A server
// watching memory (server.MemoryPolicy) passes one c to every tier it opens.
func WithRoomNotify(c chan<- struct{}) Option { return func(o *openOpts) { o.roomNote = c } }

// note tells c without waiting.
func note(c chan<- struct{}) {
	select {
	case c <- struct{}{}:
	default:
	}
}

// roomMoved is the device's room report moving, and its notice.
func (g *devShared) roomMoved() {
	g.roomGen.Add(1)
	note(g.roomNote)
}

// Room is one device of the tier as a memory watch reads it, in Hardware's
// order.
type Room struct {
	// Key is the card's identity (Hardware.Key): two tiers' rooms are one
	// card exactly when their keys are equal. Name is what a placement calls
	// it, "" where the load chose it itself (auto); Ref its backend and
	// ordinal (Hardware.Ref), which names it either way.
	Key, Name, Ref string
	// Free and Total are what the driver reports now.
	Free, Total uint64
	// Unified says the device's memory is the host's; Stated that the caller
	// set its budget (Slot.Stated).
	Unified, Stated bool
	// Floor is what the device keeps free (KeepFree), 0 none.
	Floor uint64
	// Used and Limit are this tier's charge on the device and its budget;
	// Opened is the budget it opened with.
	Used, Limit, Opened uint64
	// PoolUsed and PoolLimit are what every tier spending the card's pool
	// charged to it and what it allows them: what jitllm holds there and
	// what its budgets grant, 0 unbounded.
	PoolUsed, PoolLimit uint64
	// Headroom is what the budget rule leaves the driver beside a budget
	// made from Free now (autoHeadroom).
	Headroom uint64
	// OK is false where the driver did not answer.
	OK bool
}

// Rooms reads each device's free memory once, beside the tier's ledger. It
// runs on any goroutine, so it reads Mem, which hands the calling thread back
// the context it found there; FreeReader's read is the floor watch's, on a
// thread that ends with it.
func (g *GPU) Rooms() []Room {
	hw := g.Hardware()
	out := make([]Room, len(g.devs))
	for i, d := range g.devs {
		r := Room{Key: hw[i].Key, Name: d.name, Ref: hw[i].Ref, Unified: unified(d.dev), Stated: d.stated, Floor: d.floor}
		if free, total, err := d.dev.Mem(); err == nil {
			r.Free, r.Total, r.OK = free, total, true
		}
		d.mu.Lock()
		r.Used, r.Limit, r.Opened = d.used, d.limit, d.keepCap
		d.mu.Unlock()
		if p := d.pool; p != nil {
			r.PoolUsed, r.PoolLimit = p.Used(), p.Limit()
		}
		r.Headroom = autoHeadroom(DeviceName(d.dev.API()), r.Free)
		out[i] = r
	}
	return out
}

// Grow raises device i's budget, and its pool's limit, by n bytes, past the
// budget it opened with: memory another program gave back and kept free. A
// pool a floor's squeeze lowered below its limit at the device's opening
// grows from that limit: the caller's reading is newer than the squeeze's. The
// room it reports brings the blocks the device owes back at the next step
// (the engine's reclaim), or at a placement. The floor watch never raises a
// device past its opening budget: a squeeze takes its shortfall from a grown
// budget like any other, and what grows it again is the caller's reading.
// It reports the budget it left.
func (g *GPU) Grow(i int, n uint64) uint64 {
	d := g.devs[i]
	var limit uint64
	g.exclusive(d, func() {
		if p := d.pool; p != nil && !p.Host() {
			p.mu.Lock()
			if p.limit != 0 {
				p.setLimit(max(p.limit, d.keepPool) + n)
			}
			p.mu.Unlock()
		}
		d.mu.Lock()
		defer d.mu.Unlock()
		d.setBudget(d.limit+n, true)
		d.squeezed.Store(d.over())
		limit = d.limit
	})
	return limit
}

// Shrink lowers device i's budget to to, giving back what Grow gave: the
// optional parts give their room first, as at a floor's squeeze, and while
// the device holds more it refuses the history a step reserves, so the
// engine moves its blocks off, or SettleSqueeze pages them where nothing
// will run. The card's pool comes down by as much and not below its limit
// at the device's opening: what another program takes past the growth is
// the floor watch's to answer (WithKeepFree), and a pool lowered under what
// the device holds leaves a step no room to move its history home in.
func (g *GPU) Shrink(i int, to uint64) {
	d := g.devs[i]
	to = max(to, 1)
	g.exclusive(d, func() {
		d.mu.Lock()
		was := d.limit
		d.mu.Unlock()
		if to >= was {
			return
		}
		if p := d.pool; p != nil && !p.Host() {
			p.mu.Lock()
			if pt := max(sat(p.limit, was-to), d.keepPool, 1); p.limit != 0 && pt < p.limit {
				p.setLimit(pt)
			}
			p.mu.Unlock()
		}
		d.mu.Lock()
		defer d.mu.Unlock()
		d.setBudget(to, false)
		d.giveOptional(d.squeezeMet)
		d.squeezed.Store(d.over())
	})
}

// Trim lowers device i's budget, and its pool's limit by as much, to what
// the device charges and reserves now plus keep, where that is below the
// budget: the part of a growth a placement did not take. It lowers neither
// below its limit at the device's opening, nor the pool below what its
// devices charge plus keep, and a device trimmed is never over (what it
// charges is under the budget it leaves). It reports the budget it left.
func (g *GPU) Trim(i int, keep uint64) uint64 {
	d := g.devs[i]
	var limit uint64
	g.exclusive(d, func() {
		d.mu.Lock()
		defer d.mu.Unlock()
		d.settleRounding()
		limit = d.limit
		to := max(d.used+d.reserved()+d.slack()+keep, d.keepCap)
		if to >= limit {
			return
		}
		if p := d.pool; p != nil && !p.Host() {
			p.mu.Lock()
			if pt := max(sat(p.limit, limit-to), d.keepPool, p.used+keep, 1); p.limit != 0 && pt < p.limit {
				p.setLimit(pt)
			}
			p.mu.Unlock()
		}
		d.setBudget(to, false)
		d.squeezed.Store(d.over())
		limit = d.limit
	})
	return limit
}

// budget is the device's limit, read under its lock.
func (g *devTier) budget() uint64 {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.limit
}

// DeviceIndexOf is the index, in Rooms' order, of the device block li is
// placed on, and whether one is.
func (g *GPU) DeviceIndexOf(li int) (int, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if d := g.at(0, li); d != nil {
		for i, x := range g.devs {
			if x == d {
				return i, true
			}
		}
	}
	return -1, false
}
