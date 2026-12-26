package composer

import "math"

// Workgroups is how a range's partitions are laid over workgroups: warps
// between MinWarps and MaxWarps, enough to cover a head's width a lane a
// dimension; the query heads sharing a key head grouped while Shared bytes
// of workgroup memory hold their planes and a lane's registers their query
// values (laneValues);
// a partition at most Chunk positions; about SlotThreads threads a slot of
// the device; a step of keys split near the square root of keys/PerSplit;
// a partition's partial its weighted sums padded to Pad, then Copies
// copies of its maximum and of its sum (SplitRange); a merge over a row's
// own partitions reading Merge of them a trip; a lane taking up to Jam
// elements of the values' weighted sum a trip (AxisJam's Run). On a device
// stating its workgroup memory (Device.Shared), the plane holds what the
// rest of the workgroup's memory leaves.
type Workgroups struct {
	MinWarps, MaxWarps int
	Shared             int
	Chunk, SlotThreads int
	PerSplit           int
	Pad, Copies        int
	Merge              int
	Jam                int
}

// stride is the words of a partition's partial a row and head of dim.
func (w Workgroups) stride(dim int) int {
	return (dim+w.Pad-1)/w.Pad*w.Pad + 2*w.Copies
}

// workGeom is one workgroup a (row, query-head group, partition): its
// warps, their slices of the head (wd of ds each) and groups of key tiles
// (wk), the query heads a workgroup serves and the positions its plane
// holds.
type workGeom struct {
	warps, wd, wk, ds, group, chunk int
}

func (w Workgroups) geometry(h Heads, d Device) workGeom {
	lanes := d.Lanes
	warps := min(w.MaxWarps, max(w.MinWarps, (h.Dim+lanes-1)/lanes))
	// Fewer warps where the workgroup's memory cannot hold what a head's
	// warps declare at the least chunk: their partials of a wide head
	// (gemma4-wide's 512) are a plane of their own beside the chunk's.
	for {
		g := w.geometryAt(h, d, warps)
		if warps/2 < max(w.MinWarps, 1) || g.declares(w, h, lanes) <= w.budget(d) {
			return g
		}
		warps /= 2
	}
}

// budget is the words of workgroup memory a workgroup may hold: the
// device's where it states them, at most the profile's.
func (w Workgroups) budget(d Device) int {
	if gs := d.groupShared(); gs > 0 {
		return min(w.Shared, gs) / 4
	}
	return w.Shared / 4
}

// declares is the words of workgroup memory geometry g holds: each head's
// two combines over the workgroup, Bind's per-trip sums and Running's
// partial and running ones, and the plane of its chunk.
func (g workGeom) declares(w Workgroups, h Heads, lanes int) int {
	return g.group*(2*lanes*g.warps+g.warps*h.Dim+3*w.stride(h.Dim)) + g.chunk*g.group*g.wd
}

// sideBySide is the words of workgroup memory geometry g's partitions
// declare where they run side by side, not one workgroup's in order: each
// head's two combines over the workgroup, Bind's per-trip sums where the
// values' sum takes more trips than a warp has lanes once AxisJam gives a
// lane its elements a trip (warpsWide; fewer share the plane), and the
// plane of its chunk. declares, which sizes the geometry, holds every
// form's; this is what the device holds resident.
func (w Workgroups) sideBySide(g workGeom, h Heads, lanes int) int {
	words := 2 * lanes * g.warps
	if h.Dim/w.jammed(h.Dim, lanes) > lanes {
		words += g.warps * h.Dim
	}
	return g.group*words + g.chunk*g.group*g.wd
}

// jammed is the elements of an axis of dim a lane takes a trip under
// AxisJam at a run of Jam: the most doublings up to Jam that leave the axis
// whole runs of a warp's lanes.
func (w Workgroups) jammed(dim, lanes int) int {
	e := 1
	for lanes > 1 && dim > lanes && e*2 <= w.Jam && dim%(e*2*lanes) == 0 {
		e *= 2
	}
	return e
}

// geometryAt is geometry at warps warps.
func (w Workgroups) geometryAt(h Heads, d Device, warps int) workGeom {
	lanes := d.Lanes
	var g workGeom
	g.warps = warps
	g.wd = min(g.warps, (h.Dim+lanes-1)/lanes)
	for g.warps%g.wd != 0 {
		g.wd++
	}
	g.wk, g.ds = g.warps/g.wd, (h.Dim+g.wd-1)/g.wd
	gqa := max(1, h.Query/max(1, h.Key))
	words := w.Shared / 4
	// plane is the words the plane may hold at a group of n heads: what is
	// left of the workgroup's memory beside each head's two combines over
	// the workgroup and Bind's per-trip sums (Bind), and its partial and two
	// running ones (Running) -- of a unit's where the device states it, else
	// of the profile's (a stage at 64 rows over one lane declared 51648
	// bytes, past every card's static 48 KiB), and at most one workgroup's.
	plane := func(n int) int {
		budget := words
		if d.Shared > 0 {
			budget = d.Shared / 4
		}
		if gs := d.groupShared(); gs > 0 {
			budget = min(budget, gs/4)
		}
		return min(words, budget-n*(2*lanes*g.warps+g.warps*h.Dim+3*w.stride(h.Dim)))
	}
	g.group = gqa
	// Each head of the group holds its warps' partial values in a plane of
	// workgroup memory, and Bind's per-trip sums a second one beside it.
	for g.group > 1 && (gqa%g.group != 0 || g.group*(2*g.warps*h.Dim+2*lanes*g.warps) > words || g.group*g.ds > laneValues(d, g.warps*lanes) ||
		g.group*g.warps*h.Dim > plane(g.group)) {
		g.group--
	}
	T := lanes * g.warps
	c := min(w.Chunk, (words-2*g.group*g.warps*lanes)/(g.group*g.wd), plane(g.group)/(g.group*g.wd)) / T * T
	g.chunk = max(c, T, (g.warps*h.Dim/g.wd+T-1)/T*T)
	return g
}

// unstatedLaneValues is the query values a lane holds on a device that
// states no register file, or whose compiler's range registers were never
// read (RangeRegs), to read a bound from: four heads of 32, the
// group the range's gates run on every backend.
const unstatedLaneValues = 128

// laneValues is the query values a lane of a workgroup threads wide holds
// for its group's heads: what a thread's registers leave beside the rest of
// its range, where the device states its register file and its compiler's
// range registers.
func laneValues(d Device, threads int) int {
	if d.Regs == 0 || d.Units == 0 || d.RangeRegs == 0 {
		return unstatedLaneValues
	}
	return threadRegs(d, threads) - d.RangeRegs
}

// splits is how many partitions a step of keys keys takes: about the square
// root of keys/PerSplit, at most what keeps SlotThreads threads a slot of
// the device, at least what a partition's chunk holds -- and, where the
// device states its units, as many more as fill the last wave of the
// workgroups its units hold at once: each partition takes its share of the
// live span, so a grid of whole waves leaves no unit idle while the last
// one runs. The fill leaves each partition PerSplit keys: a prompt's rows
// each take a decode's partials, so five partitions of a short history's
// three keys each cost a card the room of its blocks.
func (w Workgroups) splits(g workGeom, h Heads, keys int, d Device) int {
	groups := max(1, h.Rows) * h.Query / g.group
	floor := (keys + g.chunk - 1) / g.chunk
	capped := max(1, (d.Slots+w.SlotThreads*groups-1)/(w.SlotThreads*groups))
	sq := 1 << int(math.Round(math.Log2(math.Sqrt(max(1, float64(keys)/float64(w.PerSplit))))))
	S := max(1, floor, min(sq, capped))
	if wave := w.wave(g, h, d); wave > 0 && S > 1 && !w.sequential(g, h, d.Slots) {
		S = max(S, min((groups*S+wave-1)/wave*wave/groups, keys/w.PerSplit))
	}
	return S
}

// parts is splits at every history up to keys, a step's partitions taken
// by its own history rather than the form's: splits grows with the keys,
// so each count holds from the least history that takes it.
func (w Workgroups) parts(g workGeom, h Heads, keys int, d Device) Partitions {
	var p Partitions
	for at := 1; at <= keys; {
		s := w.splits(g, h, at, d)
		p.From, p.Count = append(p.From, at), append(p.Count, s)
		lo, hi := at, keys+1
		for lo+1 < hi {
			if mid := (lo + hi) / 2; w.splits(g, h, mid, d) > s {
				hi = mid
			} else {
				lo = mid
			}
		}
		at = hi
	}
	return p
}

// wave is the workgroups of geometry g a device's units hold at once, by
// their threads and the workgroup memory g's partitions side by side
// declare, of what a unit holds as the device states it or as it was
// measured (UnitShared); 0 where neither its units nor that is known.
func (w Workgroups) wave(g workGeom, h Heads, d Device) int {
	bytes, shared := 4*w.sideBySide(g, h, d.Lanes), d.Shared
	if shared <= 0 {
		shared = d.UnitShared
	}
	if d.Units <= 0 || shared <= 0 || d.Slots <= 0 || bytes <= 0 {
		return 0
	}
	per := min(d.Slots/d.Units/(g.warps*d.Lanes), shared/bytes)
	return d.Units * per
}

// sequential reports whether a step's partitions are better one
// workgroup's, run in order: its rows' and heads' workgroups alone keep
// SlotThreads threads a slot of the device, so its partitions are there for
// the positions a workgroup's plane holds and not for the device's slots.
func (w Workgroups) sequential(g workGeom, h Heads, slots int) bool {
	return w.SlotThreads*max(1, h.Rows)*h.Query/g.group >= slots
}
