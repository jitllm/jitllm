package gpu

import (
	"cmp"
	"fmt"
	"slices"
)

// VRAMLine is one category of a device's memory and the bytes it holds.
type VRAMLine struct {
	Name  string
	Bytes uint64
}

// VRAM is where one device's memory goes: what the tier charged to its
// budget by category, and what the driver says beside it. Every line of
// Charged is part of Used, and the lines add up to it, with Other the
// remainder no category names (norms and small vectors, the driver's
// rounding of them).
//
// It is the read for "what does this model hold on this card": Blocks are
// the blocks the card runs now and Head whether it runs the output head;
// Charged's "block weights", "expert page space" and "output head" lines are
// weights, and the others are the buffers those run with. A card that runs
// no block and no head keeps the scratches and staging its blocks ran on,
// for the blocks that come back (Kept), and gives them to the first
// placement, history, page space or floor that needs the room: past that its
// Used is the rotary marks arena and a word, whatever code it keeps for
// blocks that may be moved onto it.
type VRAM struct {
	Device string
	// Blocks are the blocks the device holds, lowest first, and Paged how
	// many of them page their weights through the device's slots rather
	// than staying resident. Head says it holds the output head.
	Blocks []int
	Paged  int
	Head   bool
	// Kept is the part of Used a device that runs no block and no head
	// keeps for the blocks that come back -- its "scratch and staging" and
	// "formed parts' buffers" lines -- and gives back to the first need for
	// the room; 0 on a device running a block or the head.
	Kept uint64
	// Total and Free are the driver's. Outside is what the card holds that
	// the tier did not charge (Total - Free - Used): the driver's context,
	// and anything allocated off the ledger.
	Total, Free, Outside uint64
	// Limit is the weight budget, Used what it has spent, Headroom what the
	// budget left the driver of the card's free memory when it was set.
	Limit, Used uint64
	// Headroom is what the budget left the driver of the memory the card
	// had free when the tier took it: FreeAtOpen less Limit.
	Headroom uint64
	// FreeAtOpen is the driver's free memory before the tier allocated, and
	// Grown what the card has taken since beyond what the tier charged: the
	// driver's code and bookkeeping for what ran.
	FreeAtOpen, Grown uint64
	Charged           []VRAMLine
	// Forms is the largest holders of the formed parts' own buffers (the
	// instances a prompt scratch keeps, beyond its arena), by the first key
	// that asked for the form.
	Forms []VRAMLine
	// Listed is the sum of the named lines, above Used where two overlap.
	Listed uint64
	// ExpertSlots and ExpertSlotBytes are the page space's slots and the
	// bytes of one; ExpertPages is the experts the card's blocks stream,
	// every one of which is a page the host holds.
	ExpertSlots, ExpertSlotBytes, ExpertPages int
	// Arena is the part of the formed parts' buffers the prompt arenas hold,
	// ReservedPrompt and ReservedStep the rows they were reserved for.
	Arena uint64
	// KVHeld is the part of the history pool sequences hold, KVSpare the
	// pages beyond them and each layer's floor.
	KVHeld, KVSpare uint64
	// KVLayers is the attention layers the pool holds, KVPage the positions
	// of a page and KVPageBytes a layer's page; KVTyped says the history is
	// stored narrower than 32-bit floats.
	KVLayers, KVPage             int
	KVPageBytes                  uint64
	KVTyped                      bool
	ReservedPrompt, ReservedStep int
}

// VRAM is every device's accounting, fastest device first.
func (g *GPU) VRAM() []VRAM {
	out := make([]VRAM, 0, len(g.devs))
	for _, d := range g.devs {
		out = append(out, d.vram())
	}
	return out
}

// vramCharged is vram's accounting under d.mu, st being d's stats.
func (d *devTier) vramCharged(st Stats) VRAM {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.settleRounding()
	v := VRAM{Device: d.Stats.Device, Limit: d.limit, Used: d.used}
	var weights, space uint64
	for _, l := range d.layers {
		if l == nil {
			continue
		}
		for j := range l.mats {
			weights += l.mats[j].r.charged()
		}
		if st := l.stream; st != nil {
			v.ExpertPages += st.nExpert
			for m := range st.plain {
				weights += st.plain[m].charged()
			}
		}
	}
	if d.space != nil {
		space = d.space.bytes()
		v.ExpertSlots, v.ExpertSlotBytes = d.space.slots(), int(d.space.bytes())/d.space.slots()
	}
	var kv, rec uint64
	if d.kvp != nil {
		kv = d.kvp.charged()
		v.KVLayers, v.KVPage = len(d.kvp.layers), d.kvp.p
		for _, l := range d.kvp.layers {
			v.KVPageBytes, v.KVTyped = d.kvp.pageBytes(l), l.geom.typed()
			break
		}
	}
	for _, l := range d.layers {
		if l != nil {
			rec += l.recBytes
		}
	}
	for li, l := range d.layers {
		if l != nil && l.ok {
			v.Blocks = append(v.Blocks, li)
			if l.pg != nil {
				v.Paged++
			}
		}
	}
	slices.Sort(v.Blocks)
	var head uint64
	if bs := d.bs; d.headPlaced(bs) {
		v.Head = true
		head = bs.head.bytes() + bs.hVecBytes + uint64(bs.mvHead.rows*4)
	}
	if d.idleKept() {
		v.Kept = d.scratch + d.instBytes
	}
	v.KVHeld, v.KVSpare = st.KVBytes, st.KVFreeBytes
	v.Arena, v.ReservedPrompt, v.ReservedStep = d.arenaBytes, d.promptW, d.stepW
	v.Forms = d.formBytes(6)
	rowLogits := d.rowLogitsBytes()
	rounding := d.rounding
	lines := []VRAMLine{
		{"expert page space", space},
		{"block weights (dense, not paged experts)", weights},
		{"output head", head},
		{"history pool (KV)", kv},
		{"recurrent state", rec},
		{"scratch and staging", d.scratch},
		{"formed parts' buffers", d.instBytes},
		{"per-row logits (ragged step)", rowLogits},
		{"code placed blocks keep", d.codeBytes},
		{"driver rounding", rounding},
	}
	var sum uint64
	for _, l := range lines {
		sum += l.Bytes
	}
	v.Listed = sum
	if v.Used > sum {
		lines = append(lines, VRAMLine{"other (norms, vectors, uncategorised)", v.Used - sum})
	}
	v.Charged = lines
	return v
}

func (d *devTier) vram() VRAM {
	v := d.vramCharged(d.stats())
	if free, total, err := d.dev.Mem(); err == nil {
		v.Free, v.Total = free, total
		v.FreeAtOpen = d.freeAtOpen
		v.Headroom = sat(d.freeAtOpen, v.Limit)
		if d.freeAtOpen > free+v.Used {
			v.Grown = d.freeAtOpen - free - v.Used
		}
		if total > free+v.Used {
			v.Outside = total - free - v.Used
		}
	}
	return v
}

// Over is the error a card owes when it has taken more beyond the ledger than
// its budget left it (Grown past Headroom): the next allocation off the
// ledger may fail, and this is where it is named rather than found as an
// allocation failure somewhere else. Nil while the growth fits.
func (v VRAM) Over() error {
	if v.Grown <= v.Headroom {
		return nil
	}
	return fmt.Errorf("%s grew %.1f MiB beyond what the tier charged, past the %.1f MiB of headroom its budget left the driver; "+
		"raise the headroom (WithHeadroom) or lower the budget", v.Device, float64(v.Grown)/(1<<20), float64(v.Headroom)/(1<<20))
}

// formBytes is the n largest holders of the prompt instances' own buffers,
// by the name of the first key that asked for the form. Callers hold d.mu.
func (d *devTier) formBytes(n int) []VRAMLine {
	by := map[string]uint64{}
	d.eachLane(func(l *lane) {
		seen := map[*partInst]bool{}
		for _, sv := range l.served {
			if sv == nil || sv.inst == nil || seen[sv.inst] {
				continue
			}
			seen[sv.inst] = true
			name := "served part"
			if sv.f != nil && len(sv.f.asks) > 0 {
				name = "served " + sv.f.asks[0]
			}
			by[name] += sv.inst.bytes
		}
		for _, bb := range l.bbs {
			for f, in := range bb.prompt {
				name := "form"
				if len(f.asks) > 0 {
					name = f.asks[0]
				}
				by[name] += in.bytes
			}
		}
	})
	out := make([]VRAMLine, 0, len(by))
	for k, b := range by {
		out = append(out, VRAMLine{k, b})
	}
	slices.SortFunc(out, func(a, b VRAMLine) int { return cmp.Compare(b.Bytes, a.Bytes) })
	return out[:min(n, len(out))]
}
