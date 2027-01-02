package jlm

import "fmt"

// Geom is one block's record: every fact a block is built from, written for
// every block of the one block space whatever rows reach it. A block that
// keeps a history (KeepsHistory) is one a token's rows run through; its
// record states the model's own widths, norm and epsilon, and its activation,
// rotary and windows are the model's statement of them (Acts, the rotary
// fields, the windows), which an empty Act, Rotary 0 and Window 0 name. A
// block that keeps none runs over the rows a request brings and states each
// of them here.
type Geom struct {
	NEmbd, NHead, NKVHead, HeadDim, NRot, NFFN uint32
	Norm                                       NormKind
	Eps                                        float32
	// AttnScale is the score scale, 0 for 1/sqrt(HeadDim).
	AttnScale float32
	// Act is the MLP's activation over its gate and up where gated, its up
	// alone where not; empty for the model's (Config.Acts).
	Act Expr
	// Rotary is which rotary turns q and k: 0 the model's, k the model's
	// Rotaries[k-1] (a grid's rotary over the rows' places on it).
	Rotary uint32
	// Window, where set, is the side in rows of the square windows the rows
	// are ordered in -- the grid's windows in raster order, those at its right
	// and lower edges cut to it, each window's merge windows in raster order
	// -- and the block attends within its row's unless Whole, which attends
	// every row.
	Window int32
	Whole  bool
	// VNorm says v takes an RMS norm over each head with no weight.
	VNorm bool
	// NonCausal says each row attends every row of its key run, both ways.
	NonCausal bool
	// KeepsHistory says the block keeps its rows' keys and values, or its
	// state, across the steps of a sequence. A block that keeps none reads
	// only the rows of the pass it runs in.
	KeepsHistory bool
	// Rows is the rows of the grid the block runs over where its program is
	// its own over a grid of one shape (a chained block), 0 for any rows.
	Rows int32
	// From names what the block reads past the rows of the block before it,
	// value 1+j being From[j]'s: an earlier block's rows, or ChainBounds, the
	// grouping bounds its rows' first program writes.
	From []int32
}

// ChainBounds, as a source a block or a program reads (Geom.From,
// graph.Attrs.From), is the grouping bounds the rows' first program writes in
// place of a block's rows.
const ChainBounds = -1

// GeomAt is block b's record: its own where Geoms states one, the model's
// otherwise.
func (c *Config) GeomAt(b int) Geom {
	if b >= 0 && b < len(c.Geoms) {
		return c.Geoms[b]
	}
	return c.ModelGeom()
}

// ModelGeom is the record a block of the model's own widths states.
func (c *Config) ModelGeom() Geom {
	norm := NormRMS
	if c.Flags.Has(FlagLayerNorm) {
		norm = NormLayer
	}
	return Geom{NEmbd: c.NEmbd, NHead: c.NHead, NKVHead: c.NKVHead, HeadDim: c.HeadDim, NRot: c.NRot,
		NFFN: c.NFFN, Norm: norm, Eps: c.RMSEps, AttnScale: c.AttnScale, KeepsHistory: true}
}

// historyBlocks is the blocks keeping a history that read a page of the
// pages there are: every block that shares a page (WeightsOf), or else
// those HistoryBlocks states up to the pages, or a block for every page in
// a config that states neither records nor graphs. A block past the pages
// is refused where its graph is bound.
func (c *Config) historyBlocks(pages int) int {
	stated := len(c.Geoms) != 0 || len(c.Blocks.Of) != 0
	switch {
	case stated && len(c.WeightsOf) != 0:
		return c.HistoryBlocks()
	case stated:
		return min(c.HistoryBlocks(), pages)
	case len(c.WeightsOf) != 0:
		return len(c.WeightsOf)
	}
	return pages
}

// historyBlocks is the config's for this file's pages.
func (f *File) historyBlocks() int { return f.cfg.historyBlocks(int(f.H.NBlocks)) }

// HistoryBlocks is how many blocks keep a history: the blocks a token's rows
// run through, which come first in the block space. The blocks after them
// run over the rows a request brings.
func (c *Config) HistoryBlocks() int {
	if len(c.Geoms) == 0 {
		return len(c.Blocks.Of)
	}
	n := 0
	for n < len(c.Geoms) && c.Geoms[n].KeepsHistory {
		n++
	}
	// A record stating only the trunk's blocks states the blocks after it
	// as the model's own.
	if n == len(c.Geoms) {
		return max(n, len(c.Blocks.Of))
	}
	return n
}

// geomsValid refuses a record no block can run: one per block or none, kv
// heads that group the query heads, a rotary inside its head, a block that
// keeps a history stating the model's facts as its own, and the blocks that
// keep one before every block that keeps none.
func (c *Config) geomsValid() error {
	if len(c.Geoms) == 0 {
		return nil
	}
	if n := len(c.Blocks.Of); n != 0 && len(c.Geoms) != n {
		return fmt.Errorf("jlm: %d blocks' records for %d blocks' graphs", len(c.Geoms), n)
	}
	own := c.ModelGeom()
	kept := c.HistoryBlocks()
	if kept < int(c.NLayer) {
		return fmt.Errorf("jlm: %d blocks keep a history and the model runs %d", kept, c.NLayer)
	}
	for b := range c.Geoms {
		g := &c.Geoms[b]
		// A block over a grid of its own shape is a program of its own:
		// what it computes is its graph's, and it states no repeated
		// block's widths beside it.
		if g.Rows > 0 && !g.KeepsHistory {
			if g.NEmbd == 0 || g.NHead != 0 || g.NKVHead != 0 || g.HeadDim != 0 || g.Rotary != 0 || g.Window != 0 {
				return fmt.Errorf("jlm: block %d runs a program of its own over %d rows and states a repeated block's facts", b, g.Rows)
			}
			if err := fromValid(b, g.From); err != nil {
				return err
			}
			continue
		}
		switch {
		case g.KeepsHistory && b >= kept:
			return fmt.Errorf("jlm: block %d keeps a history after block %d, which keeps none", b, kept)
		case g.NKVHead == 0 || g.NHead%g.NKVHead != 0:
			return fmt.Errorf("jlm: block %d's %d kv heads for %d query heads", b, g.NKVHead, g.NHead)
		case g.HeadDim == 0 || g.NRot > g.HeadDim || g.NRot%2 != 0:
			return fmt.Errorf("jlm: block %d's rotary width %d on a %d-wide head", b, g.NRot, g.HeadDim)
		case g.NFFN == 0 && c.NFFN != 0 && g.KeepsHistory:
			return fmt.Errorf("jlm: block %d has no feed-forward width", b)
		case g.Rotary > uint32(len(c.Rotaries)):
			return fmt.Errorf("jlm: block %d turns by rotary %d of %d", b, g.Rotary, len(c.Rotaries))
		case g.Window < 0 || g.Whole && g.Window == 0:
			return fmt.Errorf("jlm: block %d attends windows of %d (whole %v)", b, g.Window, g.Whole)
		case g.Rows < 0:
			return fmt.Errorf("jlm: block %d runs over %d rows", b, g.Rows)
		}
		if err := fromValid(b, g.From); err != nil {
			return err
		}
		if g.KeepsHistory {
			if g.NEmbd != own.NEmbd || g.NHead != own.NHead || g.Norm != own.Norm || g.Eps != own.Eps ||
				g.AttnScale != own.AttnScale || len(g.Act.Terms) != 0 || g.Rotary != 0 || g.Window != 0 ||
				g.Whole || g.VNorm || g.Rows != 0 || len(g.From) != 0 {
				return fmt.Errorf("jlm: block %d keeps a history and states facts the model states otherwise", b)
			}
			continue
		}
		switch {
		case g.NEmbd == 0:
			return fmt.Errorf("jlm: block %d is no rows wide", b)
		case g.Norm != NormLayer && g.Norm != NormRMS:
			return fmt.Errorf("jlm: block %d normalizes by kind %d", b, g.Norm)
		case g.Eps <= 0:
			return fmt.Errorf("jlm: block %d has an epsilon of %v", b, g.Eps)
		}
		if err := g.Act.Valid(); err != nil {
			return fmt.Errorf("jlm: block %d's activation: %w", b, err)
		}
	}
	for i, rp := range c.Rotaries {
		pairs := int32(0)
		for _, run := range rp.Runs {
			if run.Pairs <= 0 || run.Axis < 0 || run.Axis > 1 || run.Freq < 0 {
				return fmt.Errorf("jlm: rotary %d states a run %+v", i+1, run)
			}
			pairs += run.Pairs
		}
		if len(rp.Runs) == 0 || rp.Base <= 0 || rp.Dim <= 0 {
			return fmt.Errorf("jlm: rotary %d turns %d pairs at base %v over %d", i+1, pairs, rp.Base, rp.Dim)
		}
	}
	for b := range c.Geoms {
		g := &c.Geoms[b]
		if g.Rotary == 0 || g.KeepsHistory || g.Rows > 0 {
			continue
		}
		pairs := int32(0)
		for _, run := range c.Rotaries[g.Rotary-1].Runs {
			pairs += run.Pairs
		}
		if 2*pairs > int32(g.HeadDim) {
			return fmt.Errorf("jlm: block %d turns %d pairs of a %d-wide head", b, pairs, g.HeadDim)
		}
	}
	return nil
}

// fromValid refuses a source block b reads that is not a block before it.
func fromValid(b int, from []int32) error {
	for _, f := range from {
		if f != ChainBounds && (f < 0 || int(f) >= b) {
			return fmt.Errorf("jlm: block %d reads block %d, which is not before it", b, f)
		}
	}
	return nil
}

func encodeGeoms(w *wbuf, gs []Geom) {
	w.u32(uint32(len(gs)))
	for i := range gs {
		g := &gs[i]
		w.u32(g.NEmbd)
		w.u32(g.NHead)
		w.u32(g.NKVHead)
		w.u32(g.HeadDim)
		w.u32(g.NRot)
		w.u32(g.NFFN)
		w.u8(uint8(g.Norm))
		w.f32(g.Eps)
		w.f32(g.AttnScale)
		encodeExpr(w, &g.Act)
		w.u32(g.Rotary)
		w.i32(g.Window)
		w.bool(g.Whole)
		w.bool(g.VNorm)
		w.bool(g.NonCausal)
		w.bool(g.KeepsHistory)
		w.i32(g.Rows)
		w.u32(uint32(len(g.From)))
		for _, f := range g.From {
			w.i32(f)
		}
	}
}

func decodeGeoms(r *rbuf) []Geom {
	var out []Geom
	// A record is six widths, a norm byte, two floats, an expression's count,
	// a rotary, a window, four bools, rows and a source count.
	for range r.count(4*6 + 1 + 8 + 4 + 4 + 4 + 4 + 4 + 4) {
		g := Geom{NEmbd: r.u32(), NHead: r.u32(), NKVHead: r.u32(), HeadDim: r.u32(), NRot: r.u32(), NFFN: r.u32()}
		g.Norm = NormKind(r.u8())
		g.Eps, g.AttnScale = r.f32(), r.f32()
		decodeExpr(r, &g.Act)
		g.Rotary, g.Window = r.u32(), r.i32()
		g.Whole, g.VNorm, g.NonCausal, g.KeepsHistory = r.bool(), r.bool(), r.bool(), r.bool()
		g.Rows = r.i32()
		for range r.count(4) {
			g.From = append(g.From, r.i32())
		}
		out = append(out, g)
	}
	return out
}

func encodeRotaries(w *wbuf, rs []StatedRope) {
	w.u32(uint32(len(rs)))
	for _, rp := range rs {
		w.f32(rp.Base)
		w.i32(rp.Dim)
		w.bool(rp.Neox)
		w.i32(rp.Origin)
		w.u32(uint32(len(rp.Runs)))
		for _, rr := range rp.Runs {
			w.i32(rr.Pairs)
			w.i32(rr.Axis)
			w.i32(rr.Freq)
		}
	}
}

func decodeRotaries(r *rbuf) []StatedRope {
	var out []StatedRope
	for range r.count(4 + 4 + 1 + 4 + 4) {
		rp := StatedRope{Base: r.f32(), Dim: r.i32(), Neox: r.bool(), Origin: r.i32()}
		for range r.count(12) {
			rp.Runs = append(rp.Runs, StatedRopeRun{Pairs: r.i32(), Axis: r.i32(), Freq: r.i32()})
		}
		out = append(out, rp)
	}
	return out
}
