package convert

import (
	"fmt"
	"slices"

	"github.com/jitllm/jitllm/convert/meta"
	"github.com/jitllm/jitllm/format/jlm"
)

// stateQSA states QSA (query-sparse attention) on the attention blocks from
// the ratio each block compresses by, rs (the qsa_ratios statement; none
// stated for nil): the ratio on every attention block, zero on every linear
// one, one ratio throughout, and the indexer's heads, width and a budget of
// whole compressed blocks. Any other pattern is refused. It reads the
// blocks' kinds and counts the prediction blocks after the trunk, so it runs
// once both are stated; a prediction block has no kind and is attention.
func stateQSA(f *meta.File, c *Config, rs []uint64) error {
	if rs != nil {
		c.SparseRatio = 0
		for _, r := range rs {
			if r == 0 {
				continue
			}
			if c.SparseRatio != 0 && uint64(c.SparseRatio) != r {
				return fmt.Errorf("QSA blocks of %d and %d positions: one ratio is %w",
					c.SparseRatio, r, ErrNotImplemented)
			}
			c.SparseRatio = uint32(r)
		}
		n := int(c.NLayer + c.NPredict)
		if len(rs) < n {
			return fmt.Errorf("%d compress ratios for %d blocks", len(rs), n)
		}
		// A prediction block that carries the indexer is a QSA block at the
		// model's ratio. unsloth's published heads state 0 for it where other
		// GGUFs write the ratio, and the release's config makes it full
		// attention, which this model runs as QSA; the tensors decide (RULE
		// 7m).
		rs = slices.Clone(rs)
		for i := int(c.NLayer); i < n && c.SparseRatio != 0 && c.Stated.indexerTensor != ""; i++ {
			if _, idx := f.Get("blk." + itoa(i) + "." + c.Stated.indexerTensor); idx && rs[i] == 0 {
				rs[i] = uint64(c.SparseRatio)
			}
		}
		for i := 0; i < n; i++ {
			linear := i < len(c.LayerKinds) && c.LayerKinds[i] == jlm.LayerLinearAttn
			if linear == (rs[i] != 0) && (linear || c.SparseRatio != 0) {
				return fmt.Errorf("block %d (linear %v) has compress ratio %d: QSA is every "+
					"attention block at one ratio: %w", i, linear, rs[i], ErrNotImplemented)
			}
		}
	}
	if c.SparseRatio != 0 {
		if c.IdxHeads == 0 || c.IdxHeadDim == 0 || c.IdxTopK == 0 || c.IdxTopK%c.SparseRatio != 0 {
			return fmt.Errorf("QSA indexer: %d heads of %d, a budget of %d at a ratio of %d",
				c.IdxHeads, c.IdxHeadDim, c.IdxTopK, c.SparseRatio)
		}
		if c.NRot > c.IdxHeadDim {
			return fmt.Errorf("a rotary of %d on an indexer key of %d", c.NRot, c.IdxHeadDim)
		}
	}
	return nil
}

// ngramStated is an n-gram embedding as its statement gives it
// (mjStatesNGram).
type ngramStated struct {
	blocks                               []uint64
	size, heads, conv, width, eos, image uint64
	mul, off, voc                        []uint64
	table                                string
}

// ngramConfig states one linear block's table of hashed n-grams, the hash
// constants as the unsigned integers they are. Refused: more than one n-gram
// block, constants too short for the heads they describe, and a table whose
// rows the heads read past.
func ngramConfig(f *meta.File, c *Config, g ngramStated) error {
	switch {
	case len(g.blocks) != 1:
		return fmt.Errorf("%d n-gram blocks: one is %w", len(g.blocks), ErrNotImplemented)
	case g.blocks[0] >= uint64(c.NLayer):
		return fmt.Errorf("n-gram block %d of %d", g.blocks[0], c.NLayer)
	}
	c.NGramBlock = uint32(g.blocks[0]) + 1
	c.NGram, c.NGramHeadsPer, c.NGramConv = uint32(g.size), uint32(g.heads), uint32(g.conv)
	c.NGramRowDim, c.NGramEOS, c.NGramImage = uint32(g.width), uint32(g.eos), uint32(g.image)
	c.NGramMul, c.NGramOff, c.NGramVoc = g.mul, g.off, g.voc
	if c.NGram < 2 || c.NGramHeadsPer == 0 {
		return fmt.Errorf("%d-grams with %d heads each", c.NGram, c.NGramHeadsPer)
	}
	// The arrays are read at their stated length and must hold at
	// least the heads' worth; the container holds exactly that many.
	heads := int(c.NGram-1) * int(c.NGramHeadsPer)
	if len(c.NGramMul) < int(c.NGram) || len(c.NGramOff) < heads || len(c.NGramVoc) < heads {
		return fmt.Errorf("%d multipliers, %d offsets, %d vocabularies for %d-grams over %d heads",
			len(c.NGramMul), len(c.NGramOff), len(c.NGramVoc), c.NGram, heads)
	}
	c.NGramMul, c.NGramOff, c.NGramVoc = c.NGramMul[:c.NGram], c.NGramOff[:heads], c.NGramVoc[:heads]
	t, ok := f.Get(g.table)
	if !ok {
		return fmt.Errorf("an n-gram block with no %s table", g.table)
	}
	if len(t.Dims) != 2 || t.Dims[0] != uint64(c.NGramRowDim) {
		return fmt.Errorf("%s is %v, rows of %d expected", g.table, t.Dims, c.NGramRowDim)
	}
	for h := range c.NGramVoc {
		if c.NGramVoc[h] == 0 || c.NGramOff[h]+c.NGramVoc[h] > t.Dims[1] {
			return fmt.Errorf("n-gram head %d reads rows [%d, %d) of a %d-row table",
				h, c.NGramOff[h], c.NGramOff[h]+c.NGramVoc[h], t.Dims[1])
		}
	}
	return nil
}
