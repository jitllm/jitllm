package engine

import (
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/format/jlm"
)

// Hotness is how often each expert is actually selected, measured while the
// model runs.
//
// It is separate from residency on purpose: residency keeps a last-touch token
// for eviction and exists only when the model does not fit; placement
// (gpu.Place) needs a rate per unit whether or not it fits.
//
// It is measured rather than shipped because the hot set depends on the
// workload (prose and code prompts share little of it; see
// .notes/engineering-history/model-correctness.md). The cost is one increment per
// selected expert per layer per token.
type Hotness struct {
	// count[layer*NExpert+e] is how many tokens selected that expert.
	count []uint32
	// tokens is how many tokens have been counted, so count/tokens is the
	// probability that gives Unit.Uses its meaning.
	tokens   int
	nExpert  int
	overflow bool
	// seeded is how many experts a saved profile gave a count to at the
	// instance's creation (seedHotness).
	seeded int
	// saveErr is what the save at Close met, nil for none.
	saveErr error
	// fr is the frames whose page cache the counts feed as heat, first
	// each block's first expert page (-1 for none), seen the counts as
	// last fed and since the tokens since (feedHeat).
	fr    *jlm.Frames
	first []int
	seen  []uint32
	since int
}

// heatEvery is how many tokens the counts go between feeding the page
// cache's heat: a pass over every count, priced over that many tokens.
const heatEvery = 16

// feedHeat adds the selections counted since the last feed to the page
// cache's expert heat (jlm.Frames.UseExpert), one use a selection.
func (h *Hotness) feedHeat() {
	h.since = 0
	if h.fr == nil || h.fr.Cache() == nil {
		return
	}
	for i, c := range h.count {
		d := c - min(c, h.seen[i])
		h.seen[i] = c
		if d == 0 {
			continue
		}
		if p := h.first[i/h.nExpert]; p >= 0 {
			h.fr.UseExpertN(p+i%h.nExpert, d)
		}
	}
}

func (s *Instance) initHotness() {
	c := s.c
	if !c.MoE() {
		return
	}
	s.hot = &Hotness{
		count:   make([]uint32, c.NExpert*len(s.m.Layers)),
		nExpert: c.NExpert,
		fr:      s.fr,
		first:   make([]int, len(s.m.Layers)),
		seen:    make([]uint32, c.NExpert*len(s.m.Layers)),
	}
	for li := range s.hot.first {
		s.hot.first[li] = -1
		if f := s.m.Container; f != nil && li < c.NLayer {
			s.hot.first[li] = f.FirstExpertPage(li)
		}
	}
	s.lease.hot = s.hot
	s.seedHotness()
}

// count records one layer's selection. sel holds global expert ids.
func (h *Hotness) add(li int, sel []int32) {
	if h == nil {
		return
	}
	for _, e := range sel {
		i := li*h.nExpert + int(e)
		// Saturate rather than wrap, so a long-running server never sees a
		// hot expert's count roll over to near zero.
		if h.count[i] == ^uint32(0) {
			h.overflow = true
			continue
		}
		h.count[i]++
	}
}

// endToken is called once per token, after every layer has routed. Every
// device.ExpertUseHalf tokens the counts and the token count are halved together,
// so a use rate stays a rate (within the halving's rounding) while the old
// tokens weigh half: the counts follow a shift in what the prompts route to,
// which a device's expert cache keeps by (device.LayerWeights.ExpertUses).
func (h *Hotness) endToken() {
	if h == nil {
		return
	}
	h.tokens++
	h.since++
	halve := h.tokens >= 2*device.ExpertUseHalf
	if h.since >= heatEvery || halve {
		h.feedHeat()
	}
	if halve {
		for i := range h.count {
			h.count[i] >>= 1
			h.seen[i] = h.count[i]
		}
		h.tokens >>= 1
	}
}

// layer is block li's counts, one an expert, nil without a mixture there.
func (h *Hotness) layer(li int) []uint32 {
	if h == nil || (li+1)*h.nExpert > len(h.count) {
		return nil
	}
	return h.count[li*h.nExpert : (li+1)*h.nExpert : (li+1)*h.nExpert]
}

// Uses returns each expert's selection probability, indexed
// [layer*NExpert+expert], and how many tokens it was measured over.
//
// The token count is returned so the caller can decide how much evidence it
// wants: over one token every selected expert reads 1.0, a confident and
// nearly worthless profile.
func (s *Instance) ExpertUses() (uses []float64, tokens int) {
	h := s.hot
	if h == nil || h.tokens == 0 {
		return nil, 0
	}
	u := make([]float64, len(h.count))
	for i, c := range h.count {
		u[i] = float64(c) / float64(h.tokens)
	}
	return u, h.tokens
}
