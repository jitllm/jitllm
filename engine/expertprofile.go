package engine

import (
	"encoding/json"
	"fmt"
	"slices"

	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/format/jlm"
)

// A model's expert use, saved as the tune store keeps what a machine
// measured and loaded where the same weights open again: the counts
// Hotness measured seed the next instance's, so the page caches and a card's
// page space start holding the experts the routing used, not nothing. It is
// a prior and nothing more: the counts go on counting, halve as they did,
// and eviction follows use as it always did. A prior the workload does not
// share is outweighed within a few dozen tokens; a static set would not be.

// expertProfileRev is the profile's revision in the tune store.
const expertProfileRev = 1

// expertSeedTokens is how many tokens a seed weighs against the tokens the
// instance then counts: its counts are scaled to that many tokens.
const expertSeedTokens = 64

// expertSaveMin is the fewest tokens counted before an instance saves its
// profile: under it the counts are a handful of picks, not a distribution.
const expertSaveMin = 64

// expertProfile is the saved counts: Counts[block*Experts+expert] of Tokens
// tokens, one byte each.
type expertProfile struct {
	Blocks  int    `json:"blocks"`
	Experts int    `json:"experts"`
	Tokens  int    `json:"tokens"`
	Counts  []byte `json:"counts"`
}

// profileKey is the tune store's key for this model's expert use: the
// model's routing, not the machine's.
func (s *Instance) profileKey() (tune.Key, error) { return expertProfileKey(s.m.Container) }

// expertProfileKey is the key container f's expert use is saved under.
func expertProfileKey(f *jlm.File) (tune.Key, error) {
	if f == nil {
		return tune.Key{}, fmt.Errorf("engine: no container")
	}
	id, err := f.RouterDigest()
	if err != nil || id == "" {
		return tune.Key{}, fmt.Errorf("engine: no routing to name: %v", err)
	}
	return tune.Key{Tuner: "expert-use", Rev: expertProfileRev, Device: "model",
		Shape: tune.ModelShape(f) + "|" + id}, nil
}

// seedHotness loads the model's saved expert use into the instance's counts,
// and reports how many experts it seeded: none where the instance keeps no
// profile, the store holds none for these weights, or what it holds is
// another shape's.
func (s *Instance) seedHotness() int {
	h := s.hot
	if h == nil || !s.opt.expertProfile {
		return 0
	}
	es := s.opt.tune.Entries()
	if es == nil {
		return 0
	}
	key, err := s.profileKey()
	if err != nil {
		return 0
	}
	raw, ok := es.Load(key)
	if !ok {
		return 0
	}
	var p expertProfile
	if json.Unmarshal(raw, &p) != nil || p.Blocks*p.Experts != len(h.count) || p.Experts != h.nExpert ||
		len(p.Counts) != len(h.count) || p.Tokens < 1 {
		return 0
	}
	n := 0
	scale := float64(min(p.Tokens, expertSeedTokens)) / float64(p.Tokens)
	for i, c := range p.Counts {
		v := uint32(float64(c)*scale + 0.5)
		h.count[i] = v
		if v > 0 {
			n++
		}
	}
	h.tokens = min(p.Tokens, expertSeedTokens)
	h.seeded = n
	h.feedHeat()
	return n
}

// saveHotness keeps the instance's expert use for the next instance of these
// weights: its counts scaled to at most a byte each, where it has counted
// enough tokens to say anything.
func (s *Instance) saveHotness() error {
	h := s.hot
	if h == nil || !s.opt.expertProfile {
		return nil
	}
	tokens := h.countedTokens(s.c.NExpertUsed)
	if tokens < expertSaveMin {
		return nil
	}
	es := s.opt.tune.Entries()
	if es == nil {
		return nil
	}
	key, err := s.profileKey()
	if err != nil {
		return nil
	}
	p := expertProfile{Blocks: len(h.count) / h.nExpert, Experts: h.nExpert, Tokens: tokens, Counts: make([]byte, len(h.count))}
	scale := 1.0
	if p.Tokens > 255 {
		scale = 255 / float64(p.Tokens)
		p.Tokens = 255
	}
	for i, c := range h.count {
		p.Counts[i] = byte(min(float64(c)*scale+0.5, 255))
	}
	raw, err := json.Marshal(&p)
	if err != nil {
		return err
	}
	return es.Save(key, raw)
}

// countedTokens is how many tokens the counts hold, k picks a token in each
// mixture block: the median over the blocks that counted any of their picks
// over k. It reads a prompt's rows, which the batched prefill counts as
// picks and not as tokens (Hotness.endToken).
func (h *Hotness) countedTokens(k int) int {
	if k < 1 {
		return 0
	}
	var ts []int
	for li := 0; (li+1)*h.nExpert <= len(h.count); li++ {
		n := 0
		for _, c := range h.count[li*h.nExpert : (li+1)*h.nExpert] {
			n += int(c)
		}
		if n > 0 {
			ts = append(ts, n/k)
		}
	}
	if len(ts) == 0 {
		return 0
	}
	slices.Sort(ts)
	return ts[len(ts)/2]
}

// ExpertProfileSeeded is how many experts the instance's counts were seeded
// with from a saved profile: 0 where none was.
func (s *Instance) ExpertProfileSeeded() int {
	if s.hot == nil {
		return 0
	}
	return s.hot.seeded
}

// WithExpertProfile sets whether the instance seeds its expert counts from
// the profile its model's last instance saved in the tune store, and saves
// its own at Close. Off by default: the counts it seeds are a prior no measurement
// has yet shown to pay (see the page space's fill).
func WithExpertProfile(on bool) Option { return func(l *loadOpts) { l.opt.expertProfile = on } }
