package gpu

import (
	"slices"
	"sync"
)

// PoolRegistry is one weight-and-KV budget per physical card shared by every
// tier opened with it (WithPoolRegistry): a server holding several models,
// each with its own tier, spends one card's memory once. Without it each
// tier sizes its own pool from what was free when it opened, so a card a
// model gives back stays out of reach of the model that needs it -- and a
// server that moves blocks between models to make room (an orchestrator) has
// no room to make.
type PoolRegistry struct {
	mu    sync.Mutex
	cards map[string]*Pool
	// seq is the order every device spending the registry's pools joined
	// in (devShared.seq), across tiers.
	seq uint64
}

// NewPoolRegistry is an empty registry.
func NewPoolRegistry() *PoolRegistry { return &PoolRegistry{cards: map[string]*Pool{}} }

// WithPoolRegistry has the tier take each discrete card's pool from r, keyed
// by the card's identity (backend.Identity), the first tier to open a card
// sizing it. A card with no identity, and the host's pool, stay the tier's
// own.
func WithPoolRegistry(r *PoolRegistry) Option { return func(o *openOpts) { o.pools = r } }

// poolFor is the card key's pool, p when the card is new.
func (r *PoolRegistry) poolFor(key string, p *Pool) *Pool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if have, ok := r.cards[key]; ok {
		return have
	}
	p.reg = r
	r.cards[key] = p
	return p
}

// join makes d a member of p, every tier's device spending it: another
// tier's members are its peers too (fromPeers). A device of a registry's pool
// takes its place in the registry's order, which a tier's devices take in
// their own order, so a device locking another tier's in that order keeps
// the one lock order lockPair keeps within a tier; a pool no registry holds
// orders its own members, a sibling's after its parent's.
func (p *Pool) join(d *devShared) {
	if r := p.reg; r != nil {
		r.mu.Lock()
		r.seq++
		d.seq = r.seq
		r.mu.Unlock()
	}
	// The floor's plan reads the members into keepMs: grown here, so the
	// watch that fills it allocates nothing.
	p.keepMu.Lock()
	defer p.keepMu.Unlock()
	p.mu.Lock()
	if p.reg == nil {
		p.seq++
		d.seq = p.seq
	}
	p.members = append(p.members, d)
	p.keepMs = slices.Grow(p.keepMs[:0], len(p.members))
	p.mu.Unlock()
}

// spentBeside reports that more than one device spends p: another tier's,
// a sibling's, or another backend's of the card.
func (p *Pool) spentBeside() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.members) > 1
}

// leave takes d out of p's members, before its tier closes.
func (p *Pool) leave(d *devShared) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if i := slices.Index(p.members, d); i >= 0 {
		p.members = slices.Delete(p.members, i, i+1)
	}
}

// other is the i-th member of p of another tier than d's (its tier's
// devices share its Config), and whether there is one. Members join and leave while
// it is read, so a walk by index may miss one or see one twice: a peer asked
// twice gives what it has once.
func (p *Pool) other(d *devShared, i int) (*devShared, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, m := range p.members {
		if m.Config == d.Config {
			continue
		}
		if i == 0 {
			return m, true
		}
		i--
	}
	return nil, false
}

// Pools is every card's pool the registry holds, by card key.
func (r *PoolRegistry) Pools() map[string]*Pool {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make(map[string]*Pool, len(r.cards))
	for k, p := range r.cards {
		out[k] = p
	}
	return out
}
