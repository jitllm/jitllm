package cpudev

import (
	"container/list"
	"sync"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/engine/cost"
)

// Composers is the CPU's composition shared by every CPU device it is given
// to (CPU.Composers): one composer whose forms each device's models find,
// so a model finds the forms another model, or an earlier load of itself,
// formed for the same device -- the device is in a form's Key -- and forms
// only the rest. A form some model holds stays; one no model holds any more
// stays while such forms come to retain bytes at most, the one let go
// longest ago going first: with retain zero, a form goes with the last
// model holding it.
type Composers struct {
	retain uint64
	mu     sync.Mutex
	reg    *composer.Registry
	held   map[composer.Key]*heldForm
	// idle is the forms no model holds, the latest let go at the front, and
	// idleBytes what they come to.
	idle      list.List
	idleBytes uint64
}

// heldForm is one form a model holds or held: its bytes (codeBytes), the
// models holding it and its place in the idle list while none does.
type heldForm struct {
	bytes   uint64
	holders int
	idle    *list.Element
}

// NewComposers is a composition to share between CPU devices, keeping the
// forms no model holds up to retain bytes.
func NewComposers(retain uint64) *Composers { return &Composers{retain: retain} }

// registry is a view of the shared composer for one model's forms
// (Forms.Of), its walks side by side granted by fan.
func (c *Composers) registry(fan composer.Fan) *composer.Registry {
	c.mu.Lock()
	if c.reg == nil {
		c.reg = newCPURegistry(nil)
	}
	r := c.reg.View()
	c.mu.Unlock()
	r.SetFan(fan)
	return r
}

// newCPURegistry is the composer a CPU device forms with: its calls priced
// as issued, its walks side by side granted by fan.
func newCPURegistry(fan composer.Fan) *composer.Registry {
	r := composer.Default()
	r.CallWork = cost.CallIssued
	r.SetFan(fan)
	return r
}

// hold records a model holding key's form, of codes.
func (c *Composers) hold(key composer.Key, codes []composer.Code) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.held == nil {
		c.held = map[composer.Key]*heldForm{}
	}
	h := c.held[key]
	if h == nil {
		h = &heldForm{bytes: codeBytes(codes)}
		c.held[key] = h
	}
	if h.idle != nil {
		c.idle.Remove(h.idle)
		c.idleBytes -= h.bytes
		h.idle = nil
	}
	h.holders++
}

// release records a model letting keys' forms go, and forgets the forms no
// model holds past the bytes the composition keeps.
func (c *Composers) release(keys []composer.Key) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, k := range keys {
		h := c.held[k]
		if h == nil {
			continue
		}
		if h.holders--; h.holders > 0 {
			continue
		}
		h.idle = c.idle.PushFront(k)
		c.idleBytes += h.bytes
	}
	for c.idleBytes > c.retain {
		e := c.idle.Back()
		k := e.Value.(composer.Key)
		h := c.held[k]
		c.idle.Remove(e)
		c.idleBytes -= h.bytes
		delete(c.held, k)
		c.reg.Forget(k)
	}
}

// Kept is the forms the composition holds and the bytes of those no model
// holds.
func (c *Composers) Kept() (forms int, idle uint64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.held), c.idleBytes
}

// Cached is the forms the shared composer's cache holds
// (composer.Registry.Cached): what Kept counts, read from the composer.
func (c *Composers) Cached() int {
	c.mu.Lock()
	reg := c.reg
	c.mu.Unlock()
	if reg == nil {
		return 0
	}
	return reg.Cached()
}

// codeBytes is what a form's codes keep: their machine code and a word for
// each of their binds, arguments and calls, an estimate of the rest.
func codeBytes(codes []composer.Code) uint64 {
	var n uint64
	for i := range codes {
		c := &codes[i]
		n += uint64(len(c.CPU)) + 8*uint64(len(c.Binds)+len(c.Args)+len(c.Calls)+len(c.Passes)) + 256
	}
	return n
}
