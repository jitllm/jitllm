package gpu

import (
	"reflect"
	"sync"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
)

// kernCache is a device's compiled kernels, each shared by every form whose
// code is that kernel: forms are kept by their request's Key, and requests
// of different Keys -- a block's, its twin's at another step -- form many
// of the same kernels, which the device would otherwise compile once per
// form. A kernel goes when the last form holding it lets it go.
type kernCache struct {
	mu   sync.Mutex
	byIR map[uint64][]*sharedKern
	of   map[backend.Kernel]*sharedKern
}

type sharedKern struct {
	key  uint64
	src  *ir.Kernel
	k    backend.Kernel
	refs int
}

// find is a held kernel equal to src, taken once more; nil for none.
// Callers hold c.mu.
func (c *kernCache) find(key uint64, src *ir.Kernel) backend.Kernel {
	for _, e := range c.byIR[key] {
		if reflect.DeepEqual(e.src, src) {
			e.refs++
			return e.k
		}
	}
	return nil
}

// hold keeps k, compiled from src, taken once; a kernel equal to src that
// another form held meanwhile is taken instead, and k closed. Callers hold
// c.mu.
func (c *kernCache) hold(key uint64, src *ir.Kernel, k backend.Kernel) backend.Kernel {
	if h := c.find(key, src); h != nil {
		k.Close()
		return h
	}
	if c.byIR == nil {
		c.byIR, c.of = map[uint64][]*sharedKern{}, map[backend.Kernel]*sharedKern{}
	}
	e := &sharedKern{key: key, src: src, k: k, refs: 1}
	c.byIR[key] = append(c.byIR[key], e)
	c.of[k] = e
	return k
}

// release lets k go once; the last release closes it.
func (c *kernCache) release(k backend.Kernel) {
	c.mu.Lock()
	e := c.of[k]
	if e != nil {
		e.refs--
		if e.refs > 0 {
			c.mu.Unlock()
			return
		}
		delete(c.of, k)
		l := c.byIR[e.key]
		for i, x := range l {
			if x == e {
				l = append(l[:i], l[i+1:]...)
				break
			}
		}
		if len(l) == 0 {
			delete(c.byIR, e.key)
		} else {
			c.byIR[e.key] = l
		}
	}
	c.mu.Unlock()
	k.Close()
}

// kernelKeys is each code's KernelKey.
func kernelKeys(codes []composer.Code) ([]uint64, error) {
	keys := make([]uint64, len(codes))
	for i, c := range codes {
		k, err := composer.KernelKey(c.GPU)
		if err != nil {
			return nil, err
		}
		keys[i] = k
	}
	return keys, nil
}
