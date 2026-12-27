package cpudev

import (
	"errors"
	"maps"
	"runtime"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/kcache"
	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/engine/probe"
	"github.com/jitllm/jitllm/graph"
)

// Forms is a model's forms for the CPU device by composer Key, each built
// and mapped once whatever instance asks, and the registry they are asked
// of.
type Forms struct {
	// Target is the CPU the forms are mapped onto.
	Target *cpu.Target
	mu     sync.Mutex
	reg    *composer.Registry
	// reg32 is reg with histories kept at f32 (composer.Registry.WithoutHalves).
	reg32 *composer.Registry
	// float is reg and reg32 forming no int8 or split kernels, made once so
	// their Keys' registry words are walked once.
	float [2]*composer.Registry
	m     map[composer.Key]*built
	// fan is what the forms' walks side by side run on (composer.Fan).
	fan composer.Fan
	// shared, where set, is the composition the forms are asked of, shared
	// with the other CPU devices given it; keys is every form asked of c,
	// which c holds there until Close.
	shared *Composers
	keys   map[composer.Key]bool
	// kernels is the CPU's kernel cache (CPU.Kernels).
	kernels *kcache.Cache
	// asks counts Of's calls, a cached form's among them, and took their
	// time in nanoseconds, summed over calls made side by side.
	asks, took atomic.Int64
}

// built is one Key's form or why it was refused, the builder's to write
// until done is closed.
type built struct {
	f    *Form
	err  error
	done chan struct{}
}

// FormedHere is the forms asked of c that its composer formed afresh rather
// than found, in the shared composition or its own (composer.Registry.FormedHere).
func (c *Forms) FormedHere() int64 {
	c.mu.Lock()
	reg := c.reg
	c.mu.Unlock()
	if reg == nil {
		return 0
	}
	return reg.FormedHere()
}

// LoadedHere is the forms asked of c that its composer read from the kernel
// cache rather than formed (composer.Registry.LoadedHere).
func (c *Forms) LoadedHere() int64 {
	c.mu.Lock()
	reg := c.reg
	c.mu.Unlock()
	if reg == nil {
		return 0
	}
	return reg.LoadedHere()
}

// kernelDevice is CPU t as the kernel cache names it: its architecture, the
// instruction set it forms for and its model; "" where the host names no
// model, and then nothing of it is kept.
func kernelDevice(t *cpu.Target) string {
	name, err := probe.HostName()
	if err != nil || name == "" {
		return ""
	}
	return "cpu|" + runtime.GOOS + "/" + runtime.GOARCH + "|isa=" + strconv.FormatUint(uint64(t.ISA()), 16) + "|" + name
}

// Asks is how many times a form was asked of c, a cached one among them.
func (c *Forms) Asks() int64 { return c.asks.Load() }

// Took is the time Of's calls took: composing, lowering and mapping what
// was not formed yet, finding what was.
func (c *Forms) Took() time.Duration { return time.Duration(c.took.Load()) }

// Forming is the part of Took the composer spent forming requests afresh
// (composer.Registry.Forming).
func (c *Forms) Forming() time.Duration {
	c.mu.Lock()
	reg := c.reg
	c.mu.Unlock()
	if reg == nil {
		return 0
	}
	return reg.Forming()
}

// PassTimes is where Took went: each composer pass's time over every form
// asked of c, and the lowerings' (composer.Registry.PassTimes).
func (c *Forms) PassTimes() map[string]time.Duration {
	c.mu.Lock()
	reg := c.reg
	c.mu.Unlock()
	if reg == nil {
		return nil
	}
	return reg.PassTimes()
}

// Replays is the kernels c's runs of passes took from another walk, and
// those they walked (composer.Registry.Replays).
func (c *Forms) Replays() (replays, walks int64) {
	c.mu.Lock()
	reg := c.reg
	c.mu.Unlock()
	if reg == nil {
		return 0, 0
	}
	return reg.Replays()
}

// Digests is every form asked of c by its composer Key, as a hash of its
// codes (composer.Registry.Digests).
func (c *Forms) Digests() (map[composer.Key]uint64, error) {
	c.mu.Lock()
	reg := c.reg
	c.mu.Unlock()
	if reg == nil {
		return nil, nil
	}
	ds, err := reg.Digests()
	if err != nil {
		return nil, err
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	maps.DeleteFunc(ds, func(k composer.Key, _ uint64) bool { return !c.keys[k] })
	return ds, nil
}

// Of is request req's form, its graph gr at rows rows (BuildForm's apart
// and whole): asked of the registry keeping histories at f32 where f32 is
// set, and forming no int8 or split kernels where float is. Calls for
// different forms compose side by side; one for a form another call is
// building waits for it.
func (c *Forms) Of(req composer.Request, gr *graph.Graph, rows int, apart, whole, f32, float bool) (*Form, error) {
	c.asks.Add(1)
	t0 := time.Now()
	defer func() { c.took.Add(int64(time.Since(t0))) }()
	c.mu.Lock()
	if c.reg == nil {
		if c.shared != nil {
			c.reg = c.shared.registry(c.fan)
		} else {
			c.reg = newCPURegistry(c.fan)
		}
		if c.kernels != nil {
			c.reg.SetKernelCache(c.kernels, kernelDevice(c.Target))
		}
		c.reg32 = c.reg.WithoutHalves(composer.DeviceCPU)
		for i, r := range []*composer.Registry{c.reg, c.reg32} {
			c.float[i] = r.WithoutInt8(composer.DeviceCPU).WithoutSplits(composer.DeviceCPU)
		}
	}
	if c.m == nil {
		c.m = map[composer.Key]*built{}
	}
	reg := c.reg
	i := 0
	if f32 {
		reg, i = c.reg32, 1
	}
	if float {
		reg = c.float[i]
	}
	c.mu.Unlock()
	key, codes, err := reg.Form(req)
	if key != 0 {
		c.mu.Lock()
		if !c.keys[key] {
			if c.keys == nil {
				c.keys = map[composer.Key]bool{}
			}
			c.keys[key] = true
			if c.shared != nil {
				c.shared.hold(key, codes)
			}
		}
		c.mu.Unlock()
	}
	if err != nil {
		return nil, err
	}
	c.mu.Lock()
	if b, ok := c.m[key]; ok {
		c.mu.Unlock()
		<-b.done
		return b.f, b.err
	}
	b := &built{done: make(chan struct{}), err: errors.New("the form's building did not finish")}
	c.m[key] = b
	c.mu.Unlock()
	defer close(b.done)
	if b.f, b.err = BuildForm(c.Target, gr, req.Tables, codes, rows, apart, whole); b.err == nil {
		b.f.Keys = req.Step.Keys
	}
	return b.f, b.err
}

// EnterLong sets whether the calls the composer marked long enter their
// code as system calls (on, as composed) or directly, in every form c
// holds: the arm a measurement of the entry compares against. No step may
// run while it changes.
func (c *Forms) EnterLong(on bool) {
	for _, f := range c.All() {
		for i := range f.Codes {
			f.Codes[i].long = f.Codes[i].marked && on
		}
	}
}

// All is every form c holds.
func (c *Forms) All() []*Form {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]*Form, 0, len(c.m))
	for _, b := range c.m {
		<-b.done
		if b.f != nil {
			out = append(out, b.f)
		}
	}
	return out
}

// Count is how many forms c holds, refused ones among them.
func (c *Forms) Count() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.m)
}

// Close unmaps every form c holds and lets its forms in the shared
// composition go.
func (c *Forms) Close() {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, b := range c.m {
		<-b.done
		if b.f != nil {
			b.f.Close()
		}
	}
	c.m = nil
	if c.shared != nil {
		c.shared.release(slices.Collect(maps.Keys(c.keys)))
	}
	c.keys = nil
}
