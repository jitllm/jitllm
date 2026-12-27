package gpu

import (
	"fmt"
	"sync"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	hw "github.com/jitllm/jitllm/engine/probe"
)

// composerClasses is the composer each class of card forms with: cards of
// one make (hw.GPUName, its ordinal aside), under one API, that state the same of themselves to the
// composer. They form alike, so one card's forms are every other's of its
// class, each card compiling and loading them for itself. Their launch cost
// is the first of them measured: a measurement that differs between two
// cards of one make is the room it was taken in, and forms sized by two of
// them would be composed twice, the same work two ways.
type composerClasses struct {
	mu sync.Mutex
	m  map[string]*composerClass
}

// composerClass is one class's composer, made by the first of its cards to
// form, and its launch cost.
type composerClass struct {
	once     sync.Once
	r        *composer.Registry
	mu       sync.Mutex
	launch   int
	launched bool
}

// launchOf is the class's launch cost: measured, from the first card to
// ask, whose measurement it is.
func (c *composerClass) launchOf(measured int) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.launched {
		c.launch, c.launched = measured, true
	}
	return c.launch
}

// class is the card's composerClass, nil where the card forms with a
// composer of its own: a tier with no classes, or one whose composer a
// fault rewrites.
func (g *devTier) class() *composerClass {
	if g.classSet {
		return g.cls
	}
	g.classSet = true
	if g.composers == nil || g.rewritesComposer() {
		return nil
	}
	k := fmt.Sprintf("%s|%s|%v|%v|%v|%v|%d|%+v", hw.GPUName(g.dev), g.dev.API(), g.kb.poisonScratch, g.kb.dropSegments, g.kb.labelKernels, g.kb.keepJoins, g.kb.splitSpread, g.statedDevice(g.pickLanes()))
	cs := g.composers
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if cs.m == nil {
		cs.m = map[string]*composerClass{}
	}
	c := cs.m[k]
	if c == nil {
		c = &composerClass{}
		cs.m[k] = c
	}
	g.cls = c
	return c
}

// newComposer is the composer the card forms with: a view of its class's,
// or one of its own.
func (g *devTier) newComposer() *composer.Registry {
	var r *composer.Registry
	if c := g.class(); c == nil {
		r = g.ownComposer()
	} else {
		c.once.Do(func() { c.r = g.ownComposer() })
		r = c.r.View()
	}
	if g.kb.kernels != nil {
		r.SetKernelCache(g.kb.kernels, kernelDevice(g.dev))
	}
	return r
}

// kernelDevice is card d as the kernel cache names it: its API, UUID,
// driver, architecture and make; "" where its backend states no UUID or no
// driver, and then nothing of it is kept.
func kernelDevice(d backend.Device) string {
	id := backend.IdentityOf(d)
	dr, ok := d.(backend.Driven)
	if !id.Known() || !ok || dr.DriverVersion() == "" {
		return ""
	}
	arch := ""
	if a, ok := d.(backend.Architected); ok {
		arch = a.Arch()
	}
	return d.API() + "|" + id.Key + "|" + dr.DriverVersion() + "|" + arch + "|" + hw.GPUName(d)
}

// ownComposer is a composer as the card's knobs and faults make it.
func (g *devTier) ownComposer() *composer.Registry {
	r := composer.Default()
	g.rewriteComposer(r)
	// Poisoned scratch poisons the forms' workgroup arrays too: a kernel
	// reading one it never wrote changes the logits.
	if g.kb.poisonScratch {
		r.PoisonWorkgroupMemory()
	}
	if g.kb.keepJoins {
		r.KeepJoins()
	}
	if g.kb.splitSpread > 0 {
		r.SpreadSplits(composer.DeviceGPU, g.kb.splitSpread)
	}
	if g.kb.labelKernels {
		r.LabelKernels()
	}
	if g.kb.dropSegments {
		r.DropSegments(composer.DeviceGPU)
	}
	return r
}
