package cpudev

import (
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/format/jlm"
)

// Execs is the CPU device as an instance opens it (engine.ExecutionDevice), its
// executions composed with the CPU's own options: float forms and the
// serving split. One per option set, so two instances on one CPU with the
// same options hold the same device.
type Execs struct {
	c            *CPU
	float, split bool
}

// Execs is c with float forms and the serving split as asked.
func (c *CPU) Execs(float, split bool) *Execs {
	c.mu.Lock()
	defer c.mu.Unlock()
	k := [2]bool{float, split}
	if c.execs == nil {
		c.execs = map[[2]bool]*Execs{}
	}
	if x := c.execs[k]; x != nil {
		return x
	}
	x := &Execs{c: c, float: float, split: split}
	c.execs[k] = x
	return x
}

// CPU is the device x composes for.
func (x *Execs) CPU() *CPU { return x.c }

// HoldModel and ReleaseModel are the CPU's (device.ModelOwner).
func (x *Execs) HoldModel(model uint64)    { x.c.HoldModel(model) }
func (x *Execs) ReleaseModel(model uint64) { x.c.ReleaseModel(model) }

// Attached is the CPU's (engine.ModelScratch).
func (x *Execs) Attached(model uint64, mk func() any) any { return x.c.Attached(model, mk) }

// NewQuota is the CPU's (engine.FrameKeeper).
func (x *Execs) NewQuota(model, bytes uint64) *Quota { return x.c.NewQuota(model, bytes) }

// Frames is quota q's view of model's frames on the CPU (Quota.Frames),
// made by mk on the first ask; the frames themselves for a quota of no
// CPU's (engine.FrameKeeper).
func (x *Execs) Frames(q *Quota, model uint64, mk func(...jlm.FramesOption) (*jlm.Frames, error)) (*jlm.Frames, error) {
	if cq, ok := q, q != nil; ok {
		return cq.Frames(mk)
	}
	return x.c.Frames(model, mk)
}

// Close closes the CPU.
func (x *Execs) Close() { x.c.Close() }

// AttachExecution attaches an instance's execution (engine.ExecutionAttacher).
func (x *Execs) AttachExecution(st ExecutionSetup) device.BlockPlacer {
	q := st.Quota
	return x.c.Attach(Setup{Model: st.Model, Frames: st.Frames, Float: x.float, Split: x.split, NoFuse: st.NoFuse,
		Chunk: st.Chunk, Tries: st.Tries, Runs: st.Runs, Quota: q, Width: st.Width, Seqs: st.Seqs,
		Streams: st.Streams, ConvLens: st.ConvLens, Trace: st.Trace, Route: st.Route, LongCall: st.LongCall})
}
