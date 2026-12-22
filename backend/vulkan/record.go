package vulkan

import "fmt"

// Recording is a command buffer of dispatches recorded once and submitted
// again at each Replay: Vulkan's command buffers are reusable where they are
// not begun one-time, so a launch sequence whose buffers hold still need not
// be encoded again (the descriptor writes, bindings, pushes and barriers of
// every dispatch). It owns its command pool and the descriptor sets its
// dispatches bind, which a submission's pool reset would otherwise reclaim.
// It is replayed on the context or queue it was recorded on, one replay at a
// time, and each Replay waits for the device, so Free may follow any Replay.
type Recording struct {
	c    *Ctx
	pool CmdPool
	cmd  CmdBuffer
	// sets are the descriptor pools its dispatches' sets came from, the last
	// with used of its batchSets taken.
	sets []DescPool
	used int
	b    Batch
	// The structs the driver reads by address at recording, here rather than
	// on a stack that may move under a uintptr field.
	bi  cmdBeginI
	ps  poolSize
	dp  descPoolCI
	da  descSetAI
	lay DescLayout
	set DescSet
}

// BeginRecording starts a recording on the context's own line; see Recording.
func (c *Ctx) BeginRecording() (*Recording, error) { return c.rec.beginRecording() }

// BeginRecording starts a recording on the queue; see Recording.
func (q *Queue) BeginRecording() (*Recording, error) { return q.r.beginRecording() }

// Replay submits x on the context's own line and waits for it.
func (c *Ctx) Replay(x *Recording) error { return c.rec.replay(x) }

// Replay submits x on the queue and waits for it.
func (q *Queue) Replay(x *Recording) error { return q.r.replay(x) }

func (r *rec) beginRecording() (*Recording, error) {
	c := r.c
	x := &Recording{c: c}
	cpc := cmdPoolCI{sType: stCmdPoolCI, family: c.family}
	if err := check(c.l.vkCreateCommandPool(c.dev, up(&cpc), nil, up(&x.pool)), "vkCreateCommandPool"); err != nil {
		return nil, err
	}
	cba := cmdBufAI{sType: stCmdBufAlloc, pool: uint64(x.pool), level: 0, count: 1}
	if err := check(c.l.vkAllocateCommandBuffers(c.dev, up(&cba), up(&x.cmd)), "vkAllocateCommandBuffers"); err != nil {
		x.Free()
		return nil, err
	}
	x.bi = cmdBeginI{sType: stCmdBufBegin}
	if err := check(c.l.vkBeginCommandBuffer(x.cmd, up(&x.bi)), "vkBeginCommandBuffer"); err != nil {
		x.Free()
		return nil, err
	}
	x.b = Batch{r: r, rc: x, open: true}
	return x, nil
}

// Encode records one dispatch of k over bufs into x.
func (x *Recording) Encode(k *Kernel, groups int, bufs ...*Buf) error {
	if !x.b.open {
		return fmt.Errorf("vulkan: a dispatch encoded into an ended recording")
	}
	return x.b.Encode(k, groups, bufs...)
}

// End closes x's command buffer: it replays from here, and records no more.
func (x *Recording) End() error {
	if !x.b.open {
		return x.b.err
	}
	x.b.open = false
	if x.b.err != nil {
		return x.b.err
	}
	x.b.err = check(x.c.l.vkEndCommandBuffer(x.cmd), "vkEndCommandBuffer")
	return x.b.err
}

// Len is the dispatches x holds.
func (x *Recording) Len() int { return x.b.n }

func (r *rec) replay(x *Recording) error {
	if x.b.open || x.b.err != nil {
		return fmt.Errorf("vulkan: replaying a recording that was not ended cleanly")
	}
	if x.b.n == 0 {
		return nil
	}
	s := &r.scr
	s.rcmd = x.cmd
	s.rsi = submitInfo{sType: stSubmitInfo, nCmd: 1, pCmd: uintptr(up(&s.rcmd))}
	return r.run(&s.rsi)
}

// allocSet is one descriptor set for a dispatch of x, from a pool of its own.
func (x *Recording) allocSet(layout DescLayout) (DescSet, error) {
	c := x.c
	if len(x.sets) == 0 || x.used == batchSets {
		x.ps = poolSize{kind: descStorageBuffer, count: batchSets * batchBufs}
		x.dp = descPoolCI{sType: stDescPoolCI, maxSets: batchSets, nSizes: 1, pSizes: uintptr(up(&x.ps))}
		var p DescPool
		err := check(c.l.vkCreateDescriptorPool(c.dev, up(&x.dp), nil, up(&p)), "vkCreateDescriptorPool")
		if err != nil {
			return 0, err
		}
		x.sets, x.used = append(x.sets, p), 0
	}
	x.lay = layout
	x.da = descSetAI{sType: stDescSetAlloc, pool: uint64(x.sets[len(x.sets)-1]), n: 1, pSets: uintptr(up(&x.lay))}
	if err := check(c.l.vkAllocateDescriptorSets(c.dev, up(&x.da), up(&x.set)), "vkAllocateDescriptorSets"); err != nil {
		return 0, err
	}
	x.used++
	return x.set, nil
}

// Free releases x's command buffer and sets. No replay of it may be pending,
// which Replay's wait guarantees.
func (x *Recording) Free() {
	c := x.c
	if x.pool != 0 {
		c.l.vkDestroyCommandPool(c.dev, x.pool, nil)
		x.pool, x.cmd = 0, 0
	}
	for _, p := range x.sets {
		c.l.vkDestroyDescriptorPool(c.dev, p, nil)
	}
	x.sets = nil
	x.b.open = false
}
