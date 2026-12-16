package vulkan

import (
	"math"

	"github.com/jitllm/jitllm/backend/ffi"
)

// kernelClock is what SetKernelClock arms: on is asked at each batch's
// start, and add is told each timed dispatch's device microseconds.
type kernelClock struct {
	on  func() bool
	add func(name string, us float32)
}

// BatchSpan is the name the kernel clock reports a whole batch under: its
// first dispatch's start to its last's end on the device clock, once per
// submission. Against the kernels' sum it is the device's idle time inside
// a batch; against the wall it is the host's.
const BatchSpan = "(vulkan batch)"

// SetKernelClock arms per-dispatch device timing: while on reports true at a
// batch's start, a timestamp query is written after each dispatch and read
// once the submission is waited for, and add is told each dispatch's device
// microseconds by entry point, and each batch's span as BatchSpan. A
// measurement instrument: the queries are written between dispatches the
// batch's barrier already orders, so they cost a write each and no
// concurrency, but nothing arms them by default.
func (c *Ctx) SetKernelClock(on func() bool, add func(name string, us float32)) {
	c.clock = kernelClock{on: on, add: add}
}

// tsQueries is one line's timestamp pool: query 0 before the first dispatch,
// query i+1 after dispatch i.
type tsQueries struct {
	pool  QueryPool
	on    bool
	kerns []*Kernel
	ticks []uint64
}

type queryPoolCI struct {
	sType uint32
	_     uint32
	pNext uintptr
	flags uint32
	kind  uint32
	count uint32
	stats uint32
}

const (
	stQueryPoolCI  = 11
	queryTimestamp = 2
	stageBottom    = 0x2000
	query64Wait    = 0x1 | 0x2 // VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT
)

func (l *Loader) loadQueries(lib *ffi.Lib) {
	l.vkCreateQueryPool = ffi.Fn4[Result, Device, up, up, up](lib, "vkCreateQueryPool")
	l.vkDestroyQueryPool = ffi.Fn3[ffi.None, Device, QueryPool, up](lib, "vkDestroyQueryPool")
	l.vkCmdResetQueryPool = ffi.Fn4[ffi.None, CmdBuffer, QueryPool, uint32, uint32](lib, "vkCmdResetQueryPool")
	l.vkCmdWriteTimestamp = ffi.Fn4[ffi.None, CmdBuffer, uint32, QueryPool, uint32](lib, "vkCmdWriteTimestamp")
	l.vkGetQueryPoolResults = ffi.Fn8[Result, Device, QueryPool, uint32, uint32, uint64, up, uint64, uint32](lib, "vkGetQueryPoolResults")
}

// timestampPeriod is VkPhysicalDeviceLimits.timestampPeriod, the float at byte
// 424 of the limits: after maxSampleMaskWords (416) and
// timestampComputeAndGraphics (420).
func (p *physProps) timestampPeriod() float32 { return math.Float32frombits(uint32(p.limits[53])) }

// begin arms the batch r has just begun, when the clock is on.
func (t *tsQueries) begin(r *rec) {
	c := r.c
	t.on = c.clock.on != nil && c.tsPeriod > 0 && c.clock.on()
	if !t.on {
		return
	}
	if t.pool == 0 {
		ci := queryPoolCI{sType: stQueryPoolCI, kind: queryTimestamp, count: batchSets + 1}
		if check(c.l.vkCreateQueryPool(c.dev, up(&ci), nil, up(&t.pool)), "vkCreateQueryPool") != nil {
			t.on, t.pool = false, 0
			return
		}
		t.kerns, t.ticks = make([]*Kernel, batchSets), make([]uint64, batchSets+1)
	}
	c.l.vkCmdResetQueryPool(r.cmd, t.pool, 0, batchSets+1)
	c.l.vkCmdWriteTimestamp(r.cmd, stageBottom, t.pool, 0)
}

// stamp writes the query after dispatch i, of k.
func (t *tsQueries) stamp(r *rec, i int, k *Kernel) {
	if !t.on {
		return
	}
	t.kerns[i] = k
	r.c.l.vkCmdWriteTimestamp(r.cmd, stageBottom, t.pool, uint32(i+1))
}

// read hands the n dispatches of the batch just waited for to the clock.
func (t *tsQueries) read(r *rec, n int) {
	if !t.on || n == 0 {
		return
	}
	t.on = false
	c := r.c
	if check(c.l.vkGetQueryPoolResults(c.dev, t.pool, 0, uint32(n+1), uint64(8*(n+1)), up(&t.ticks[0]), 8, query64Wait), "vkGetQueryPoolResults") != nil {
		return
	}
	us := func(a, b uint64) float32 { return float32(float64(b-a) * float64(c.tsPeriod) / 1e3) }
	for i := range n {
		c.clock.add(kernName(t.kerns[i]), us(t.ticks[i], t.ticks[i+1]))
		t.kerns[i] = nil
	}
	c.clock.add(BatchSpan, us(t.ticks[0], t.ticks[n]))
}

func (t *tsQueries) free(r *rec) {
	if t.pool != 0 {
		r.c.l.vkDestroyQueryPool(r.c.dev, t.pool, nil)
		t.pool = 0
	}
}
