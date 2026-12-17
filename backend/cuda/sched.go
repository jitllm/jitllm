package cuda

import (
	"fmt"

	"github.com/samyfodil/jit/cfunc"
)

// How a thread waiting for the device waits: the context's scheduling
// flags (the CUDA Driver API reference, cuCtxCreate). Auto spins while the
// context's active count is below the host's processors and yields past
// it; spin polls the device; yield polls and yields the processor between
// polls; blocking sync sleeps on a primitive the driver wakes.
const (
	SchedAuto     = 0
	SchedSpin     = 1
	SchedYield    = 2
	SchedBlocking = 4
	schedMask     = 7
)

// loadSched binds cuCtxSetFlags and cuCtxGetFlags (CUDA 12.1), optional: a
// driver without them keeps the flags the context was made with.
func (drv *Driver) loadSched(lib *cfunc.Lib) {
	if !lib.Has("cuCtxSetFlags") || !lib.Has("cuCtxGetFlags") {
		return
	}
	drv.cuCtxSetFlags = cfunc.Fn1[CUresult, uint32](lib, "cuCtxSetFlags")
	drv.cuCtxGetFlags = cfunc.Fn1[CUresult, *uint32](lib, "cuCtxGetFlags")
}

// SetSchedule sets how a thread waiting for the context's work waits, one of
// the Sched constants. The calling thread must have the context current.
func (d *Device) SetSchedule(sched uint32) error {
	if sched&^schedMask != 0 || sched&(sched-1) != 0 {
		return fmt.Errorf("cuda: %d is not one scheduling flag", sched)
	}
	if d.drv.cuCtxSetFlags == nil {
		return fmt.Errorf("cuda: this driver cannot change a context's scheduling (cuCtxSetFlags, CUDA 12.1)")
	}
	var cur uint32
	if err := d.drv.call(d.drv.cuCtxGetFlags(&cur), "cuCtxGetFlags"); err != nil {
		return err
	}
	return d.drv.call(d.drv.cuCtxSetFlags(cur&^schedMask|sched), "cuCtxSetFlags")
}

// Schedule is the context's scheduling flag. The calling thread must have
// the context current.
func (d *Device) Schedule() (uint32, error) {
	if d.drv.cuCtxGetFlags == nil {
		return 0, fmt.Errorf("cuda: this driver cannot say a context's scheduling (cuCtxGetFlags, CUDA 12.1)")
	}
	var cur uint32
	if err := d.drv.call(d.drv.cuCtxGetFlags(&cur), "cuCtxGetFlags"); err != nil {
		return 0, err
	}
	return cur & schedMask, nil
}

// NewMark makes an event that marks a point in a stream and times nothing
// (CU_EVENT_DISABLE_TIMING), the cheaper kind to poll.
func (drv *Driver) NewMark() (*Event, error) {
	if drv.cuEventQuery == nil {
		return nil, fmt.Errorf("cuda: this driver has no events")
	}
	var e CUevent
	if err := drv.call(drv.cuEventCreate(&e, 2), "cuEventCreate"); err != nil {
		return nil, err
	}
	return &Event{drv, e}, nil
}
