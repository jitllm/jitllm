package backend

import "sync/atomic"

// Owned is what a set of devices holds of the drivers' objects (see
// Counters.OwnedNow): devices opened and not yet Closed, queues made by NewQueue and
// not yet Closed by their owner, and on CUDA the kernels loaded and not yet
// Closed and the recordings made and not yet Freed -- driver memory a
// buffer count does not see. A queue counts until its own Close even when
// its device closed first and the driver reclaimed it there: the count is of
// what the engine owns, so a session that forgets its queue shows here even on
// a backend whose device Close tidies up after it.
//
// It exists for leak gates. An OS thread count cannot tell a driver object kept
// alive from the Go runtime keeping an idle thread (the runtime never destroys
// an M except under a goroutine that exits locked), so a gate counts the
// objects themselves.
type Owned struct {
	Devices, Queues, Kernels, Recordings int64
}

// once is a Close that counts down exactly once.
type once struct{ done atomic.Bool }

func (o *once) release(n *atomic.Int64) {
	if o.done.CompareAndSwap(false, true) {
		n.Add(-1)
	}
}
