package backend

import "time"

// Lane is a stream of host-to-device copies a device runs beside its
// sessions' work and unordered with it: a host thread other than a session's
// queues copies there while a kernel of the session waits on a word one of
// them moves (ir.OpGate). Nothing on it blocks the calling thread: a copy is
// queued, and Wait polls for the copies queued so far.
//
// A lane is driven by one goroutine at a time, locked to its OS thread, which
// calls Bind once before any other call. Its calls never take the device's
// own serialisation, so they run while a session waits on the device.
type Lane interface {
	// Bind readies the calling thread to drive the lane.
	Bind() error
	// WriteAt queues a copy of p to b at off. p stays unchanged until Wait
	// has returned: a copy from page-locked memory reads it when the lane
	// reaches it.
	WriteAt(b Buf, off int, p []byte) error
	// Wait polls until every copy queued so far has landed, at most bound.
	Wait(bound time.Duration) error
	// Close gives the lane back; the device's Close also does.
	Close()
}

// Laner is an optional Device that opens lanes. CUDA implements it with a
// non-blocking stream and an event polled with cuEventQuery.
type Laner interface {
	NewLane() (Lane, error)
}
