package cpudev

import (
	"github.com/jitllm/jitllm/format/jlm"
	"sync/atomic"
)

// ExecutionSetup is what an instance hands a device it runs blocks on when
// it attaches its execution: the model, its frames there and its quota of
// them (nil for an instance sharing its parent's), the fusion and prompt
// policy, the counters of fused runs, the geometry its lanes are sized for,
// and a trace of each block's output.
type ExecutionSetup struct {
	Model                uint64
	Frames               *jlm.Frames
	Quota                *Quota
	NoFuse               bool
	Chunk                int
	Tries, Runs          *atomic.Int64
	Width, Seqs, Streams int
	ConvLens             []int
	Trace                func(li int)
	// Route, where set, is called with every routed call's selection
	// (Routed); nil traces nothing.
	Route func(*Routed)
	// LongCall is the work of a host call that enters its code as a system
	// call: 0 the device's, negative none.
	LongCall int64
}

// Routed is one call of mixture block Li over N rows, as its experts are
// paged in: each row's position (Pos) and its K picks (Picks, row after
// row, exactly the selection the experts' codes read); the rows the code
// making the router's product read (In, Width floats a row) and that
// product as its kernel phase left it (Out, E a row), each nil where the
// form holds none. Step says a decode step's call rather than a prompt's.
// The slices are the device's own, valid only during the call.
type Routed struct {
	Li, N, K, Width, E int
	Step               bool
	Pos, Picks         []uint32
	In, Out            []float32
}

// RecRewinder is a device whose linear blocks can take back one step of a
// session's recurrent state: a speculative verification steps the summary
// over drafted tokens a rejection must undo, and a recurrence cannot be
// rewound by position as attention can. RecMark records where the session's
// state is; RecRewind returns it there, and is honest about when it cannot --
// more than one step since the mark, or a state the device keeps in one copy.
// StatedParts is a device running a vision tower's parts apart from its
// blocks: a square's entry, picture class class's of sample format px, over
// the picture's words into its n patch rows; a banded entry's band, its band
// form key over the band the request names, added into its accumulator,
// every band before the entry; the head over the rows the last block left
// into the projected rows; and tap j over the rows its block left. req is
// the square's request words and pos its live rows and positions.
type StatedParts interface {
	Entry(class int, px uint8, pic, req, pos []uint32, n int, rows []float32) error
	Band(class int, key uint8, pic, req, pos []uint32, n int) error
	Head(n int, req, pos []uint32, in, out []float32) error
	Tap(j, n int, req, pos []uint32, in, out []float32) error
}
