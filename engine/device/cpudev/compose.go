package cpudev

import (
	"errors"
	"sync"
	"sync/atomic"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// Composer is the CPU device's composition for one instance: the model's
// forms on this CPU (Forms), the target they are composed for -- its ISA,
// its workers and the launch words its profile states, probed once -- the
// float reference where it is asked for, and the first error a form met.
type Composer struct {
	forms   *Forms
	isa     cpu.ISA
	target  *cpu.Target
	store   *tune.Store
	workers int
	float   bool
	launch  int
	// longCall is the work of a call that enters as a system call
	// (composer.Device.LongCall).
	longCall int64
	probed   bool
	mu       sync.Mutex
	err      error
	// placing counts the placement calls open (Place): a form is made
	// inside one and nowhere else.
	placing atomic.Int32
}

// Place opens the composer for one placement call, and its result closes it.
// The call is one burst of the forms' registry (Forms.Burst): the forms it
// makes one after another share their walks as forms made side by side do.
func (c *Composer) Place() func() {
	c.placing.Add(1)
	end := c.forms.Burst()
	return func() {
		end()
		c.placing.Add(-1)
	}
}

// NewComposer is a composition through forms for the CPU t states and
// workers workers, priced from its profile in store (tune.Store.Host);
// float forms the float reference.
func NewComposer(forms *Forms, t *cpu.Target, workers int, float bool, store *tune.Store) *Composer {
	return &Composer{forms: forms, isa: t.ISA(), target: t, store: store, workers: workers, float: float, longCall: LongCall}
}

// LongCall is the instructions a call issues (cost.CallIssued) at and past
// which it enters its code as a system call (cpu.Code.CallLong): about 1.7
// ms on a Xeon E5-2680 v4 core and 0.8 ms on an M4's. The entry itself is
// 30 ns, but the runtime hands the P of a call past one sysmon tick (20 us)
// to another thread when no P is idle, as in a pool as wide as GOMAXPROCS,
// and that costs a 1B decode about 3 us a call: 6% when its 160 us
// projections entered this way. Past this, a model's head calls enter as
// system calls at no measured cost, and the projections' calls, hundreds
// of microseconds, stay direct.
const LongCall = 1 << 22

// SetLongCall sets the work of a call that enters as a system call: 0 the
// device's (LongCall), negative none, every call entered directly.
func (c *Composer) SetLongCall(work int64) {
	switch {
	case work == 0:
		c.longCall = LongCall
	case work < 0:
		c.longCall = 0
	default:
		c.longCall = work
	}
}

// Target is the composer's description of a CPU of ISA isa and workers
// workers.
func Target(isa cpu.ISA, workers int) composer.Device {
	return composer.Device{Kind: composer.DeviceCPU, Slots: max(workers, 1), Lanes: 8, ISA: uint64(isa), ExactDiv: true}
}

// Lowers says the composer lowers kernels for this CPU.
func (c *Composer) Lowers() bool { return composer.LowersCPU(uint64(c.isa)) }

// ISA is the CPU's instruction set the forms are composed for.
func (c *Composer) ISA() cpu.ISA { return c.isa }

// Device is the target the forms are composed for.
func (c *Composer) Device() composer.Device {
	d := Target(c.isa, c.workers)
	if !c.probed {
		// The first composition on a CPU the store holds no profile of
		// measures it (tune.Store.Measure).
		c.store.Measure(c.target, nil, false)
		if p, ok := c.store.Host(c.target); ok {
			c.launch = p.Device.LaunchWords()
		}
		c.probed = true
	}
	d.Launch = c.launch
	d.LongCall = c.longCall
	d.Code = c.target.ThreadCode()
	dc := c.target.DataCache()
	d.DataSet, d.DataWays = dc.Set, dc.Ways
	return d
}

// Form is request req's form of graph gr at rows rows, through the model's
// cache.
func (c *Composer) Form(req composer.Request, gr *graph.Graph, rows int, apart, whole, f32 bool) (*Form, error) {
	if c.placing.Load() == 0 {
		return nil, DeclineError{Why: nn.DeclineNotFormed,
			Err: errors.New("the CPU device composes only inside a placement: a step composes nothing")}
	}
	return c.forms.Of(req, gr, rows, apart, whole, f32, c.float)
}

// Digests is every form asked of c by its composer Key, as a hash of its
// codes (composer.Registry.Digests).
func (c *Composer) Digests() (map[composer.Key]uint64, error) { return c.forms.Digests() }

// Replays is the kernels the composer's runs of passes took from another
// walk, and those they walked.
func (c *Composer) Replays() (replays, walks int64) { return c.forms.Replays() }

// FormedHere is the forms the composer formed afresh (Forms.FormedHere).
func (c *Composer) FormedHere() int64 { return c.forms.FormedHere() }

// Decline is the reason err declines its form by, the first error kept.
func (c *Composer) Decline(err error) nn.Decline {
	c.Note(err)
	return declineOf(err)
}

// declineOf is the reason err declines its form by.
func declineOf(err error) nn.Decline {
	var d DeclineError
	if errors.As(err, &d) {
		return d.Why
	}
	return nn.DeclineNotFormed
}

// Note keeps err where no error is kept yet.
func (c *Composer) Note(err error) {
	c.mu.Lock()
	if c.err == nil {
		c.err = err
	}
	c.mu.Unlock()
}

// Err is the first error a form met, nil for none.
func (c *Composer) Err() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.err
}

// Block is a block's composed forms on the CPU device: its graph, the form
// of one row and the rows' form, or why each is not served.
type Block struct {
	Graph *graph.Graph
	F     *Form
	Rows  *Form
	// Cut, where set, is the width of the cut row the block reads: the
	// second half of a block cut in two (nn.BlockSpec.Cut), formed with its
	// input and output buffers apart (Call.IO).
	Cut int
	// CutReads is the streams of a cut block's graph that it reads past the
	// first (cutReads).
	CutReads uint64
	// SideOff is where the block's slice of the rows' per-layer inputs
	// starts in each row: the call binds the side input there, so blocks
	// that differ by their slice alone share a form.
	SideOff int
	Why     nn.Decline
	// Err is what broke the block's statement, where that is why
	// (nn.BlockSpec.Err).
	Err error
	// RowsWhy is why the rows' form is not served, where it is not, and
	// RowsErr the composer's error behind it.
	RowsWhy nn.Decline
	RowsErr error
	// Bidir says the block attends bidirectionally inside a prompt's runs,
	// Windowed that its rows read the windows the call was handed
	// (nn.BlockSpec.Windowed).
	Bidir, Windowed bool
	// Rec is a linear block (nn.BlockSpec.Rec).
	Rec bool
}
