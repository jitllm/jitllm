package engine

import (
	"fmt"
	"time"

	"github.com/jitllm/jitllm/nn"
)

// embedRows is set for the length of one routed step of EmbedSteps: the
// step's rows are pooled, run by run, into outs before the step hands its
// scratch back (stepRouted).
type embedRows struct {
	outs [][]float32
	norm float32
}

// pool reads each run's vector out of the step's final rows, which lead in
// run order (no run wants logits).
func (e *embedRows) pool(s *Instance, runs []Run) error {
	w := s.c.NEmbd
	at := 0
	for i := range runs {
		n := len(runs[i].Tokens)
		clear(e.outs[i])
		if s.readout == nil || !s.readout.Pool(s.bx[at*w:(at+n)*w], n, nil, e.outs[i], false, e.norm) {
			return fmt.Errorf("model: the embedding readout has no composed form on this instance: %v", s.prepErr())
		}
		at += n
	}
	return nil
}

// stepEnd is where the step of EmbedSteps starting at seqs[a] ends, and its
// rows: as many sequences as fit width rows (the instance's StepRows), at
// most most of them, and where page is not 0, as many as the device's room
// holds whole pages of history for -- each sequence its own session's pages.
func stepEnd(seqs [][]int32, a, most, room, page, width int) (b, rows int) {
	hist := 0
	for b = a; b < len(seqs) && b-a < most && rows+len(seqs[b]) <= width; b++ {
		if page > 0 {
			if hist += (len(seqs[b]) + page - 1) / page * page; b > a && hist > room {
				break
			}
		}
		rows += len(seqs[b])
	}
	return b, rows
}

// StepSequences is the most of seqs one step of EmbedSteps carries, and so
// the sessions it can use: the sequences fit a step's MaxStepRows rows.
func StepSequences(seqs [][]int32) int { return stepSequences(seqs, 0, 0, MaxStepRows) }

// stepSequences is StepSequences within room positions of history in pages
// of page positions, a page of 0 bounding nothing, and steps of width rows.
func stepSequences(seqs [][]int32, room, page, width int) int {
	most := min(len(seqs), 1)
	for a := 0; a < len(seqs); {
		b, _ := stepEnd(seqs, a, len(seqs), room, page, width)
		most = max(most, b-a)
		a = max(b, a+1)
	}
	return most
}

// histRoom is the history the instance's devices take without evicting a
// page, and the positions a page holds (nn.KVRoomer); a page of 0 bounds
// nothing. A step's sessions each hold their own pages, so a step past it
// would send history home or move blocks off the card. s.mu held.
func (s *Instance) histRoom() (room, page int) {
	if kr, ok := s.ldCand.(nn.KVRoomer); ok && s.devCount() > 0 {
		return kr.KVRoom()
	}
	return 0, 0
}

// StepSessions is the sessions EmbedSteps uses for seqs on in: as many as a
// step holds where in steps them as rows, one where each sequence runs
// alone.
func (e *Embedder) StepSessions(in *Instance, seqs [][]int32) int {
	if e.skipDense {
		return 1
	}
	in.mu.Lock()
	defer in.mu.Unlock()
	if !in.embedsAsRows() {
		return 1
	}
	room, page := in.histRoom()
	return max(stepSequences(seqs, room, page, in.StepRows()), 1)
}

// EmbedSteps embeds seqs[i] into out[i], normalised as EmbedNorm's norm
// asks, through the sessions sess, which all lease one instance
// (Session.Acquire). Sequences go as rows of routed steps across the
// sessions (StepRuns), up to len(sess) sequences and MaxStepRows rows a
// step, so one pass over the weights carries every sequence of the step,
// each attending inside its own session's history and pooled from its own
// rows. A sequence that cannot share a step -- a non-causal model's, a
// placement the routed arm refuses or with no block on a device, a
// sequence wider than a step -- or one whose step the measured costs say
// is slower (embedCost) is embedded alone on sess[0], the same answer
// within the reduction-order band. out[i] is made as wide as
// Embed's vector where it is not.
func (e *Embedder) EmbedSteps(sess []*Session, seqs [][]int32, norm int, out [][]float32) error {
	if len(sess) == 0 || len(out) != len(seqs) {
		return fmt.Errorf("model: EmbedSteps: %d sessions, %d sequences and %d vectors", len(sess), len(seqs), len(out))
	}
	if err := sess[0].needsLogits(); err != nil {
		return fmt.Errorf("model: EmbedSteps: the first session embeds alone: %w", err)
	}
	l := sess[0].lease
	if l == nil {
		return fmt.Errorf("model: EmbedSteps: the session holds no lease (Session.Acquire)")
	}
	in := l.Instance
	for i, se := range sess {
		if se.lease == nil || se.lease.Instance != in {
			return fmt.Errorf("model: EmbedSteps: session %d leases another instance: a step runs on one", i)
		}
		se.leave(in)
	}
	in.mu.Lock()
	defer in.mu.Unlock()
	e.Use(in)
	for i, ids := range seqs {
		if len(ids) == 0 {
			return fmt.Errorf("model: EmbedSteps: sequence %d has no tokens", i)
		}
		if n := e.MaxTokens(); n > 0 && len(ids) > n {
			return fmt.Errorf("model: %d tokens, and this model embeds at most %d", len(ids), n)
		}
	}
	width := len(e.pooled)
	if e.skipDense {
		width = e.m.Cfg.NEmbd
	}
	for i := range out {
		if len(out[i]) != width {
			out[i] = make([]float32, width)
		}
	}
	rowsOK := len(sess) > 1 && !e.skipDense && in.embedsAsRows()
	room, page := in.histRoom()
	step := 0
	if rowsOK {
		step = in.StepRows()
	}
	for a := 0; a < len(seqs); {
		b, rows := a, 0
		if rowsOK {
			b, rows = stepEnd(seqs, a, len(sess), room, page, step)
		}
		if b-a >= 2 && in.embCost.stepWins(b-a, rows) {
			t0 := time.Now()
			done, err := e.embedStep(in, sess[:b-a], seqs[a:b], norm, out[a:b], rows)
			if err != nil {
				return err
			}
			if done {
				in.embCost.step.add(rows, time.Since(t0).Seconds())
				a = b
				continue
			}
			rowsOK = false
		}
		b = max(b, a+1)
		for ; a < b; a++ {
			if err := in.use(sess[0]); err != nil {
				return err
			}
			t0 := time.Now()
			v, err := e.EmbedNorm(seqs[a], norm)
			if err != nil {
				return err
			}
			in.embCost.alone.add(len(seqs[a]), time.Since(t0).Seconds())
			copy(out[a], v)
		}
	}
	return nil
}

// embedCost is what the instance's embeddings measured each way: alone, a
// sequence a prefill, and as rows of a step across sessions. n counts the
// decisions.
type embedCost struct {
	alone, step armCost
	n           int
}

// stepWins says k sequences of rows rows in all take less time as one step
// than one after another, by the fits so far. An arm not measured yet is
// tried, the step first; every embedRetry-th decision takes the arm the
// fits refuse, so a first call's cold cost does not decide for good.
func (c *embedCost) stepWins(k, rows int) bool {
	fs, ps, ok := c.step.fit()
	if !ok {
		return true
	}
	fa, pa, ok := c.alone.fit()
	if !ok {
		return false
	}
	r := float64(rows)
	wins := fs+ps*r < float64(k)*fa+pa*r
	c.n++
	if c.n%embedRetry == 0 {
		return !wins
	}
	return wins
}

// embedRetry is how often stepWins measures the arm it would not take.
const embedRetry = 64

// armCost is an arm's measured seconds as fixed + perRow*rows, a
// least-squares fit over its calls with the older ones decayed, so a
// placement that moves is followed. An arm's first call is not counted: it
// pays what the arm builds the first time it runs.
type armCost struct {
	w, x, y, xx, xy float64
	seen            bool
}

func (a *armCost) add(rows int, sec float64) {
	if !a.seen {
		a.seen = true
		return
	}
	const keep = 0.8
	x := float64(rows)
	a.w = a.w*keep + 1
	a.x = a.x*keep + x
	a.y = a.y*keep + sec
	a.xx = a.xx*keep + x*x
	a.xy = a.xy*keep + x*sec
}

// fit is the arm's fixed and per-row seconds: a line once its calls span
// sizes a quarter of their mean apart or more, before that -- or where the
// line has a cost below zero -- its seconds a row; false before any call.
func (a *armCost) fit() (fixed, perRow float64, ok bool) {
	if !a.seen {
		return 0, 0, false
	}
	if a.w == 0 || a.x == 0 {
		return 0, 0, true
	}
	mean, d := a.x/a.w, a.w*a.xx-a.x*a.x
	if a.w >= 2 && d/(a.w*a.w) >= mean*mean/16 {
		perRow = (a.w*a.xy - a.x*a.y) / d
		if fixed = (a.y - perRow*a.x) / a.w; fixed >= 0 && perRow >= 0 {
			return fixed, perRow, true
		}
	}
	return 0, a.y / a.x, true
}

// embedStep runs seqs as one routed step on in, sequence i on sess[i] from
// position zero, and pools each into out[i]. false is a step the routed arm
// does not take, nothing run.
func (e *Embedder) embedStep(in *Instance, sess []*Session, seqs [][]int32, norm int, out [][]float32, rows int) (bool, error) {
	runs := in.embRuns[:0]
	defer func() { clear(runs); in.embRuns = runs[:0] }()
	for i, ids := range seqs {
		if err := in.useRoom(sess[i]); err != nil {
			return false, err
		}
		in.Reset()
		runs = append(runs, Run{Instance: in, Session: sess[i], Tokens: ids})
	}
	if err := in.use(sess[0]); err != nil {
		return false, err
	}
	in.rowsRuns = runs
	defer in.rowsDone()
	if err := reserveRuns(runs); err != nil {
		return false, err
	}
	if err := roomRuns(runs, rows); err != nil {
		return false, err
	}
	if !routedStepper(runs, rows) {
		return false, nil
	}
	in.embStep = embedRows{outs: out, norm: float32(norm)}
	defer func() { in.embStep = embedRows{} }()
	if _, err := stepRouted(runs, rows); err != nil {
		return false, err
	}
	return true, nil
}

// embedsAsRows says the instance's embedding runs can go as rows of a
// routed step across sessions: a causal model whose readout pools each
// sequence's rows of one stream, with no row windows and nothing the prompt
// carries to encode outside the step, and a block on a device that steps the
// sessions' rows as one pass over its weights. The CPU device runs a step's
// sessions one after another (cpudev's sessionRows), which saves no pass.
//
// The bar is "the prompt encodes nothing outside a step", which is what a run
// the prompt's inputs go through means -- not "no pictures". A model whose
// prompt carries a clip has the same rows to encode as one carrying a
// picture, and asking only about pictures let it through.
func (s *Instance) embedsAsRows() bool {
	c := s.c
	return !c.NonCausal && c.Streams() == 1 && !s.m.ReadsAPromptInput() && s.readout != nil && s.devCount() > 0 &&
		!s.blocksReadRowWindows()
}
