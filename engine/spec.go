package engine

import (
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/nn"
)

// Speculative decoding with the model's own multi-token-prediction block
// (jlm.Config.PredictionBlocks). Draft row q carries the token x_q and the trunk's normed
// hidden state h_{q-1} (zero at q = 0) and predicts the token at q+1 through
// its projection, one ordinary block of the architecture and the head; a drafted
// token's row carries the draft's own g as its hidden state.
//
// A round drafts d_1 .. d_k, verifies [y, d_1 .. d_k] in one trunk pass,
// accepts the longest agreeing prefix (greedy) or by speculative rejection
// sampling, takes one more token from the trunk at the first disagreement,
// and rolls the trunk back (attention by position, a recurrence by
// SpecRollback). Greedy decoding through a Speculator is greedy decoding:
// every emitted token is the trunk's argmax over exactly the tokens plain
// decode would have fed.
//
// The graph, the round and the row pairing, and why:
// .notes/engineering-history/model-correctness.md, "engine/spec.go".

// SpecRollback is how a rejected verification takes a hybrid's recurrent state
// back. Attention needs no choice: its rows are forgotten by position.
type SpecRollback int

const (
	// SpecRollbackAuto keeps a copy per verified row where every device
	// running a linear block keeps them (nn.RecRowKeeper), a card preparing
	// the instances of the keep forms its placement formed, and the slots,
	// when the speculation starts, and replays where one does not, a card
	// holds no keep form or has no room for the slots. On a card the
	// rows rollback measured faster: a replay's rows run again in the next
	// verification.
	SpecRollbackAuto SpecRollback = iota
	// SpecRollbackRows copies every linear block's state after each verified
	// row and restores the last accepted row's: k copies a round, no extra
	// rows. A device that prepares to keep them does when the speculation
	// starts. A round whose verification does not run as one rows step (the
	// last block or the head off the cards) replays, a card keeping rows only
	// in a rows step.
	SpecRollbackRows
	// SpecRollbackReplay keeps the state from before the verification and,
	// after a rejection, returns to it and runs the accepted rows again as the
	// head of the next round's verification: one copy a round, and a few more
	// rows in the next pass instead of a pass of their own.
	SpecRollbackReplay
)

// String is the rollback's name: "auto", "rows" or "replay".
func (r SpecRollback) String() string {
	switch r {
	case SpecRollbackRows:
		return "rows"
	case SpecRollbackReplay:
		return "replay"
	}
	return "auto"
}

type specOpts struct {
	draft    int
	minP     float64
	rollback SpecRollback
	// sched, when a gate sets it, is the draft count of round i at
	// sched[i%len(sched)], in place of choose's: rounds of no draft (and
	// their deferred catch-up) beside rounds that draft, whatever this host's
	// timings would choose.
	sched []int
	// drafter is who proposes (SpecDrafter); ngMin and ngMax the n-gram
	// lengths prompt lookup matches (WithSpecNGram).
	drafter      SpecDrafter
	ngMin, ngMax int
	// stop is WithSpecStop's set.
	stop func(int32) bool
	// logits is WithSpecLogits.
	logits bool
	// con is WithSpecConstraint's.
	con SpecConstraint
	// untuned is WithSpecTuned(false).
	untuned bool
}

// SpecConstraint holds a speculation to what a constraint allows -- a
// grammar, a forced call, a logit bias. A round pushes the tokens it drafts;
// Mask is the logits the constraint allows after the round's first depth
// pushes (a copy of its own, -inf where it allows nothing); Push advances
// past tok, false and unchanged where tok is not allowed; Commit keeps the
// round's first n pushes and drops the rest, starting the next round.
type SpecConstraint interface {
	Mask(depth int, logits []float32) ([]float32, error)
	Push(tok int32) bool
	Commit(n int)
}

// WithSpecConstraint holds every token the Speculator draws, drafts and
// accepts to c (SpecConstraint).
func WithSpecConstraint(c SpecConstraint) SpecOption { return func(o *specOpts) { o.con = c } }

// masked is lg as the constraint allows it after the round's first depth
// pushes, lg itself with none.
func (sp *Speculator) masked(depth int, lg []float32) ([]float32, error) {
	if sp.opt.con == nil {
		return lg, nil
	}
	return sp.opt.con.Mask(depth, lg)
}

// commit keeps the round's first a pushes and then y, the round's last
// token.
func (sp *Speculator) commit(a int, y int32) {
	if c := sp.opt.con; c != nil {
		c.Commit(a)
		c.Push(y)
		c.Commit(1)
	}
}

// SpecOption configures a Speculator.
type SpecOption func(*specOpts)

// WithSpecLogits keeps, for every token a call decides, the logits it was
// drawn from (Speculator.Logits): a verification then reads its rows' logits
// back where a greedy one would take the card's argmax alone.
func WithSpecLogits() SpecOption { return func(o *specOpts) { o.logits = true } }

// WithSpecDraft fixes how many tokens a round drafts. Zero, the default,
// chooses per round from what this session has measured: the acceptance at
// each draft position and the time a draft step and a verification take,
// maximising tokens per second (Speculator.choose).
func WithSpecDraft(k int) SpecOption { return func(o *specOpts) { o.draft = max(k, 0) } }

// WithSpecMinP stops a round's drafting at the first draft the prediction
// block gives less than p of its probability: a draft it is unsure of is
// likely rejected, and the rows it would add to the verification cost more
// than they return. Zero, the default, drafts every round to the chosen count.
func WithSpecMinP(p float64) SpecOption { return func(o *specOpts) { o.minP = p } }

// WithSpecRollback chooses how a hybrid's recurrent state is taken back; see
// SpecRollback.
func WithSpecRollback(r SpecRollback) SpecOption { return func(o *specOpts) { o.rollback = r } }

// SpecDrafter is who proposes a round's drafts.
type SpecDrafter int

const (
	// SpecDraftAuto drafts with the model's prediction block where it carries
	// one and by prompt lookup where it does not.
	SpecDraftAuto SpecDrafter = iota
	// SpecDraftMTP drafts with the prediction block (jlm.Config.PredictionBlocks); a
	// model without one is refused.
	SpecDraftMTP
	// SpecDraftLookup drafts by prompt lookup: the tokens that followed the
	// latest earlier occurrence of the sequence's last n-gram (speclookup.go).
	// No model runs to draft, so it speculates on every architecture.
	SpecDraftLookup
)

// String is the drafter's name: "auto", "mtp" or "lookup".
func (d SpecDrafter) String() string {
	switch d {
	case SpecDraftMTP:
		return "mtp"
	case SpecDraftLookup:
		return "lookup"
	}
	return "auto"
}

// WithSpecDrafter chooses who drafts; see SpecDrafter.
func WithSpecDrafter(d SpecDrafter) SpecOption { return func(o *specOpts) { o.drafter = d } }

// WithSpecNGram sets the n-gram lengths prompt lookup matches the sequence's
// tail at, longest first; the defaults are specNGramMin and specNGramMax.
func WithSpecNGram(lo, hi int) SpecOption {
	return func(o *specOpts) { o.ngMin, o.ngMax = max(lo, 1), max(hi, lo, 1) }
}

// WithSpecStop names the tokens that end a generation (an end-of-generation
// id): a draft in the set is never accepted, so a round that reaches one
// returns it last, from the trunk's own logits, and the trunk has not run it
// -- where plain decode would stand after sampling it.
func WithSpecStop(stop func(int32) bool) SpecOption { return func(o *specOpts) { o.stop = stop } }

// SpecStats is what a Speculator has done.
type SpecStats struct {
	// Rounds is the verification passes; Drafted and Accepted the tokens the
	// prediction block proposed and the trunk confirmed; Emitted every token
	// generated after the prompt's first (Accepted plus one a round).
	Rounds, Drafted, Accepted, Emitted int64
	// DeviceHeads is the verifications whose head ran on the device;
	// DraftDeviceHeads the draft's projections a device served, and
	// DraftOwnHeads those of them through its prediction block's own head.
	DeviceHeads, DraftDeviceHeads, DraftOwnHeads int
	// Replayed is the rows run a second time to rebuild a recurrent state
	// (SpecRollbackReplay); Restored the rejections a per-row copy undid;
	// Commits the replays that ran as a pass of their own because the pass
	// carrying them rejected too.
	Replayed, Restored, Commits int64
	// The wall time in each phase.
	Draft, Verify, CatchUp time.Duration
	// Retired is a session the adaptive draft count stopped speculating in:
	// no count could beat decode with every draft accepted (choose), or
	// that started so from the tune store's answer (Resumed); or, Stopped,
	// no count beat plain decode while keeping the prediction block in step
	// cost decode more than specAliveCost of its price.
	Retired, Stopped bool
	// Resumed is a session that started from the tune store's answer for
	// its placement (WithSpecTuned).
	Resumed bool
	// Rollback is the mode the session runs, Auto resolved.
	Rollback SpecRollback
	// Drafter is who drafts, Auto resolved.
	Drafter SpecDrafter
}

// TokensPerRound is how many tokens a verification pass yields.
func (s SpecStats) TokensPerRound() float64 {
	if s.Rounds == 0 {
		return 0
	}
	return float64(s.Emitted) / float64(s.Rounds)
}

// Speculator drafts with a model's prediction block and verifies with the
// trunk. It drives a single-sequence instance it does not own, and a draft instance
// over the prediction block that it does.
type Speculator struct {
	t, d *Instance
	opt  specOpts
	// lgs is the last call's tokens' logits, one row a token, where
	// WithSpecLogits keeps them.
	lgs  [][]float32
	mode SpecRollback
	// mli is the prediction block's index: unset, and d nil, where prompt
	// lookup drafts.
	mli int
	// hist is every decided token, the prompt's first, where prompt lookup
	// drafts: what its n-grams are matched against (speclookup.go).
	hist []int32

	// The round's starting point: replay is the decided tokens whose trunk
	// rows a replay rollback still owes (at positions bpos[0]..), next the
	// decided token after them, not yet fed, and h the trunk's hidden state at
	// the position before next.
	replay []int32
	next   int32
	h      []float32
	// dlog and dhid are the draft's logits and hidden state at next's row:
	// the proposal for the round's first draft.
	dlog, dhid []float32
	started    bool

	// Scratch, grown to the widest round: cout a replay's commit, vrows a
	// verification's rows, out the tokens a round returns, given a draft
	// step's given rows, vsort choose's sorted times.
	tout, dout, cout rowsOut
	ze               []float32
	vrows, out       []int32
	given            [1]givenRun
	vsort            []time.Duration
	// noTok is a draft step's rows' tokens: none, its rows given (draftRows).
	noTok  []int32
	rowTok []int32
	dist   specDist
	qdists []specDist
	smark  samplerMark

	// What choose reads: per draft position, the drafts offered and accepted
	// there, and the times a draft step and a verification took.
	offered, accepted []int64
	tDraft, tCatch    time.Duration
	nDraft, nCatch    int64
	// achieved is each count's latest whole rounds -- from the end of a
	// debt's catch-up to the round's tokens, rollback and replays included
	// -- 0 decode's: what each count achieved, where choose's prices are
	// what it should. A decode round carrying a rejection's replayed rows is
	// counted as the count that drafted them (lastDraft). As a price, a
	// round is counted only after specSettle in a row of its count (roundK,
	// kRun), since a switch costs the rounds after it: counted, that cost
	// would hold whichever count runs least, a re-test's or a check's,
	// below what it achieves once it runs.
	achieved                [specMaxDraft + 1]roundRates
	roundK, kRun, lastDraft int
	// vRecent and vN are the latest verification times (up to specWindow)
	// and the count of them, by rows verified (choose). A round is counted
	// only after specSettle rounds in a row verified as many rows (lastRows,
	// streak): the first round of a count compiles its kernels and records
	// its graph, and the rounds after a different count pay the switch -- on
	// a device the two decode rounds after a drafting round can cost several
	// times the third, decode's own, and counting the second would price
	// decode too high.
	// That is a cost of alternating, not of the count, and a session that
	// settles on a count does not pay it; so a re-check or a re-test runs
	// specSettle+1 rounds of its count (again). A count is priced at the
	// median of its latest rounds: not the mean, which one slow round holds
	// up, and not the fastest, which falls with the number of rounds and so
	// favours whichever count is chosen most.
	vRecent          [][]time.Duration
	vN               []int64
	lastRows, streak int
	// again is the count the next againLeft rounds draft: the rest of a
	// re-check or re-test, the last of them counted.
	again, againLeft int
	// spun is how many rounds in a row choose has chosen drafts, and checkAt
	// how many it waits before a round of none: decode's price is otherwise
	// measured only while it is chosen, and a session that drafts from its
	// first rounds would compare against the decode of its first rounds.
	spun, checkAt int

	// owedTok and owedHid are the catch-up rows rounds of no draft left the
	// prediction block (their tokens and the trunk's hidden states): a round
	// that drafts nothing needs no proposal, so its catch-up waits for the
	// next round that drafts, or for a chunk's worth of rows.
	owedTok []int32
	owedHid []float32
	// promptTok and promptHid are the prediction block's prompt rows Start
	// leaves to the first Next, so the first token is not held behind them.
	promptTok []int32
	promptHid []float32
	// idle is how many rounds in a row choose has chosen no draft, and
	// probeAt how many it waits before drafting one anyway: a choice of
	// none stops the measurements that could overturn it, so it is tested
	// again after 1, 3, 7, 15 ... rounds -- doubling, a logarithmic cost
	// where speculation does not pay, and a session that one unlucky early
	// rejection talked out of it finds its way back.
	idle, probeAt, retests int
	// retired is a session where no draft count can beat decode even with
	// every draft accepted, on the costs measured (choose): the prediction
	// block stops running, its catch-up with it, and rounds are decode.
	retired bool
	// store and key are where the answer for this placement is kept
	// (spectune.go), store nil where it is not; prior the count the store
	// held, which the first rounds draft; chosen how many rounds choose gave
	// each count; kept that Close saved the answer.
	store  tune.Entries
	key    tune.Key
	prior  int
	chosen [specMaxDraft + 1]int64
	kept   bool

	// limit caps the tokens a round returns (Limit); zero is no cap.
	limit int

	stats SpecStats
	// fault is a gate's deliberate break of the contract (specFault); zero in
	// every session a caller makes.
	fault specFault
	// oracle, when a gate sets it, replaces the block's greedy proposals with
	// the token plain decode emits at that position (oracle[i] is the i-th
	// generated token), every corrupt-th one swapped for another: the
	// prediction block still runs every row, and the gate exercises
	// acceptance, partial acceptance and rejection at rates it chooses -- the
	// only way a fixture with random weights, whose block never agrees with
	// its trunk, reaches the accepting paths.
	oracle  []int32
	corrupt int
	drafted int64 // proposals made, which corrupt counts
	// qOracle is the sampled twin of oracle: the logits to draft from, given
	// the round's drafts so far -- a gate passes the trunk's own, so a draft
	// is accepted with probability one and the accepting path runs (every
	// corrupt-th draft keeps the block's logits). nil in every caller's
	// session.
	qOracle func(drafts []int32) []float32
}

// specFault names the three breaks the speculation gates must catch: each
// leaves the output fluent, and only a comparison against plain decode sees
// it (TestSpecGateDiscriminates).
type specFault int

const (
	specFaultNone specFault = iota
	// faultAcceptUnchecked takes one draft past the first rejection.
	faultAcceptUnchecked
	// faultKeepRejectedKV leaves the rejected rows in the trunk's history.
	faultKeepRejectedKV
	// faultKeepRejectedRec leaves the recurrent state stepped over them.
	faultKeepRejectedRec
	// faultAllocRound hands back a round's tokens in a slice of their own,
	// as every round once did (TestDecodeDoesNotAllocate's spec/ arms).
	faultAllocRound
	// faultBlindCount drafts the deepest count whatever the costs and the
	// acceptance (TestSpecCountFollowsCostsAndAcceptance).
	faultBlindCount
	// faultBlindRounds drafts on the prices alone, what the rounds achieved
	// unread.
	faultBlindRounds
)

// Speculate makes a Speculator over this session. The session must be a
// single sequence with no history yet, and the model must carry a prediction
// block. A device the session is on is attached to the draft as well, so the
// prediction block runs where the trunk does when it fits.
func (s *Instance) Speculate(opts ...SpecOption) (*Speculator, error) {
	c := s.c
	var o specOpts
	for _, f := range opts {
		f(&o)
	}
	if o.drafter == SpecDraftAuto {
		o.drafter = SpecDraftMTP
		if c.NPredict == 0 {
			o.drafter = SpecDraftLookup
		}
	}
	mtp := o.drafter == SpecDraftMTP
	switch {
	case mtp && c.NPredict == 0:
		return nil, fmt.Errorf("model: the container carries no multi-token-prediction block to draft with")
	case s.pos != 0:
		return nil, fmt.Errorf("model: speculation starts on an empty session")
	case s.lo != 0:
		return nil, fmt.Errorf("model: speculation drives a trunk session")
	}
	sp := &Speculator{t: s, opt: o}
	sp.stats.Drafter = o.drafter
	if mtp {
		sp.mli = c.NLayer
		// The draft's positions run one past the trunk's: a round drafts only
		// where the trunk can verify, and the round's last token -- decided,
		// not yet fed -- has its draft row at the position the trunk will feed
		// it at, which on a full context is one past the trunk's last.
		d, err := s.specDraft()
		if err != nil {
			return nil, err
		}
		sp.d = d
	}
	sp.mode = sp.opt.rollback
	if sp.mode == SpecRollbackAuto {
		sp.mode = SpecRollbackReplay
		if s.recRowsKept() {
			sp.mode = SpecRollbackRows
		}
	}
	if sp.mode == SpecRollbackRows && s.recurrent() {
		if err := s.recKeepPrep(specKeptRows(o)); err != nil {
			if sp.opt.rollback != SpecRollbackAuto {
				sp.Close()
				return nil, err
			}
			// A card with no keep form or no room for the slots rewinds by replay.
			sp.mode = SpecRollbackReplay
		}
	}
	sp.stats.Rollback = sp.mode
	sp.h = make([]float32, c.SpecHidW())
	sp.dlog = make([]float32, c.NVocab)
	sp.dhid = make([]float32, c.SpecHidW())
	if !mtp {
		sp.lookupInit()
	}
	sp.resume()
	return sp, nil
}

// Limit caps how many tokens each later round returns, at least one: a
// caller that wants n more tokens says so, and the trunk runs no row past
// them. Zero lifts the cap.
func (sp *Speculator) Limit(n int) { sp.limit = max(n, 0) }

// Draft is the draft session, for its placement and counters.
// It is nil where prompt lookup drafts.
func (sp *Speculator) Draft() *Instance { return sp.d }

// Stats is what this Speculator has done so far.
func (sp *Speculator) Stats() SpecStats {
	st := sp.stats
	st.DeviceHeads = sp.t.rowsHeads
	if sp.d != nil {
		st.DraftDeviceHeads, st.DraftOwnHeads = sp.d.devHeads, sp.d.ownHeads
	}
	return st
}

// Close ends the Speculator and keeps its adaptive draft count's answer in
// the tune store (WithSpecTuned). Its draft session is the trunk's, kept for
// the trunk's next speculation (Instance.specDraft), and the trunk is the
// caller's.
func (sp *Speculator) Close() error { return sp.keep() }

// specDraft is the instance's draft session over its prediction block, made
// at its first speculation -- or at the trunk's placement (placeDraft) -- and
// reset for each after, so a speculation composes nothing once the instance
// has drafted. It runs where the trunk's last block does: one made for
// another device is made again, and one the trunk's last block has since
// left follows it.
func (s *Instance) specDraft() (*Instance, error) {
	if s.draft != nil && s.draftOn == s.device {
		s.draft.Reset()
		if err := s.followTrunk(s.draft); err != nil {
			return nil, err
		}
		return s.draft, nil
	}
	if s.draft != nil {
		s.draft.Close()
		s.draft = nil
	}
	d, err := s.newDraft(false)
	if err != nil {
		return nil, err
	}
	s.draft, s.draftOn = d, s.device
	return d, nil
}

// newDraft makes a draft session over the prediction block, attached to the
// trunk's device where it has one (attachDraft); beside says the trunk is
// placing it inside its own placement.
func (s *Instance) newDraft(beside bool) (*Instance, error) {
	m, c := s.m, s.c
	d, err := newInstanceOver(m, s.eng, s.fr, s.opt, m.Cfg, s.maxSeq+1, c.NLayer, c.NLayer+1, nil, nil)
	if err != nil {
		return nil, err
	}
	d.relocate, d.beside = false, beside
	defer func() { d.beside = false }()
	if s.device != nil {
		if err := s.attachDraft(d); err != nil {
			d.Close()
			return nil, err
		}
	}
	return d, nil
}

// attachDraft attaches the trunk's device to draft d and offers it the
// prediction block where the trunk's last block runs: on the CPU device,
// the block stays there and the device serves its single matvecs; on a
// card the device names, that card is offered it (prepOffered), as a move
// names one.
func (s *Instance) attachDraft(d *Instance) error {
	if pl, named := d.placeOf(d.lo); named && pl.On != "" {
		// The caller's placement names it: that wins (WithPlacement).
		return d.SetDevice(s.device)
	}
	at := s.WhereIs(s.hi - 1)
	if onCPU(at) {
		return d.SetDeviceLayers(s.device, 0)
	}
	d.offerOn = at
	defer func() { d.offerOn = "" }()
	return d.SetDeviceLayers(s.device, -1)
}

// followTrunk moves draft d's prediction block to where the trunk's last
// block runs, where a relocation of the trunk left it elsewhere.
func (s *Instance) followTrunk(d *Instance) error {
	if pl, named := d.placeOf(d.lo); named && pl.On != "" {
		return nil
	}
	at := s.WhereIs(s.hi - 1)
	if at == "" || d.WhereIs(d.lo) == at {
		return nil
	}
	_, err := d.MoveBlocks(d.lo, d.hi, at)
	if err != nil && !onCPU(at) {
		// A card without room for it leaves it where it runs.
		d.noteDecline(fmt.Sprintf("prediction block %d stays where it runs: %v", d.lo, err))
		return nil
	}
	return err
}

// placeDraft places the trunk's prediction block in the trunk's own
// placement, after its blocks and head: offered later, at a first
// speculation, it found the card's room spent on the expert pages, the
// history's pool and the code of the blocks the card does not hold, and ran
// on the CPU device. A draft that cannot be made now is left to the first
// speculation, which says why.
func (s *Instance) placeDraft() {
	c := s.c
	if c.NPredict == 0 || s.opt.noDraftPlace || s.lo != 0 || s.hi != c.NLayer || c != s.m.Cfg || s.ld == nil {
		return
	}
	if s.draft != nil {
		s.draft.Close()
		s.draft = nil
	}
	d, err := s.newDraft(true)
	if err != nil {
		s.noteDecline(fmt.Sprintf("prediction block %d is placed at the first speculation: %v", c.NLayer, err))
		return
	}
	s.draft, s.draftOn = d, s.device
}

// Logits is the row the i-th token of the last Start or Next was drawn from,
// valid until the next call; nil where the Speculator was not made
// WithSpecLogits.
func (sp *Speculator) Logits(i int) []float32 {
	if i < 0 || i >= len(sp.lgs) {
		return nil
	}
	return sp.lgs[i]
}

// Start runs the prompt through the trunk and returns the first generated
// token, chosen by sm (nil is greedy); the prediction block reads the prompt
// at the first Next, so the token is not held behind it. It observes the
// token into sm, as Next does every token it returns.
func (sp *Speculator) Start(prompt []int32, sm *Sampler) (int32, error) {
	t, c := sp.t, sp.t.m.Cfg
	if sp.started {
		return 0, fmt.Errorf("model: a Speculator starts once")
	}
	if len(prompt) == 0 {
		return 0, errEmptyPrompt{}
	}
	defer t.fr.Enter()()
	n := len(prompt)
	logits, hid, err := sp.trunkPrompt(prompt)
	if err != nil {
		return 0, err
	}
	lgm, err := sp.masked(0, logits)
	if err != nil {
		return 0, err
	}
	y, err := sp.t.Sample(sm, lgm)
	if err != nil {
		return 0, err
	}
	sp.commit(0, y)
	if sp.opt.logits {
		sp.lgs = append(sp.lgs[:0], logits)
	}
	sm.Observe(y)
	sp.stats.Emitted++
	hw := c.SpecHidW()
	if sp.d == nil || sp.retired {
		if sp.d == nil {
			sp.hist = append(append(sp.hist[:0], prompt...), y)
		}
		sp.next = y
		copy(sp.h, hid[(n-1)*hw:])
		sp.started = true
		return y, nil
	}
	// The draft over the prompt and the first token: row q is (x_q, h_{q-1}),
	// and the last row, (y, h_{n-1}), proposes the first draft.
	sp.promptTok = append(append(sp.promptTok[:0], prompt...), y)
	sp.promptHid = grow32(sp.promptHid, (n+1)*hw)
	clear(sp.promptHid[:hw])
	copy(sp.promptHid[hw:], hid)
	sp.next = y
	copy(sp.h, hid[(n-1)*hw:])
	sp.started = true
	return y, nil
}

// draftPrompt runs the prediction block over the prompt rows Start left it.
// The prompt's rows write the draft's history alone, a prompt chunk with no
// head, and the last row proposes as every draft step does, one row through
// the head where the block runs: a chunk wanting its last row's hidden state
// as the residual (wantsResidual) folds no head, and the CPU device's would
// project it.
func (sp *Speculator) draftPrompt() error {
	n := len(sp.promptTok) - 1
	hw := len(sp.promptHid) / len(sp.promptTok)
	if n >= 2 {
		sp.dout = rowsOut{noHead: true, prompt: true}
	} else {
		sp.dout = rowsOut{logits: sp.dlog, hidden: sp.dhid}
	}
	if err := sp.draftRows(sp.promptTok[:n], sp.promptHid[:n*hw], &sp.dout); err != nil {
		return err
	}
	sp.dout = rowsOut{logits: sp.dlog, hidden: sp.dhid}
	return sp.draftRows(sp.promptTok[n:], sp.promptHid[n*hw:], &sp.dout)
}

// trunkPrompt runs the prompt through the trunk and returns the last
// position's logits and the trunk's hidden state -- the output norm's result --
// at every position: the prompt is the draft's history too, and each of its
// rows reads the trunk's state at the row before.
func (sp *Speculator) trunkPrompt(prompt []int32) ([]float32, []float32, error) {
	t, c := sp.t, sp.t.m.Cfg
	n := len(prompt)
	t.kv.note(t.seqPos(0), prompt...)
	hid := make([]float32, n*c.SpecHidW())
	logits := make([]float32, c.NVocab)
	if n == 1 {
		if err := t.stepRows(tokenRows(prompt), &rowsOut{logits: logits, hidden: hid}); err != nil {
			return nil, nil, err
		}
		return logits, hid, nil
	}
	// The residual rows of every chunk, normed here: the folded head would
	// keep the last chunk's on the device, so the tail projects instead.
	resid := make([]float32, 0, n*c.ResidW())
	t.rowTap = func(_ int, rows []float32) { resid = append(resid, rows...) }
	if c.ResidStreams() {
		// A chunk's rows stream-major; the hidden state is each row's every
		// stream together, unnormed (tapStreams).
		t.rowTap = func(_ int, rows []float32) {
			nc := len(rows) / c.ResidW()
			for i := 0; i < nc; i++ {
				for k := range c.Streams() {
					resid = append(resid, c.Stream(rows, k, nc, i)...)
				}
			}
		}
	}
	t.noHeadFold = true
	lg, err := t.prefillSrc(0, tokenRows(prompt))
	t.rowTap, t.noHeadFold = nil, false
	if err != nil {
		return nil, nil, err
	}
	copy(logits, lg)
	if len(resid) != len(hid) {
		return nil, nil, fmt.Errorf("model: the prompt's %d rows gave %d hidden values", n, len(resid))
	}
	if c.ResidStreams() {
		copy(hid, resid)
		return logits, hid, nil
	}
	if why := t.outNormRows(hid, resid, n); why != nn.DeclineServes {
		return nil, nil, t.headDeclined(why)
	}
	return logits, hid, nil
}

// draftRows runs rows of the draft at its next positions -- toks[i] with the
// hidden state hs[i], row-major -- into out: the rows from out.from on, which
// is the last alone for every step but a gate's.
func (sp *Speculator) draftRows(toks []int32, hs []float32, out *rowsOut) error {
	d, c := sp.d, sp.d.m.Cfg
	n := len(toks)
	// [tnorm(embed(x)) ; hnorm(h)] per row through the projection, the composed
	// entry (mtpEntryGraph). Over a residual of every stream the block takes
	// the trunk's, every stream: the projection runs once per (row, stream), and its
	// rows are the draft's residual streams. It runs where the block does
	// (entrycard.go); on the CPU device it reads the block's page, kept
	// while the block runs on a device that does not run the entry.
	st := c.Streams()
	d0 := c.NEmbd
	sp.ze = grow32(sp.ze, n*st*d0)
	onDev := d.deviceEntry(sp.ze[:n*st*d0], hs[:n*st*d0], toks, n)
	// A head on the CPU device reads the block's tensors too.
	if !onDev || d.head == nil {
		if _, err := d.pageIn(sp.mli); err != nil {
			return err
		}
	}
	if !onDev {
		if err := sp.cpuEntry(toks, hs, n); err != nil {
			return err
		}
	}
	if st > 1 {
		d.draftIn = sp.ze[:n*st*d0]
		defer func() { d.draftIn = nil }()
	}
	for len(sp.noTok) < n {
		sp.noTok = append(sp.noTok, -1)
	}
	sp.given[0] = givenRun{rows: sp.ze[:n*c.NEmbd]}
	return d.stepRows(rowSrc{tok: sp.noTok[:n], given: sp.given[:]}, out)
}

// cpuEntry is draftRows' entry on the CPU device's part.
func (sp *Speculator) cpuEntry(toks []int32, hs []float32, n int) error {
	d, c := sp.d, sp.d.m.Cfg
	w := c.Streams() * c.NEmbd
	if why := d.mtpEntry(sp.ze[:n*w], hs[:n*w], toks, n); why != nn.DeclineServes {
		if why == nn.DeclineNotFormed && d.prepErr() != nil {
			return fmt.Errorf("model: the composer does not serve prediction block %d's entry on the CPU: %s (the first: %w)", sp.mli, nn.DeclineName(int(why)), d.prepErr())
		}
		return fmt.Errorf("model: the composer does not serve prediction block %d's entry on the CPU: %s", sp.mli, nn.DeclineName(int(why)))
	}
	return nil
}

// Next runs one round and returns the tokens it decided, in order: the
// drafts the trunk accepted and one token from the trunk's own logits. sm
// chooses as Sample would (nil is greedy) and observes every returned token.
// The slice is the Speculator's, valid until the next call.
func (sp *Speculator) Next(sm *Sampler) ([]int32, error) {
	if !sp.started {
		return nil, fmt.Errorf("model: Next before Start")
	}
	t, d, c := sp.t, sp.d, sp.t.m.Cfg
	// A greedy draw the penalties or DRY move is Sample's: it drafts nothing,
	// as a Mirostat draw does, and the round's one token is Sample's.
	greedy := sm == nil || sm.Temp <= 0 && !sm.greedyMoved()
	if sp.retired && len(sp.replay) == 0 {
		return sp.decode(sm, greedy)
	}
	defer t.fr.Enter()()
	if len(sp.promptTok) > 0 {
		err := sp.draftPrompt()
		sp.promptTok = sp.promptTok[:0]
		if err != nil {
			return nil, err
		}
	}
	P := t.bpos[0]
	r := len(sp.replay)
	// The verification writes P..P+r+k: it must fit the trunk's context, and
	// the draft writes up to P+r+k-1.
	k := 0
	switch {
	case sp.d == nil:
		k = min(sp.lookupCount(greedy), t.maxSeq-1-(P+r))
	case !sp.retired:
		k = min(sp.choose(), t.maxSeq-1-(P+r))
		sp.chosen[min(max(k, 0), specMaxDraft)]++
	}
	if sp.limit > 0 {
		k = min(k, sp.limit-1)
	}
	// A Mirostat draw's mu moves with every token it draws: a round drafts
	// nothing and draws its one token, plain decode.
	if !greedy && (sm.Mirostat != 0 || sm.adaptive() || sm.staged() || sm.Temp <= 0) {
		k = 0
	}
	if k < 0 {
		return nil, errFull{t.maxSeq, t.reqSeq}
	}
	if k > 0 && len(sp.owedTok) > 0 {
		if err := sp.catchUp(true); err != nil {
			return nil, err
		}
	}
	tr0 := time.Now()

	// Draft. The first proposal is the catch-up's last row; each later one
	// runs the block on the previous draft and the block's own hidden state.
	t0 := time.Now()
	drafts := sp.rowTok[:0]
	// The sampler's history already holds next (every returned token is
	// observed); the drafts are observed past it for the round and taken back.
	if !greedy {
		sm.mark(&sp.smark)
		if len(sp.qdists) < k {
			sp.qdists = append(sp.qdists, make([]specDist, k-len(sp.qdists))...)
		}
	}
	if sp.d == nil {
		drafts = sp.propose(drafts, max(k, 0))
		if c := sp.opt.con; c != nil {
			for i, x := range drafts {
				if !c.Push(x) {
					drafts = drafts[:i]
					break
				}
			}
		}
		k = 0 // the loop below is the prediction block's
	}
	// A greedy draft step with no cut and no grammar reads back its token
	// alone, the device's argmax, not the vocabulary's logits.
	tokOnly := greedy && sp.opt.minP == 0 && sp.opt.con == nil
	for i := 0; i < k; i++ {
		taken := false
		if i > 0 {
			sp.dout = rowsOut{from: 0, logits: sp.dlog, hidden: sp.dhid, argmax: tokOnly}
			if err := sp.draftRows(drafts[i-1:i], sp.dhid, &sp.dout); err != nil {
				return nil, err
			}
			taken = tokOnly && sp.dout.token >= 0
		}
		var x int32
		var px float64
		if greedy && taken {
			x = sp.oracleAt(int(sp.stats.Emitted)+i, sp.dout.token)
		} else if greedy {
			dm, err := sp.masked(len(drafts), sp.dlog)
			if err != nil {
				return nil, err
			}
			if x, err = sp.t.Sample(nil, dm); err != nil {
				return nil, err
			}
			if sp.opt.minP > 0 {
				top, err := sp.t.topProb(dm, &sp.dist)
				if err != nil {
					return nil, err
				}
				px = float64(top)
			}
			x = sp.oracleAt(int(sp.stats.Emitted)+i, x)
		} else {
			dl := sp.dlog
			if sp.qOracle != nil {
				if sp.drafted++; sp.corrupt == 0 || sp.drafted%int64(sp.corrupt) != 0 {
					dl = sp.qOracle(drafts)
				}
			}
			q := &sp.qdists[i]
			dl, err := sp.masked(len(drafts), dl)
			if err != nil {
				return nil, err
			}
			if err := sp.t.dist(sm, dl, q); err != nil {
				return nil, err
			}
			if x, err = sp.t.Sample(sm, dl); err != nil {
				return nil, err
			}
			px = float64(q.prob(x))
		}
		if sp.opt.minP > 0 && px < sp.opt.minP {
			break
		}
		if c := sp.opt.con; c != nil && !c.Push(x) {
			break
		}
		drafts = append(drafts, x)
		if !greedy {
			sm.Observe(x)
		}
	}
	sp.rowTok = drafts
	kd := len(drafts)
	sp.stats.Drafted += int64(kd)
	if !greedy {
		sm.restore(&sp.smark)
	}
	if k > 1 {
		sp.tDraft += time.Since(t0)
		sp.nDraft += int64(k - 1)
	}
	sp.stats.Draft += time.Since(t0)

	// Verify: the owed replay rows, next, and the drafts, in one pass. A
	// rollback needs the state from before it (replay) or after each row
	// (rows).
	t1 := time.Now()
	sp.vrows = append(append(append(sp.vrows[:0], sp.replay...), sp.next), drafts...)
	rows := sp.vrows
	nr := len(rows)
	// The rows wanted are next's and the drafts', behind the replayed ones.
	from := r
	sp.tout.from = from
	sp.tout.logits = grow32(sp.tout.logits, (nr-from)*c.NVocab)
	sp.tout.hidden = grow32(sp.tout.hidden, (nr-from)*c.SpecHidW())
	sp.tout.argmax = greedy && !sp.opt.logits && sp.opt.con == nil
	// A round whose verification does not run as rows keeps none on a card,
	// whose keep forms are a rows step's: it replays (recRowsKeptBy).
	keepRows := sp.mode == SpecRollbackRows && t.recRowsKeptBy(t.rowsVerifiable())
	if t.recurrent() && kd > 0 {
		switch {
		case keepRows:
			t.recKeepRows(nr - 1)
		case sp.mode == SpecRollbackRows:
			t.recKeepRows(0)
			t.recMarkAll()
		case sp.mode == SpecRollbackReplay:
			t.recMarkAll()
		}
	}
	t.kv.note(P, rows...)
	if err := t.stepRows(tokenRows(rows), &sp.tout); err != nil {
		return nil, err
	}
	sp.stats.Verify += time.Since(t1)
	sp.stats.Rounds++

	// Accept. Row j of the outputs is the trunk at next's position + j: its
	// logits judge draft j+1.
	lg := func(j int) []float32 { return sp.tout.logits[j*c.NVocab : (j+1)*c.NVocab] }
	a := 0
	var y int32
	if greedy {
		// The device's per-row argmax where the step read back no logits.
		tok := func(j int) (int32, error) {
			if sp.tout.tokens != nil {
				return sp.tout.tokens[j], nil
			}
			m, err := sp.masked(j, lg(j))
			if err != nil {
				return 0, err
			}
			return sp.t.Sample(nil, m)
		}
		for a < kd {
			t, err := tok(a)
			if err != nil {
				return nil, err
			}
			if t != drafts[a] || sp.opt.stop != nil && sp.opt.stop(drafts[a]) {
				break
			}
			a++
		}
		if sp.fault == faultAcceptUnchecked && a < kd {
			a++
		}
		if y = sp.tout.token; y < 0 || sp.opt.con != nil {
			var err error
			if y, err = tok(a); err != nil {
				return nil, err
			}
		}
	} else {
		sm.mark(&sp.smark)
		for a < kd {
			m, err := sp.masked(a, lg(a))
			if err != nil {
				return nil, err
			}
			if err := sp.t.dist(sm, m, &sp.dist); err != nil {
				return nil, err
			}
			px, qx := sp.dist.prob(drafts[a]), sp.qdists[a].prob(drafts[a])
			if sp.fault == faultAcceptUnchecked || qx > 0 && sm.uniform() < float64(px)/float64(qx) {
				sm.Observe(drafts[a])
				a++
				continue
			}
			break
		}
		m, err := sp.masked(a, lg(a))
		if err != nil {
			return nil, err
		}
		if a < kd {
			y, err = sp.residual(sm, m, a, drafts[a])
		} else {
			y, err = sp.t.Sample(sm, m)
		}
		if err != nil {
			return nil, err
		}
		sm.restore(&sp.smark)
	}
	sp.commit(a, y)
	sp.offer(kd, a)
	sp.stats.Accepted += int64(a)
	if sp.opt.logits {
		sp.lgs = sp.lgs[:0]
		for j := range a + 1 {
			sp.lgs = append(sp.lgs, lg(j))
		}
	}

	// Rollback: the trunk keeps the rows through the last accepted draft.
	keep := P + r + 1 + a
	nextReplay := sp.replay[:0]
	if a < kd && sp.fault == faultKeepRejectedKV {
		// The rejected rows stay in the history: positions move on as if
		// every row were kept, and the next round attends over them.
	} else if a < kd {
		switch {
		case !t.recurrent():
			if err := t.rewind(keep); err != nil {
				return nil, err
			}
		case sp.fault == faultKeepRejectedRec:
			if err := t.rewind(keep); err != nil {
				return nil, err
			}
		case keepRows:
			if !t.recRestoreRow(r + a) {
				return nil, fmt.Errorf("model: a device kept no recurrent state after row %d of the verification", r+a)
			}
			if err := t.rewind(keep); err != nil {
				return nil, err
			}
			sp.stats.Restored++
		default:
			// Back to the state before this pass, and the accepted rows go
			// again at the head of the next one.
			if !t.recRewindAll() {
				why := "no reason given"
				if e, ok := t.ld.(nn.ErrReporter); ok {
					why = e.Err()
				}
				return nil, fmt.Errorf("model: the device could not rewind its recurrent state: %s", why)
			}
			if err := t.rewind(P); err != nil {
				return nil, err
			}
			nextReplay = rows[:r+1+a]
			sp.stats.Replayed += int64(len(nextReplay))
			// A pass that carried owed rows and rejected again owes them all
			// once more, and deferring again would let the debt grow with
			// every rejection. They are run now instead, as one chunk with no
			// head: one more pass, and the next round starts clean.
			if r > 0 {
				sp.cout = rowsOut{noHead: true}
				if err := t.stepRows(tokenRows(nextReplay), &sp.cout); err != nil {
					return nil, err
				}
				nextReplay = nextReplay[:0]
				sp.stats.Commits++
			}
		}
	}
	// What this round's verification of nr rows cost, the commit pass
	// included: what choose prices a round of that many rows at.
	sp.price(nr, time.Since(t1))

	// Catch-up: the draft rewinds to next's row + 1 (behind any rows still
	// owed) and runs the accepted drafts and y against the trunk's own hidden
	// states, its last row proposing the next round's first draft. A round
	// that drafted nothing leaves them owed (Speculator.owedTok).
	hid := func(j int) []float32 { return sp.tout.hidden[j*c.SpecHidW() : (j+1)*c.SpecHidW()] }
	if sp.d != nil && !sp.retired {
		back := P + r + 1 - len(sp.owedTok)
		if sp.fault == faultKeepRejectedKV {
			back = min(back, d.bpos[0]) // the trunk ran ahead of what it emitted
		}
		if err := d.rewind(back); err != nil {
			return nil, err
		}
		sp.owedTok = append(append(sp.owedTok, drafts[:a]...), y)
		for j := 0; j <= a; j++ {
			sp.owedHid = append(sp.owedHid, hid(j)...)
		}
	}
	copy(sp.h, hid(a))
	sp.out = append(append(sp.out[:0], drafts[:a]...), y)
	out := sp.out
	if sp.fault == faultAllocRound {
		out = append([]int32(nil), out...)
	}
	sp.replay = append(sp.replay[:0], nextReplay...)
	sp.next = y
	if sp.d == nil {
		sp.hist = append(sp.hist, out...)
	} else if !sp.retired && (k > 0 || len(sp.owedTok) >= d.chunkWidth()) {
		if err := sp.catchUp(k == 0); err != nil {
			return nil, err
		}
	}
	for _, x := range out {
		sm.Observe(x)
	}
	sp.stats.Emitted += int64(len(out))
	sp.countRound(k, r, len(out), time.Since(tr0))
	return out, nil
}

// decode is a retired session's round: plain decode of next, as
// ForwardGreedy (the device's argmax where the head is placed) or Forward and
// the sampler, with no hidden state read back and no prediction block run.
func (sp *Speculator) decode(sm *Sampler, greedy bool) ([]int32, error) {
	t0 := time.Now()
	var y int32
	if greedy && !sp.opt.logits && sp.opt.con == nil {
		var err error
		if y, err = sp.t.ForwardGreedy(sp.next); err != nil {
			return nil, err
		}
	} else {
		lg, err := sp.t.Forward(sp.next)
		if err != nil {
			return nil, err
		}
		m, err := sp.masked(0, lg)
		if err != nil {
			return nil, err
		}
		if y, err = sp.t.Sample(sm, m); err != nil {
			return nil, err
		}
		if sp.opt.logits {
			sp.lgs = append(sp.lgs[:0], lg)
		}
	}
	sp.commit(0, y)
	sm.Observe(y)
	sp.next = y
	sp.stats.Rounds++
	sp.stats.Emitted++
	sp.stats.Verify += time.Since(t0)
	sp.out = append(sp.out[:0], y)
	return sp.out, nil
}

// catchUp runs the owed rows through the prediction block, the last row's
// proposal in sp.dlog. A round's own catch-up is one step. The debt of rounds
// that drafted nothing (debt) has a length that is new nearly every time, and
// where the block runs ragged rows on a device a new row count compiles and
// records a step of its own -- flushing it in one step
// costs more than the decode it deferred, and as a prompt chunk the block's
// batch scratch was rebuilt beside the trunk's. So the debt goes in pieces no
// longer than the longest step this session already verifies as rows. Only a
// round's own catch-up is what choose prices (tCatch): the debt is the price
// of rounds that drafted nothing, paid a chunk at a time.
func (sp *Speculator) catchUp(debt bool) error {
	t0 := time.Now()
	n, w := len(sp.owedTok), sp.t.m.Cfg.SpecHidW()
	piece := n
	if debt && sp.d.rowsVerifiable() {
		piece = max(2, len(sp.vN)-1)
	}
	var err error
	for i := 0; i < n && err == nil; i += piece {
		j := min(i+piece, n)
		// Only the last piece's last row proposes; the others write KV.
		sp.dout = rowsOut{from: j - i - 1, logits: sp.dlog, hidden: sp.dhid}
		if j < n && j-i > 1 {
			sp.dout = rowsOut{noHead: true}
		}
		err = sp.draftRows(sp.owedTok[i:j], sp.owedHid[i*w:j*w], &sp.dout)
	}
	sp.owedTok, sp.owedHid = sp.owedTok[:0], sp.owedHid[:0]
	sp.stats.CatchUp += time.Since(t0)
	if !debt {
		sp.tCatch += time.Since(t0)
		sp.nCatch++
	}
	return err
}

// residual draws the corrected token after the trunk rejected draft i, x, at
// a row with logits lg: from max(0, p - q) normalised, p the trunk's
// distribution at the row (sp.dist) and q the draft's (qdists[i]). It draws z
// from p and keeps it with probability max(0, 1 - q(z)/p(z)), which is that
// distribution exactly and needs no vocabulary-sized arithmetic beyond what
// Sample runs.
//
// The rejection says the residual's mass is at least q(x) - p(x) > 0, so the
// expected number of draws is at most 1/(q(x) - p(x)). After enough draws that
// a residual of that mass is missed with probability below double precision's
// epsilon (2^-53), the last draw is taken as it stands.
func (sp *Speculator) residual(sm *Sampler, lg []float32, i int, x int32) (int32, error) {
	q := &sp.qdists[i]
	mass := float64(q.prob(x)) - float64(sp.dist.prob(x))
	limit := 1
	if mass > 0 {
		limit = int(math.Ceil(53 * math.Ln2 / mass))
	}
	var z int32
	for n := 0; n < limit; n++ {
		var err error
		if z, err = sp.t.Sample(sm, lg); err != nil {
			return 0, err
		}
		pz, qz := float64(sp.dist.prob(z)), float64(q.prob(z))
		if pz > 0 && sm.uniform() < 1-qz/pz {
			return z, nil
		}
	}
	return z, nil
}

// oracleAt is a gate's proposal for generated token g (see Speculator.oracle),
// or x where no gate set one.
func (sp *Speculator) oracleAt(g int, x int32) int32 {
	if sp.oracle == nil || g >= len(sp.oracle) {
		return x
	}
	sp.drafted++
	if sp.corrupt > 0 && sp.drafted%int64(sp.corrupt) == 0 {
		return (sp.oracle[g] + 1) % int32(sp.t.m.Cfg.NVocab)
	}
	return sp.oracle[g]
}

// price records a verification of nr rows that took d (vRecent).
func (sp *Speculator) price(nr int, d time.Duration) {
	for len(sp.vN) <= nr {
		sp.vRecent, sp.vN = append(sp.vRecent, nil), append(sp.vN, 0)
	}
	if nr != sp.lastRows {
		sp.lastRows, sp.streak = nr, 0
	} else if sp.streak++; sp.streak >= specSettle {
		if len(sp.vRecent[nr]) == specWindow {
			sp.vRecent[nr] = append(sp.vRecent[nr][:0], sp.vRecent[nr][1:]...)
		}
		sp.vRecent[nr] = append(sp.vRecent[nr], d)
		sp.vN[nr]++
	}
}

// specAliveCost is the share of decode's price keeping the prediction
// block in step may cost before a session that drafts no count past plain
// decode stops: on four V100s, Qwen3-Next-80B-A3B decoded at 57-70 tokens
// a second so against 84 plain.
const specAliveCost = 0.1

// countRound records a whole round of k drafts, r rows replayed, that
// decided tok tokens in d (Speculator.achieved).
func (sp *Speculator) countRound(k, r, tok int, d time.Duration) {
	if k > specMaxDraft {
		return
	}
	if k > 0 {
		sp.lastDraft = k
	} else if r > 0 {
		k = sp.lastDraft
	}
	if k != sp.roundK {
		sp.roundK, sp.kRun = k, 0
	}
	if sp.kRun++; sp.kRun > specSettle {
		sp.achieved[k].add(tok, d)
	}
}

// roundRates is a count's latest whole rounds, up to specRoundWindow: few,
// so a re-test's rounds replace what the count achieved before it soon.
type roundRates struct {
	d     [specRoundWindow]time.Duration
	tok   [specRoundWindow]int
	n, at int
}

const specRoundWindow = 4

func (w *roundRates) add(tok int, d time.Duration) {
	w.d[w.at], w.tok[w.at] = d, tok
	w.at = (w.at + 1) % specRoundWindow
	w.n = min(w.n+1, specRoundWindow)
}

// rate is the rounds' tokens a nanosecond, false under specRetireOn
// rounds: a sum rather than a median, since a replay's commit pass costs a
// whole pass every few rounds that a median would not see.
func (w *roundRates) rate() (float64, bool) {
	if w.n < specRetireOn {
		return 0, false
	}
	var d time.Duration
	tok := 0
	for i := range w.n {
		d += w.d[i]
		tok += w.tok[i]
	}
	return float64(tok) / float64(d), true
}

// offer records a round's drafts: kd offered, the first a accepted.
func (sp *Speculator) offer(kd, a int) {
	for len(sp.offered) < kd {
		sp.offered, sp.accepted = append(sp.offered, 0), append(sp.accepted, 0)
	}
	for i := 0; i < kd; i++ {
		if sp.offered[i] >= specAlphaWindow {
			sp.offered[i], sp.accepted[i] = sp.offered[i]/2, sp.accepted[i]/2
		}
		sp.offered[i]++
		if i < a {
			sp.accepted[i]++
		}
		if i >= a {
			break // a draft after the first rejection was never judged
		}
	}
}

// choose is how many tokens this round drafts: the fixed count when one was
// asked for (WithSpecDraft), and otherwise the count that maximises tokens
// per second on what this session has measured.
//
// A round of k drafts yields 1 + sum_{i<=k} prod_{j<=i} alpha_j tokens, alpha_j
// the acceptance at draft position j given position j-1 was accepted (counted
// in offer, with half a draft accepted and half rejected beside them so an
// untried position is neither certain nor hopeless, and a well-tried one is
// not held down from what it measured), and costs a verification of r+1+k rows (r the replayed ones), k-1
// draft steps (the first draft is the previous round's catch-up) and a
// catch-up -- except at k = 0, whose catch-up waits (owedTok) and runs a chunk
// at a time, so a session where speculation does not pay decodes at nearly
// decode's rate.
//
// The verification is priced per row count, because what an extra row costs
// is the device's and the model's: nearly nothing where a pass is bound by
// its weights, as much as a pass where it is bound by launches or by a
// recurrence stepped row by row. Nor is it reliably monotonic in the
// rows. So a count not measured is
// interpolated between measured ones where it has both, and past the deepest
// measured is priced as that one -- optimistic, so it gets tried -- never
// extrapolated from the counts below it, which can price a winning count
// out of reach. The first rounds measure one
// row and two (the first specSettle rounds of each are not counted), so the
// search always has plain decode to beat. A position not yet tried borrows the
// last tried one's alpha; the search runs one past the deepest tried and no
// further than specMaxDraft, so a model that keeps accepting is let draft
// deeper a round at a time and one that stops is not. A choice of no draft
// is re-tested on a doubling schedule (Speculator.probeAt).
func (sp *Speculator) choose() int {
	if s := sp.opt.sched; s != nil {
		return s[int(sp.stats.Rounds)%len(s)]
	}
	if sp.opt.draft > 0 {
		return sp.opt.draft
	}
	if sp.fault == faultBlindCount {
		return specMaxDraft
	}
	if sp.againLeft > 0 {
		sp.againLeft--
		return sp.again
	}
	settled := func(k int) int {
		sp.again, sp.againLeft = k, specSettle
		return k
	}
	measured := func(rows int) bool { return rows < len(sp.vN) && sp.vN[rows] > 0 }
	base := len(sp.replay) + 1
	switch {
	case !measured(1) || base > 1 && !measured(2):
		// The store's count is drafted until it is priced; a round with
		// replayed rows drafts nothing until rows of one are.
		if sp.prior > 0 && base == 1 && !measured(1+sp.prior) {
			return settled(sp.prior)
		}
		return 0
	case !measured(2):
		return 1
	}
	priced := func(j int) float64 {
		sp.vsort = append(sp.vsort[:0], sp.vRecent[j]...)
		slices.Sort(sp.vsort)
		return float64(sp.vsort[len(sp.vsort)/2])
	}
	tv := func(rows int) float64 {
		lo, hi := -1, -1 // the measured counts nearest rows from below and above
		for j := range sp.vN {
			if sp.vN[j] == 0 {
				continue
			}
			if j <= rows {
				lo = j
			} else if hi < 0 {
				hi = j
			}
		}
		switch {
		case lo == rows:
			return priced(rows)
		case lo >= 0 && hi >= 0:
			return priced(lo) + (priced(hi)-priced(lo))*float64(rows-lo)/float64(hi-lo)
		case hi >= 0:
			return priced(hi)
		}
		return priced(lo) // past the deepest measured: optimistic, so it is tried
	}
	deepest := min(len(sp.offered)+1, specMaxDraft)
	// A draft step is one row of one block; until one is measured it is
	// priced as a catch-up, which is one draft step of a few rows.
	tc := float64(sp.tCatch) / float64(sp.nCatch)
	td := tc
	if sp.nDraft > 0 {
		td = float64(sp.tDraft) / float64(sp.nDraft)
	}
	alpha := func(j int) float64 {
		if j >= len(sp.offered) {
			j = len(sp.offered) - 1
		}
		if j < 0 {
			return 0.5
		}
		return (float64(sp.accepted[j]) + 0.5) / (float64(sp.offered[j]) + 1)
	}
	// What the prices leave out -- a switch between widths, replayed rows
	// wider than any measured, the host's part of a round, an acceptance
	// counted over few drafts -- the rounds show: where decode's latest
	// whole rounds and a count's are measured, what the count achieved is
	// its rate, not its price, until its next rounds achieve otherwise. A
	// count not measured keeps its price, which leaves the rest out and so
	// gets it tried.
	_, rounds := sp.achieved[0].rate()
	rounds = rounds && base == 1 && sp.fault != faultBlindRounds
	rate := func(k int, priced float64) float64 {
		if a, ok := sp.achieved[k].rate(); ok && rounds {
			return a
		}
		return priced
	}
	best, bestK := rate(0, 1/tv(base)), 0
	// Decode kept in step runs its prediction block's rows between its own
	// (catchUp). Where that costs decode more than specAliveCost of its
	// price, a session that drafts nothing stops and decodes plainly: a
	// count is drafted only where it beats plain decode's price, which
	// stopping gets.
	de, _ := sp.achieved[0].rate()
	ready := !rounds || de >= (1-specAliveCost)/tv(1)
	if !ready {
		best = 1 / tv(1)
	}
	// try is the count its price puts nearest to winning: what a re-test
	// drafts, which a rise in acceptance turns into the winner.
	try, tryRate := 1, 0.0
	yield, run := 1.0, 1.0
	for k := 1; k <= deepest; k++ {
		run *= alpha(k - 1)
		yield += run
		p := yield / (tv(base+k) + float64(k-1)*td + tc)
		if p > tryRate {
			try, tryRate = k, p
		}
		if r := rate(k, p); r > best {
			best, bestK = r, k
		}
	}
	if bestK > 0 {
		sp.idle = 0
		if sp.spun++; sp.spun > sp.checkAt {
			sp.spun, sp.checkAt = 0, 2*sp.checkAt+1
			return settled(0)
		}
		return bestK
	}
	sp.spun = 0
	// Acceptance is the one thing a later round can change; the costs are
	// the device's. kOpt is the count that would win with every draft
	// accepted, if any does, searched to specMaxDraft rather than one past the
	// deepest tried. If none does after retireAfter re-tests -- each a
	// counted round, so a price is a median of several -- none ever will
	// here, and keeping the block in step costs a draft row a token. A
	// re-test drafts the count nearest to winning at the acceptance
	// measured, which a rise in acceptance turns into the winner, and not
	// kOpt: where rejections cost a pass, a deep re-test that most likely
	// rejects costs more than its measurement is worth.
	kOpt, opt := 0, 1/tv(base)
	for k := 1; k <= specMaxDraft; k++ {
		if r := float64(k+1) / (tv(base+k) + float64(k-1)*td + tc); r > opt {
			kOpt, opt = k, r
		}
	}
	// A count priced on fewer than specRetireOn verifications is measured
	// again before a session retires on it: one slow round prices a count
	// out of reach, and a retirement is kept (spectune.go).
	thin := 0
	for k := specMaxDraft; k >= 1; k-- {
		if r := base + k; r < len(sp.vN) && sp.vN[r] > 0 && sp.vN[r] < specRetireOn {
			thin = k
		}
	}
	if base == 1 && kOpt == 0 && thin == 0 && sp.retests >= retireAfter {
		sp.retired, sp.stats.Retired = true, true
		sp.owedTok, sp.owedHid = nil, nil
		return 0
	}
	// Being ready to draft costs more than drafting is worth: the session
	// stops, and keeps nothing, since its acceptance was its own.
	if !ready {
		sp.retired, sp.stats.Retired, sp.stats.Stopped = true, true, true
		sp.owedTok, sp.owedHid = nil, nil
		return 0
	}
	if sp.idle++; sp.idle > sp.probeAt {
		sp.idle, sp.probeAt = 0, min(2*sp.probeAt+1, specProbeMost)
		sp.retests++
		// What was measured before the drafts stopped weighs half against
		// what the re-test measures.
		for i := range sp.offered {
			sp.offered[i], sp.accepted[i] = sp.offered[i]/2, sp.accepted[i]/2
		}
		// kOpt is drafted until it is priced, so a session can retire.
		if r := base + kOpt; kOpt > 0 && (r >= len(sp.vN) || sp.vN[r] < specRetireOn) {
			return settled(kOpt)
		}
		k := max(try, thin)
		// A count whose rounds are not measured is re-tested until they
		// are, so one re-test prices it.
		if _, ok := sp.achieved[k].rate(); !ok {
			sp.again, sp.againLeft = k, specSettle+specRetireOn-1
			return k
		}
		return settled(k)
	}
	return 0
}

// specRetireOn is how many verifications of each measured count a session
// retires on: the median of three, so one slow round does not decide it.
const specRetireOn = 3

// specProbeMost is the most rounds of no draft between two re-tests: past
// it the doubling stops, so a session whose acceptance rises -- prose turning
// to code -- finds its way back within that many rounds, at the cost of a
// re-test's few rounds in every specProbeMost.
const specProbeMost = 63

// specAlphaWindow is how many drafts at a position its acceptance is
// counted over before the counts halve (offer): the acceptance follows
// what the session drafts now, not its whole history. Each re-test halves
// them too (choose), so a count turned off by a stretch of rejections comes
// back within a few re-tests once drafts are accepted again.
const specAlphaWindow = 32

// retireAfter is how many re-tests (Speculator.probeAt) a session that no
// count can win in takes before it stops speculating: three counted rounds
// of the counts that matter, so one slow round on a busy host does not
// decide it.
const retireAfter = 3

// specMaxDraft is the deepest the adaptive search drafts: it bounds what the
// optimistic price of an unmeasured count explores, every count up to it
// tried a few rounds before the search trusts its prices. Three drafts won
// where speculation paid; one more is explored past it. WithSpecDraft fixes any depth.
const specMaxDraft = 4

// specKeptRows is the most rows a verification of o's runs: the next token
// and the most drafts a round asks.
func specKeptRows(o specOpts) int {
	k := max(o.draft, specMaxDraft, specLookupDraft)
	for _, d := range o.sched {
		k = max(k, d)
	}
	return 1 + k
}

// specSettle is how many rounds in a row of one count come before the first
// that prices it: the switch from another count costs the two after it
// (Speculator.vRecent).
const specSettle = 2

// specWindow is how many of a count's latest verification times its price
// is the median of: enough that a slow round or two does not move it, few
// enough to follow a history that grows (attention lengthens with it).
const specWindow = 8

// SpecRows is the most rows one verification pass carries when the count of
// drafts is the adaptive search's (a lookup draft and the deepest model
// draft, and the row they follow). A device reserves a ragged step's scratch
// of this many rows at placement (gpu.Config.StepRows): a card the blocks
// filled refuses a narrow scratch built later, and a verify of three rows
// then runs every kernel that does not cut to its rows over the reserved
// prompt width. A fixed WithSpecDraft deeper than this runs in the next
// wider scratch that is built.
func SpecRows() int {
	return specLookupDraft + specMaxDraft + 1
}
