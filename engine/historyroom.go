package engine

import (
	"fmt"
	"slices"
	"time"

	"github.com/jitllm/jitllm/engine/tune"
)

// HistoryRoom is what makes room on a card for a history that outgrows it
// once nothing else on the card can give way (WithRoomMaker): blocks moving
// to the CPU device, their history with them, or the history's oldest pages
// going to host memory, read back in passes at every step. Whichever it is,
// the instance settles on it: a block comes back only for room nothing sent
// home to make, and history in host memory comes back with the blocks that
// make its room.
type HistoryRoom int

const (
	// HistoryMeasured times both at the instance's first shortage, a run of
	// decode steps under each -- the history sent home first, then brought
	// back with blocks moved for its room -- and settles on the faster:
	// blocks unless history in host memory is faster by HistoryRoomMargin.
	// History in host memory is timed again whenever its pages there have
	// doubled, its steps' cost growing with them.
	// The answer is kept in the tune store under the card, the CPU beside it
	// and the model's shape, and an instance that finds one there measures
	// nothing.
	HistoryMeasured HistoryRoom = iota
	// HistoryToCPU moves blocks to the CPU device before any history goes
	// to host memory.
	HistoryToCPU
	// HistoryHome sends history to host memory before any block moves.
	HistoryHome
)

// HistoryRoomMargin is how much faster history in host memory must be for
// HistoryMeasured to choose it: blocks on the CPU come back on their own
// when room returns, history in host memory does not.
const HistoryRoomMargin = 1.05

// ParseHistoryRoom reads a HistoryRoom by name: "measured", "cpu" or
// "home".
func ParseHistoryRoom(v string) (HistoryRoom, error) {
	switch v {
	case "measured", "":
		return HistoryMeasured, nil
	case "cpu":
		return HistoryToCPU, nil
	case "home":
		return HistoryHome, nil
	}
	return 0, fmt.Errorf("history room %q: want measured, cpu or home", v)
}

// WithHistoryRoom sets what makes room for a history that outgrows its card
// (HistoryRoom). HistoryMeasured is the default.
func WithHistoryRoom(h HistoryRoom) Option { return func(l *loadOpts) { l.opt.historyRoom = h } }

// SetHistoryRoom is WithHistoryRoom for this instance, from its next
// shortage on.
func (s *Instance) SetHistoryRoom(h HistoryRoom) {
	s.opt.historyRoom = h
	s.hr = histRoom{}
}

// HistoryRoomChoice reports what this instance makes room with -- blocks to
// the CPU (HistoryToCPU) or history to host memory (HistoryHome) -- and
// whether it settled: by the option, the tune store or a measurement.
func (s *Instance) HistoryRoomChoice() (HistoryRoom, bool) {
	switch s.opt.historyRoom {
	case HistoryToCPU, HistoryHome:
		return s.opt.historyRoom, true
	}
	if s.hr.settled && s.hr.best == histHome {
		return HistoryHome, true
	}
	return HistoryToCPU, s.hr.settled
}

// HistoryRoomTimes is the median decode step HistoryMeasured timed under
// each choice, blocks first; zero where it timed none.
func (s *Instance) HistoryRoomTimes() (blocks, home time.Duration) {
	return s.hr.took[histBlocks], s.hr.took[histHome]
}

const (
	histBlocks = iota
	histHome
)

const (
	histIdle = iota
	histTiming
)

const (
	// histWarm is the steps skipped after a switch: the first ones pay
	// for the move.
	histWarm = 2
	// histRun is the steps timed under each choice.
	histRun = 8
)

// histRoom is HistoryMeasured's state: a tune.Search over the two choices,
// which an instance finds settled in the tune store or measures at its first
// shortage -- history in host memory first, then the same history brought
// back with blocks moved for it -- and keeps.
type histRoom struct {
	settled, looked bool
	best            int
	// phase is histTiming while arm's steps are timed.
	phase, arm int
	// rows is the rows of the first step timed: a step of another width is
	// not timed.
	rows    int
	skip    int
	n       int
	steps   [histRun]float64
	took    [2]time.Duration
	key     tune.Key
	keep    bool
	store   tune.Entries
	why     string
	letHome bool
	// awayAt is the history's pages per block in host memory when history
	// in host memory was last chosen: its steps cost more as it grows, so
	// the choice is timed again at twice as many (histStep).
	awayAt int
}

func (h *histRoom) Setting() int    { return h.best }
func (h *histRoom) Observe(float64) {}
func (h *histRoom) Settled() bool   { return h.settled }
func (h *histRoom) Best() int       { return h.best }
func (h *histRoom) Settle(v int) bool {
	if v != histBlocks && v != histHome {
		return false
	}
	h.best, h.settled = v, true
	return true
}

// histRev is the history room's revision in the tune store.
const histRev = 1

// histLook resumes the answer the tune store holds for this instance's card,
// once.
func (s *Instance) histLook() {
	h := &s.hr
	if h.looked {
		return
	}
	h.looked = true
	tk, ok := s.ld.(tuneKeyed)
	if s.opt.seamPeer == "" || !ok {
		return
	}
	h.key, h.keep = tk.TuneKey(0, "history-room", histRev, tune.ModelShape(s.m.Container)+"|"+s.opt.seamPeer)
	h.store = s.opt.tune.Entries()
	if h.keep && tune.Resume(h.store, h.key, h) {
		h.why = "the tune store's answer"
	}
}

// blocksCanLeave says a block has a device to move to: one listed, and
// relocation on.
func (s *Instance) blocksCanLeave() bool { return s.relocate && s.listed(routeLanes) }

// keepsHistory says this instance's asks for history room keep the history
// on the card, blocks moving for the room instead: where the choice is
// blocks, the device can keep it, and a block has somewhere to go.
func (s *Instance) keepsHistory() bool {
	if s.ldKeep == nil || s.hr.letHome || !s.blocksCanLeave() {
		return false
	}
	switch s.opt.historyRoom {
	case HistoryToCPU:
		return true
	case HistoryHome:
		return false
	}
	if s.hr.phase == histTiming {
		return s.hr.arm == histBlocks
	}
	// Unsettled, an ask keeps the history so the first shortage is seen
	// (histShort).
	s.histLook()
	return !s.hr.settled || s.hr.best == histBlocks
}

// reserveKV asks session se's view for pos positions of its history as
// this instance makes room: kept on the card where it keeps history
// (keepsHistory), else as the device answers any ask.
func (s *Instance) reserveKV(se *Session, pos int) bool {
	if se.ldKeep == nil || !s.keepsHistory() {
		return se.ld.ReserveKV(pos)
	}
	return se.ldKeep.ReserveKVKept(pos)
}

// reserveKept is ReserveKV answered with nothing sent home, where the device
// can: what a block coming back asks (reclaim), so no block returns by
// pushing the history it gave way to off the card.
func (s *Instance) reserveKept(pos int) bool {
	if s.ldKeep != nil && !s.hr.letHome {
		return s.ldKeep.ReserveKVKept(pos)
	}
	return s.ld.ReserveKV(pos)
}

// roomAhead is the positions a step reserves at pos: a page of positions
// ahead (reserveRuns), within the session's limit.
func (s *Instance) roomAhead(pos int) int {
	ahead := (pos + 63) &^ 63
	if se := s.Session; se != nil && se.limit > 0 {
		return max(min(ahead, se.limit), pos)
	}
	return ahead
}

// histShort is a shortage relocateUntil is about to answer: under
// HistoryMeasured, with no answer kept, the first one is answered with
// history sent home, and its steps timed. It reports whether it started, so
// the caller asks again.
func (s *Instance) histShort() bool {
	h := &s.hr
	if s.opt.historyRoom != HistoryMeasured || h.phase != histIdle || !s.blocksCanLeave() {
		return false
	}
	if s.ldKeep == nil {
		return false
	}
	if s.histLook(); h.settled {
		return false
	}
	h.phase, h.arm, h.rows, h.skip, h.n = histTiming, histHome, 0, histWarm, 0
	return true
}

// histGaveUp is relocateUntil's last answer where no block could move and
// the history still does not fit: the history goes home after all, as the
// device answers any ask -- nothing is refused for the choice.
func (s *Instance) histGaveUp(fits func() bool) {
	if !s.keepsHistory() {
		return
	}
	s.hr.letHome = true
	if !fits() {
		s.settleSqueeze()
	}
	s.hr.letHome = false
}

// histStep times a finished step for HistoryMeasured and moves its timing
// on: a run of steps with history in host memory, then with it brought back
// and blocks on the CPU, then the choice.
func (s *Instance) histStep() {
	h := &s.hr
	if h.phase == histIdle && h.settled && h.best == histHome && s.opt.historyRoom == HistoryMeasured && s.ldKeep != nil {
		switch away := s.ldKeep.HistoryAway(); {
		case h.awayAt == 0:
			h.awayAt = away
		case away >= 2*h.awayAt:
			h.settled, h.why = false, ""
			h.phase, h.arm, h.rows, h.skip, h.n = histTiming, histHome, 0, histWarm, 0
		}
		return
	}
	if h.phase != histTiming || s.stepDecode == 0 || h.rows != 0 && s.stepDecode != h.rows {
		return
	}
	h.rows = s.stepDecode
	if h.skip > 0 {
		h.skip--
		return
	}
	h.steps[h.n] = time.Since(s.stepFrom).Seconds()
	if h.n++; h.n < histRun {
		return
	}
	slices.Sort(h.steps[:])
	h.took[h.arm] = time.Duration(h.steps[histRun/2] * float64(time.Second))
	h.n, h.skip = 0, histWarm
	if h.arm == histHome {
		h.arm = histBlocks
		if !s.histToBlocks() {
			s.histSettle(histHome, "no block could move for the history in host memory", false)
		}
		return
	}
	best, why := histBlocks, "blocks on the CPU were as fast"
	if float64(h.took[histHome])*HistoryRoomMargin < float64(h.took[histBlocks]) {
		best, why = histHome, "history in host memory was faster"
	}
	s.histSettle(best, why, true)
}

// histSettle ends the measurement at best, kept in the tune store where it
// decided.
func (s *Instance) histSettle(best int, why string, decided bool) {
	h := &s.hr
	h.phase, h.best, h.settled, h.why = histIdle, best, true, why
	if h.awayAt = 0; best == histHome && s.ldKeep != nil {
		h.awayAt = s.ldKeep.HistoryAway()
	}
	if decided && h.keep {
		// A save that fails leaves the next start to measure again.
		tune.Keep(h.store, h.key, h)
	}
}

// histToBlocks brings the history in host memory back onto the card,
// blocks moving to the CPU for its room until it fits, and reports whether
// it all came back.
func (s *Instance) histToBlocks() bool {
	hk := s.ldKeep
	if hk == nil {
		return false
	}
	s.fixKVGroups()
	defer s.fixKVGroups()
	defer func() { s.roomSeen = s.roomGen() }()
	for !hk.HistoryBack() {
		li := s.relocationVictim()
		if li < 0 || !s.migrateKV(li, s.pos, false) || !s.migrateRec(li, false) {
			return false
		}
		s.relocateOff(li)
	}
	return true
}

// HistoryRoomWhy says what settled HistoryMeasured, "" before it settled.
func (s *Instance) HistoryRoomWhy() string { return s.hr.why }
