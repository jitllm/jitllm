package engine

import (
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/jitllm/jitllm/nn"
)

// PlaceBlocks is MoveBlocks from the CPU with the tier choosing the card:
// the blocks of [lo, hi) this instance runs on the CPU go to whichever attached
// device takes them, with their history, wherever they sit in the stack. A
// block already on a device is left alone; one every device declines stays
// on the CPU and the others are still placed. A block relocation moved off
// for its history's room, where the instance keeps history on the card
// (WithHistoryRoom), is not offered: it comes back on a room report
// (reclaim), not by sending the history it gave way to home. It reports how
// many blocks it placed.
//
// Call it between tokens, like every placement call.
func (s *Instance) PlaceBlocks(lo, hi int) (n int, err error) {
	defer func() { err = s.settled(err) }()
	if s.ld == nil {
		return 0, fmt.Errorf("model: no device attached (SetDevice first)")
	}
	lo, hi = max(lo, s.lo), min(hi, s.hi)
	if lo >= hi {
		return 0, nil
	}
	if s.moved == nil || !s.keepsHistory() {
		placed, err := s.placeOnto(lo, hi, "", nil)
		return len(placed), err
	}
	owed := slices.Clone(s.moved)
	defer func() {
		for li, was := range owed {
			if was && !s.devAt(li) {
				s.markMoved(li)
			}
		}
	}()
	for a := lo; a < hi; {
		if owed[a] && !s.devAt(a) {
			a++
			continue
		}
		b := a + 1
		for b < hi && !(owed[b] && !s.devAt(b)) {
			b++
		}
		placed, e := s.placeOnto(a, b, "", nil)
		n += len(placed)
		err = errors.Join(err, e)
		a = b
	}
	return n, err
}

// placeOntoSet is MoveBlocks onto a SET of devices: the blocks of [lo, hi)
// that run on the CPU go to the first device of devs that takes each, the
// devices offered in order, each offered what the ones before it left --
// which is the contiguous run per device the tier's own router places
// (gpu.GPU.prepLayer). A block already on a device of the set stays there,
// and a block every one of them declines stays on the CPU. An EMPTY devs is
// every device the tier holds, with the router choosing: a tier whose devices
// a placement cannot name has nothing to offer them by.
//
// It offers device by device rather than always letting the tier choose
// because the set is the devices the caller named: the tier may hold others,
// and a block on one of those is a block nobody asked it to run.
//
// As MoveBlocks does, it brackets the offers: every session that is not the
// one bound gives its blocks back with their history first (vacate), and each
// takes them again on the new placement after (settled). Without the pair a
// session is left holding a block's history where the instance has since
// moved the block -- a history that is no longer there, which Turns counts as
// stranded.
//
// Call it between tokens, like every placement call. Callers hold s.mu.
func (s *Instance) placeOntoSet(lo, hi int, devs []string) (placed []int, err error) {
	defer func() { err = s.settled(err) }()
	lo, hi = s.groupWhole(lo, hi)
	if _, _, err := s.vacate(lo, hi); err != nil {
		return nil, err
	}
	// "" is the tier's own choice among every device it holds (placeOnto).
	names := devs
	if len(names) == 0 {
		names = []string{""}
	}
	for _, d := range names {
		off := false
		for li := lo; li < hi && !off; li++ {
			off = !s.devAt(li)
		}
		if !off {
			break
		}
		p, e := s.placeOnto(lo, hi, d, nil)
		placed = append(placed, p...)
		err = errors.Join(err, e)
	}
	slices.Sort(placed)
	return placed, err
}

// markMoved records block li as one relocation took off the device (reclaim).
func (s *Instance) markMoved(li int) {
	if s.moved == nil {
		s.moved = make([]bool, len(s.m.Layers))
	}
	s.moved[li] = true
}

// placeOnto puts the CPU blocks of [lo, hi) on the device named to ("" the
// tier's choice) through the offer path, and their history after them: the
// card holds it, and the CPU device's pages of it go, but where a block on
// the CPU device reads it, whose copy they are now (histcross.go). A block
// whose history a pending move copied ahead (ahead, nil for none) is sent
// only the rest. It reports the blocks placed.
func (s *Instance) placeOnto(lo, hi int, to string, ahead *PendingMove) ([]int, error) {
	if s.ld == nil {
		return nil, fmt.Errorf("model: no device attached (SetDevice first)")
	}
	defer s.followSystem()
	defer s.fixKVGroups()
	s.moved, s.declinedAt = nil, nil
	var fresh []int
	for li := lo; li < hi; li++ {
		if !s.devAt(li) {
			fresh = append(fresh, li)
		}
	}
	if len(fresh) == 0 {
		return nil, nil
	}
	was := s.placeErr
	s.offerOn, s.placeErr = to, nil
	// The offers are one placement, ended as an attach's is (nn.Placer): the
	// device forms what a prompt, a step of rows and a picture of each width
	// read over the blocks it now holds, so no step after the move composes.
	if pl, ok := s.ld.(nn.Placer); ok {
		s.offerPlaced(pl, lo, hi)
	} else {
		s.offerRange(lo, hi)
	}
	err := s.placeErr
	s.offerOn, s.placeErr = "", was
	var placed []int
	for i, li := range fresh {
		if !s.devAt(li) {
			continue
		}
		if !s.migrateUp(li, ahead.histFrom(li), s.pos) || !s.migrateRec(li, true) {
			// Resident without its history: it would attend over nothing.
			// Give it back, and every block placed after it.
			for _, lj := range fresh[i:] {
				if s.devAt(lj) {
					s.ld.ReleaseLayers(lj, lj+1)
					s.unmarkOnDev(lj)
				}
			}
			return placed, fmt.Errorf("model: block %d's history would not move to the device", li)
		}
		s.dropUnread(li)
		s.heldFollows(li)
		placed = append(placed, li)
	}
	return placed, err
}

// moveOffCards is MoveBlocks to the CPU: blocks [lo, hi) come off their devices
// with their history, wherever they sit in the stack -- the CPU block between
// two device runs it leaves is a placement the steps run as they run
// relocation's. A pinned block refuses the call before anything moves; a
// block whose history will not come to the CPU stays where it is, and the
// call reports it.
func (s *Instance) moveOffCards(lo, hi int, ahead *PendingMove) (mv BlockMove, err error) {
	if s.ld == nil {
		return mv, nil
	}
	var on []int
	for li := lo; li < hi; li++ {
		if s.devAt(li) {
			if s.pinnedOnDev(li) {
				return mv, fmt.Errorf("model: block %d is pinned to its device", li)
			}
			on = append(on, li)
		}
	}
	if len(on) == 0 {
		return mv, nil
	}
	t0 := time.Now()
	defer func() { mv.Pause = time.Since(t0) }()
	// The projection stays on its card while a block of this instance is
	// left beside it, as a move between cards leaves it (Commit). With the
	// last of them one the engine placed comes to the CPU, its card's copy
	// given back, and the next move to a card takes it there (headHome); one
	// the caller named stays (MoveHead). Asked once fixKVGroups has brought
	// every group home.
	nd, named := s.ld.(nn.NamedDevice)
	headWas, beside := "", false
	if named && s.head != nil && !s.headNamed {
		var on bool
		headWas, on = nd.HeadDeviceName()
		beside = on && s.anyBlockOn(nd, headWas)
	}
	defer func() {
		if s.head != nil && (!named || beside && !s.anyBlockOn(nd, headWas)) {
			s.releaseHead()
			s.headHome, mv.Head = true, true
		}
	}()
	defer s.followSystem()
	defer s.fixKVGroups()
	s.moved, s.declinedAt = nil, nil
	for _, li := range on {
		var moved bool
		if from := ahead.histFrom(li); from > 0 {
			moved = s.migrateTail(li, from, s.pos)
			mv.KVAhead += s.blockHistoryAt(li, from)
		} else {
			moved = s.migrateKV(li, s.pos, false)
		}
		if !moved || !s.migrateRec(li, false) {
			return mv, fmt.Errorf("model: block %d's history would not come home", li)
		}
		s.ld.ReleaseLayers(li, li+1)
		s.unmarkOnDev(li)
		s.heldFollows(li)
		mv.Moved = append(mv.Moved, li)
		mv.KVBytes += s.blockHistoryAt(li, s.pos)
		mv.RecBytes += s.recBytesOf(li)
	}
	return mv, nil
}

// Reclaim offers the device, now, the blocks it owes -- the ones it declined
// for room at the attach and the ones relocation took off -- as the next
// step's pre-flight does once the device reports room (reclaim), each with
// every session's history: a caller that raised a budget (gpu.GPU.Grow)
// brings them back between steps rather than in its next request's first,
// and one whose sessions gave history back brings back what that history
// sent home, which no device reports. It reports how many blocks the device
// holds after it that it did not before.
//
// Call it between tokens, like every placement call.
func (s *Instance) Reclaim() int {
	if s.ld == nil || s.moved == nil {
		return 0
	}
	before := s.devCount()
	s.reclaimAsked = true
	s.relocateUntil(s.pos, func() bool { return s.settleHist() == nil })
	s.settleHist()
	return max(0, s.devCount()-before)
}

// TrimDeviceHistory gives the device's pages past the session's position
// back to the device's pool (nn.KVTrimmer), and reports whether any went. A
// reset session keeps its pages for its next sequence to write over; once
// none is coming, they are room a block coming back takes (the pool gives
// them to the budget as it needs them), and the session grows into the
// pool again when one does.
func (s *Instance) TrimDeviceHistory() bool {
	t, ok := s.ld.(nn.KVTrimmer)
	return ok && t.TrimKV(s.pos)
}

// Owes is how many blocks relocation sent home that the device has not
// taken back (Reclaim).
func (s *Instance) Owes() int {
	n := 0
	for li, m := range s.moved {
		if m && (s.declinedAt == nil || !s.declinedAt[li]) {
			n++
		}
	}
	return n
}
