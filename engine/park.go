package engine

import "fmt"

// Parking is preemption for a session between tokens: Park gives back what the
// session holds on the device and, with a store, its sealed host KV pages;
// Resume takes them back. It is built from the two moves the five principles
// already gate -- a block's history moving between the device and the CPU
// (migrateKV, migrateRec) and KV paging (a sealed page is evicted into the
// store and faulted back, trim and fault) -- so a parked session resumes byte
// for byte where it stopped. The instance's blocks stay where they are: other
// sessions lease it.
//
// What stays: the session's recurrent state (one matrix per linear block, the
// size of a page or two, and never stored) and its unsealed tail page. A
// session with no store of its own parks into a private MemStore that Resume
// empties, so its pages are held once, in the store or in the cache, never in
// both. A parked instance must not step: the caller parks between tokens, never
// in one.

// ParkStats counts what a Park moved.
type ParkStats struct {
	// Blocks is how many blocks moved from the device to the CPU, KV and state with
	// them; PagesOut how many host KV pages (a key and a value page each count)
	// went to the store.
	Blocks, PagesOut int
}

// Park preempts the session. Parking a parked instance does nothing.
func (s *Instance) Park() (ParkStats, error) {
	return s.park()
}

// ParkInto is Park into st rather than the session's own store (a sharing
// session parks as Park does, its pages the shared store's): every sealed
// page the session holds is offered to st -- the ones its own store already
// had too, since that store may drop them (a bounded one does) while the
// session is parked -- and Resume faults them back from st and gives the
// session its own store back. A server parks into a view of its model's
// memory cache that holds what it is given until Resume (MemStore.Pinned).
func (s *Instance) ParkInto(st KVStore) (ParkStats, error) {
	if s.parked {
		return ParkStats{}, nil
	}
	if s.kv.share != nil {
		return s.park() // its sealed pages are the shared store's already
	}
	s.parkPrev = s.kv.store
	s.kv.store = st
	for li := s.kv.lo; li < len(s.kv.layers); li++ {
		s.kv.layers[li].lastSealed = 0
	}
	ps, err := s.park()
	if err != nil {
		s.kv.store, s.parkPrev = s.parkPrev, nil
	}
	return ps, err
}

func (s *Instance) park() (ParkStats, error) {
	var st ParkStats
	if s.parked {
		return st, nil
	}
	// The session's history on the device comes to the CPU; the instance's
	// blocks stay where they are, for every session leasing it, and the
	// history goes back up when the session next runs (use).
	if s.devCount() > 0 {
		sess := s.Session
		if !sess.away {
			s.hold(sess)
		}
		for li := s.lo; li < s.hi; li++ {
			if li >= len(sess.held) || sess.held[li].route != routeView {
				continue
			}
			if err := s.moveHistory(li, false); err != nil {
				return st, fmt.Errorf("model: park: %w", err)
			}
			sess.held[li] = heldBlock{route: routeLanes}
			st.Blocks++
		}
		sess.away = true
	}
	if _, ok := s.kv.store.(NoStore); ok && s.kv.share == nil {
		s.parkStore = NewMemStore()
		s.kv.store = s.parkStore
	}
	if s.kv.share != nil {
		// A sharing session's sealed pages are the shared store's copy, held
		// once: the session lets go of them and the store holds them for its
		// Resume, against its trim (parkShared).
		s.kv.seal(s.pos)
		st.PagesOut = s.kv.parkShared()
	} else {
		ev := s.kv.evicted
		// Seal first: a page the store does not hold is never evicted. The
		// tail page is being written and stays.
		s.kv.seal(s.pos)
		budget := s.kv.budget
		s.kv.budget = 1
		s.kv.trim(s.pos)
		s.kv.budget = budget
		st.PagesOut = int(s.kv.evicted - ev)
	}
	s.parked = true
	s.ParkedOut += int64(st.PagesOut)
	return st, nil
}

// Resume undoes Park: every page Park evicted comes back from the store, and
// the history Park brought to the CPU goes back to the device. It returns how
// many pages came back.
func (s *Instance) Resume() (int, error) {
	if !s.parked {
		return 0, nil
	}
	in := 0
	sess := s.Session
	for li := s.kv.lo; li < len(s.kv.layers); li++ {
		pg := &s.kv.layers[li]
		// The history Park brought home is still home here, whatever device
		// the instance places the block on now: its pages come back to the
		// CPU device's cache, and go up with the rest of it below.
		home := sess.away && (li >= len(sess.held) || sess.held[li].route != routeView)
		for n := range pg.out {
			if !pg.out[n] {
				continue
			}
			var err error
			if home {
				err = s.kv.faultHome(li, n)
			} else {
				err = s.kv.fault(li, n)
			}
			if err != nil {
				return in, fmt.Errorf("model: resume: layer %d page %d: %w", li, n, err)
			}
			in += 2
		}
	}
	s.parked = false
	s.ParkedIn += int64(in)
	s.kv.unpinAll() // every page is the session's again
	if s.parkStore != nil {
		// Every page is back in the cache: the store and its copies go with
		// the last reference, and the session is storeless again. Nothing was
		// sealed into it before Park, so the next park starts the mark over.
		s.parkStore = nil
		s.kv.store = NoStore{}
		for li := s.kv.lo; li < len(s.kv.layers); li++ {
			s.kv.layers[li].lastSealed = 0
		}
	}
	if s.parkPrev != nil {
		// ParkInto's store held the pages while parked; the session's own
		// store takes them again from here, so the mark starts over.
		s.kv.store, s.parkPrev = s.parkPrev, nil
		for li := s.kv.lo; li < len(s.kv.layers); li++ {
			s.kv.layers[li].lastSealed = 0
		}
	}
	// The history Park brought home goes back where the instance places
	// each block, through the session's own view of the device.
	if s.ld != nil {
		if err := s.comeBack(); err != nil {
			return in, err
		}
	}
	return in, nil
}

// Parked reports whether the session is parked.
func (s *Session) Parked() bool { return s.parked }

// HistoryBytes is what this session's history occupies wherever it lives --
// host pages and the device's alike -- at its current position, and
// PositionBytes what one more position adds. An admission budget is priced
// in them: KVBytes counts only the host's resident pages, which a session on
// the device or a parked one does not hold.
func (s *Instance) HistoryBytes() uint64 { return s.historyAt(s.pos) }

func (s *Instance) PositionBytes() uint64 { return s.historyAt(s.pos+1) - s.historyAt(s.pos) }

// historyAt is HistoryBytes at position pos: every attending layer's pages
// up to pos, a windowed layer's capped at its window and a page.
func (s *Instance) historyAt(pos int) uint64 {
	var b uint64
	for li := s.kv.lo; li < len(s.kv.layers); li++ {
		b += s.blockHistoryAt(li, pos)
	}
	return b
}
