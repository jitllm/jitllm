package engine

import "github.com/jitllm/jitllm/nn"

// A hybrid's restore points: where the prefix cache keeps a linear block's
// recurrent summary, so a prompt that shares a prefix with an earlier one
// resumes from it. A summary exists only at the instant the position is
// exactly there and cannot be sliced, so it is captured while the prefill
// steps the row loop (recRowPoint), every recEvery positions. The attention
// pages it pairs with are the shared store's, named by the chunks they hold
// (kvCache.aliasChunks). Restore probes those positions, largest first, and
// takes the first one whose pages and every summary are both there.
//
// Beside the spaced points, one at the position a prompt parts from the one
// the instance ran before it (recMark): the end of what they share, which the
// prompt after this one is likely to share too -- a request's state before
// each of its questions, a conversation before its newest turn -- so that
// prompt resumes exactly there and not at the spaced point below it.

// recEvery is the spacing of a hybrid's restore points in positions: the
// smallest power-of-two multiple of kvChunk at which one point's summaries
// cost no more than the attention history the same span adds, capped at the
// page. On LFM2 (a short convolution's two rows a block) it is kvChunk; on a
// gated delta rule, whose state is megabytes a block, the page. Zero on a
// model with no recurrence or no pages.
func (s *Instance) recEvery() int {
	if s.recEv != 0 {
		return max(s.recEv, 0)
	}
	s.recEv = -1
	p := s.recurrentBoundary()
	if !s.recurrent() || p == 0 {
		return 0
	}
	var point, perPos uint64
	for li := range s.c.NLayer {
		nc, ns := s.recLens(li)
		point += uint64(nc+ns) * 4
	}
	for li := s.kv.lo; li < len(s.kv.layers); li++ {
		if pg := &s.kv.layers[li]; pg.p > 0 {
			perPos += uint64(2*pg.pp/pg.p) * 4
		}
	}
	r := kvChunk
	for r < p && uint64(r)*perPos < point {
		r *= 2
	}
	s.recEv = min(r, p)
	return s.recEv
}

// recPointKey is the key and store index a summary at position pos is kept
// under: a page boundary's is the page's own key, one on a kvChunk boundary
// the chunk's (chunkKey, kept for the sequence where a fill's key is hashed
// afresh, so a restore probing every chunk hashes the prompt once), any other
// the partial page's named by its fill (pageKeyFill), as restoreKV reads
// them.
func (s *Instance) recPointKey(pos int) (string, int) {
	p := s.recurrentBoundary()
	al := s.attnLayer()
	if p == 0 || al < 0 || pos <= 0 {
		return "", 0
	}
	if pos%p == 0 {
		return s.kv.pageKey(al, pos/p-1), pos/p - 1
	}
	if pos%kvChunk == 0 {
		return s.kv.chunkKey(pos), pos / p
	}
	return s.kv.pageKeyFill(al, pos/p, pos%p), pos / p
}

// recPointsOn says this prefill keeps restore points: a single sequence
// under a cache namespace with a store, on a hybrid, outside a speculation
// step (whose rows may be rolled back).
func (s *Instance) recPointsOn() bool {
	if !s.recurrent() || s.kv.ns == "" || s.rows != nil {
		return false
	}
	_, none := s.kv.store.(NoStore)
	return !none
}

// sealRecLayer stores layer li's summary, read from the device it runs on,
// as the restore point at pos. The two are written as one entry through a
// buffer kept on the instance, so a warm prompt allocates nothing for it.
func (s *Instance) sealRecLayer(li, pos int) bool {
	key, idx := s.recPointKey(pos)
	if key == "" {
		return false
	}
	// A block whose device keeps its restore points: copied there, on the
	// card.
	if d := s.recDev(li); d != nil {
		return d.SnapRec(li, idx, key)
	}
	conv, state := s.recStaged(li)
	if !s.recIO(li, conv, state, false) {
		s.kv.syncFailed++
		return false
	}
	s.recRd.Reset(kvBytesOf(s.recBuf[:len(conv)+len(state)]))
	if err := s.kv.store.Set(key, s.recurrentLayer(li), idx, &s.recRd); err != nil {
		s.kv.failed++
		return false
	}
	s.kv.stored++
	return true
}

// recRowPoint is the host row loop's half: after the row that leaves the
// sequence at pos, a host linear block's summary is a restore point when pos
// is one.
func (s *Instance) recRowPoint(li, slot, pos int) {
	if slot != 0 || !s.recPointsOn() || !s.recPoint(pos) {
		return
	}
	s.sealRecLayer(li, pos)
}

// recPoint says pos is a restore point of this prefill: a multiple of
// recEvery, or the mark.
func (s *Instance) recPoint(pos int) bool {
	r := s.recEvery()
	return r > 0 && pos > 0 && (pos%r == 0 || pos == s.recMark)
}

// lastRecPoint is the last spaced restore point at or below end, 0 on a
// model that keeps none.
func (s *Instance) lastRecPoint(end int) int {
	r := s.recEvery()
	if r <= 0 {
		return 0
	}
	return end / r * r
}

// markParting sets recMark for a cached prompt named by key: where it parts
// from the last one, when that is inside it. The key is kept for the next.
func (s *Instance) markParting(key []int32) {
	s.recMark = 0
	if !s.recurrent() {
		return
	}
	c := 0
	for c < len(key) && c < len(s.recLast) && key[c] == s.recLast[c] {
		c++
	}
	// On the kvChunk grid, where restore looks for points (a mark from an
	// earlier prompt is another prompt's to find).
	if c = c / kvChunk * kvChunk; c > 0 && c < len(key) {
		s.recMark = c
	}
	s.recLast = append(s.recLast[:0], key...)
}

// recChunkPoint is a chunk's end: where it ends on a restore point, a placed
// linear block's summary is read from its device and stored as the point
// (its row loop runs there, out of recRowPoint's reach). pos is where the
// chunk ended.
func (s *Instance) recChunkPoint(slot, pos int) {
	if slot != 0 || !s.recPointsOn() || !s.recPoint(pos) || s.devCount() == 0 || s.ld == nil {
		return
	}
	for li := s.lo; li < len(s.blockRoutes); li++ {
		if s.blockRoutes[li] != routeView || !s.keepsRec(li) || s.recDev(li) != nil {
			continue
		}
		// Read from the device where it keeps no points.
		if !s.sealRecLayer(li, pos) {
			return
		}
	}
	s.sealRecOnDevice(pos)
}

// sealRecOnDevice keeps the point at pos of every block whose device keeps
// its restore points, in one call (nn.RecShareDevice.SnapRecs).
func (s *Instance) sealRecOnDevice(pos int) bool {
	key, idx := s.recPointKey(pos)
	if key == "" {
		return false
	}
	s.recBatch = s.recBatch[:0]
	var d nn.RecShareDevice
	for li := range s.c.NLayer {
		if !s.keepsRec(li) {
			continue
		}
		if x := s.recDev(li); x != nil {
			d = x
			s.recBatch = append(s.recBatch, int32(li))
		}
	}
	return d == nil || d.SnapRecs(s.recBatch, idx, key)
}

// recPointAt reports whether every linear block's summary for position pos is
// in the store, and leaves them in rconv/rstate when it is: the probe a
// restore asks before it takes a fill.
func (s *Instance) recPointAt(pos int) bool {
	key, idx := s.recPointKey(pos)
	return key != "" && s.faultRecurrentAt(idx, key, false)
}

// aliasMark names the shared pages the mark falls inside by the mark's fill
// (pageKeyFill), once the prompt has run past it: the restore of exactly
// that prefix, which a spaced point below it would miss.
func (s *Instance) aliasMark(from, pos int) {
	m := s.recMark
	if !s.recPointsOn() || s.kv.share == nil || m <= from || m >= pos {
		return
	}
	for li := s.kv.lo; li < len(s.kv.layers); li++ {
		if pg := &s.kv.layers[li]; pg.p > 0 && m%pg.p != 0 {
			s.kv.aliasPage(li, m/pg.p, s.kv.pageKeyFill(li, m/pg.p, m%pg.p))
		}
	}
}

// recDev is the device keeping block li's restore points when the session
// shares through the prefix cache and the device keeps them
// (nn.RecShareDevice), nil otherwise.
func (s *Instance) recDev(li int) nn.RecShareDevice {
	if s.kv.share == nil || !s.devAt(li) {
		return nil
	}
	d, _ := s.ld.(nn.RecShareDevice)
	return d
}
