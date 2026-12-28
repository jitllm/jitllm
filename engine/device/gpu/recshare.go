package gpu

import "github.com/jitllm/jitllm/backend"

// A hybrid's restore points on the card: the prefix cache keeps a linear
// block's recurrent summary at the positions a prompt may resume from
// (model's recpoint.go), named like the pages beside it. A block placed here
// keeps them here, where its state lives: SnapRec copies the session's state
// into a snapshot on the card, LoadRec copies one back into the session's
// seat. Nothing crosses the bus. The snapshots of a block are a bounded set,
// the oldest reused for the next (recSnapCap), freed with the block.

// recSnap is one snapshot: the convolution window and the delta state of one
// sequence, its block's recC and recS floats, the store index the host keeps
// the point under, and the bytes it is charged.
type recSnap struct {
	c, s  backend.Buf
	key   string
	n     int
	bytes uint64
}

// recSnapCap is how many snapshots a block keeps: as many as fit 32 MiB, at
// least 4 and at most 64.
func (g *devTier) recSnapCap(l *layer) int {
	b := (l.recC + l.recS) * 4
	if b <= 0 {
		return 0
	}
	return min(max(32<<20/b, 4), 64)
}

// recSeatOf is session sid's seat in block li's pools, one row: the pair and
// the seat. False when the block keeps no recurrent state for sid here.
func (g *devTier) recSeatOf(sid uint64, li int) (*layer, *recPair, recSeat, bool) {
	l := g.layers[li]
	rp := l.recOf(sid)
	st, ok := g.recSeats[sid]
	if l == nil || rp == nil || !ok || st.rows != 1 || l.pool == nil || l.recC == 0 && l.recS == 0 {
		return nil, nil, recSeat{}, false
	}
	return l, rp, st, true
}

// snapRec copies session sid's state on block li into the snapshot named key,
// the host's store index n. Callers hold g.mu, outside any submission.
func (g *devTier) snapRec(sid uint64, li, n int, key string) bool {
	l, rp, st, ok := g.recSeatOf(sid, li)
	if !ok {
		return false
	}
	sn := g.recSnapAt(li, key)
	if sn == nil {
		if sn = g.recSnapSlot(li); sn == nil {
			return false
		}
		sn.key = key
		g.recSnaps[li] = append(g.recSnaps[li], sn)
	}
	sn.n = n
	sh := rp.cur
	if g.recShared {
		sh = 0
	}
	// Queued, and run with the rest of the point's blocks in one call
	// (flushSnaps).
	if l.recC > 0 {
		g.snapList = append(g.snapList, backend.CopyRange{Dst: sn.c, Src: l.pool.c[rp.cur], SrcOff: st.base * l.recC * 4, N: l.recC * 4})
	}
	if l.recS > 0 {
		g.snapList = append(g.snapList, backend.CopyRange{Dst: sn.s, Src: l.pool.s[sh], SrcOff: st.base * l.recS * 4, N: l.recS * 4})
	}
	g.snapCount++
	return true
}

// flushSnaps runs the copies snapRec queued, as one list (backend.CopyAll),
// and counts the points they kept: the blocks queued before a refusal are
// kept still. It reports ok, false too when the list fails.
func (g *devTier) flushSnaps(ok bool) bool {
	if len(g.snapList) > 0 {
		if err := backend.CopyAll(g.dev, g.snapList); err != nil {
			g.fail("SnapRec: " + err.Error())
			ok = false
		} else {
			g.RecPointsKept += g.snapCount
		}
	}
	clear(g.snapList)
	g.snapList, g.snapCount = g.snapList[:0], 0
	return ok
}

// recSnapAt is block li's snapshot named key, nil when it keeps none.
// Callers hold g.mu.
func (g *devTier) recSnapAt(li int, key string) *recSnap {
	for _, sn := range g.recSnaps[li] {
		if sn.key == key {
			return sn
		}
	}
	return nil
}

// recSnapSlot is a snapshot buffer for block li: a new one while the block
// keeps fewer than recSnapCap, else its oldest, forgotten. Callers hold g.mu.
func (g *devTier) recSnapSlot(li int) *recSnap {
	if g.recSnaps == nil {
		g.recSnaps = map[int][]*recSnap{}
	}
	l := g.layers[li]
	if l == nil {
		return nil
	}
	if ss := g.recSnaps[li]; len(ss) > 0 && len(ss) >= g.recSnapCap(l) {
		sn := ss[0]
		g.recSnaps[li] = append(ss[:0], ss[1:]...)
		return sn
	}
	// A snapshot takes free room only: it is a cache, and paging a block
	// out for it would cost every step what a restore saves once.
	before, ok := g.roomHold(uint64(max(l.recC, 1)+l.recS) * 4)
	if !ok {
		if ss := g.recSnaps[li]; len(ss) > 0 {
			sn := ss[0]
			g.recSnaps[li] = append(ss[:0], ss[1:]...)
			return sn
		}
		return nil
	}
	defer g.unclaim(before)
	c, err := g.alloc(max(l.recC, 1) * 4)
	if err != nil {
		return nil
	}
	sn := &recSnap{c: c, bytes: uint64(max(l.recC, 1)+l.recS) * 4}
	if l.recS > 0 {
		if sn.s, err = g.alloc(l.recS * 4); err != nil {
			c.Free()
			return nil
		}
	}
	g.charge(sn.bytes)
	return sn
}

// hasRec says block li keeps the snapshot named key. Callers hold g.mu.
func (g *devTier) hasRec(li int, key string) bool {
	return g.recSnapAt(li, key) != nil
}

// loadRec copies the snapshot named key into session sid's seat on block li,
// both halves. Callers hold g.mu, outside any submission.
func (g *devTier) loadRec(sid uint64, li int, key string) bool {
	sn := g.recSnapAt(li, key)
	l, _, st, ok := g.recSeatOf(sid, li)
	if sn == nil || !ok {
		return false
	}
	for i := 0; i < 2; i++ {
		if l.recC > 0 {
			if err := g.dev.Copy(l.pool.c[i], st.base*l.recC*4, sn.c, 0, l.recC*4); err != nil {
				g.fail("LoadRec: " + err.Error())
				return false
			}
		}
		if l.pool.s[i] == nil || l.recS == 0 {
			continue
		}
		if err := g.dev.Copy(l.pool.s[i], st.base*l.recS*4, sn.s, 0, l.recS*4); err != nil {
			g.fail("LoadRec: " + err.Error())
			return false
		}
	}
	g.RecPointsLoaded++
	return true
}

// homedRec is a restore point a release read back for the host
// (homeRecs): block li's, under key at the store index n.
type homedRec struct {
	li, n       int
	key         string
	conv, state []float32
}

// homeRecs reads block li's snapshots back before they are freed, for the
// release's home: what the card gives up of the prefix cache's restore
// points goes to the host's, as its named pages do (homeNamed). A snapshot
// it cannot read is let go, as it would have been. Callers hold g.mu.
func (g *devTier) homeRecs(li int) {
	l := g.layers[li]
	if l == nil {
		return
	}
	for _, sn := range g.recSnaps[li] {
		h := homedRec{li: li, n: sn.n, key: sn.key, conv: make([]float32, l.recC), state: make([]float32, l.recS)}
		if l.recC > 0 && sn.c.Read(f32b(h.conv)) != nil || l.recS > 0 && sn.s.Read(f32b(h.state)) != nil {
			continue
		}
		g.homedRecs = append(g.homedRecs, h)
		g.RecPointsHomed++
	}
}

// dropRecSnaps frees restore points until n bytes fit, the oldest of the
// block keeping the most first, and reports whether they do: the prefix
// cache's points give way to a block's weights and a history, which a
// restore that misses one only reads from further back. None goes while
// snapRecs has copies queued into them. Callers hold g.mu.
func (g *devTier) dropRecSnaps(n uint64) bool {
	for !g.room(n) {
		if len(g.snapList) > 0 {
			return false
		}
		li, most := -1, 0
		for b, ss := range g.recSnaps {
			if len(ss) > most || len(ss) == most && most > 0 && b < li {
				li, most = b, len(ss)
			}
		}
		if li < 0 {
			return false
		}
		ss := g.recSnaps[li]
		sn := ss[0]
		g.recSnaps[li] = append(ss[:0], ss[1:]...)
		freeKV2(sn.c, sn.s)
		g.refund(sn.bytes)
		g.RecPointsDropped++
	}
	return true
}

// freeRecSnaps frees block li's snapshots. Callers hold g.mu.
func (g *devTier) freeRecSnaps(li int) {
	for _, sn := range g.recSnaps[li] {
		freeKV2(sn.c, sn.s)
		g.refund(sn.bytes)
	}
	delete(g.recSnaps, li)
}

// SnapRecs is snapRec for every block of lis, under one lock.
func (g *devTier) SnapRecs(lis []int32, n int, key string) bool { return g.snapRecs(0, lis, n, key) }

func (g *devTier) snapRecs(sid uint64, lis []int32, n int, key string) bool {
	sv := g.as(sid)
	if sv == nil {
		return false
	}
	defer sv.done()
	g = sv
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, li := range lis {
		if !g.snapRec(sid, int(li), n, key) {
			return g.flushSnaps(false)
		}
	}
	return g.flushSnaps(true)
}

// SnapRec, HasRec and LoadRec are the zero session's (nn.RecShareDevice).
func (g *devTier) SnapRec(li, n int, key string) bool { return g.recShareCall(0, li, n, key, 0) }
func (g *devTier) HasRec(li int, key string) bool     { return g.recShareCall(0, li, 0, key, 1) }
func (g *devTier) LoadRec(li int, key string) bool    { return g.recShareCall(0, li, 0, key, 2) }

// recShareCall runs op (0 snap at the store index n, 1 has, 2 load) for
// session sid.
func (g *devTier) recShareCall(sid uint64, li, n int, key string, op int) bool {
	sv := g.as(sid)
	if sv == nil {
		return false
	}
	defer sv.done()
	g = sv
	g.mu.Lock()
	defer g.mu.Unlock()
	switch op {
	case 0:
		return g.flushSnaps(g.snapRec(sid, li, n, key))
	case 1:
		return g.hasRec(li, key)
	}
	return g.loadRec(sid, li, key)
}
