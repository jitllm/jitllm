package gpu

import (
	"cmp"
	"fmt"
	"slices"
	"strings"

	"github.com/jitllm/jitllm/nn"
)

// Prefix sharing on the card: the engine's prefix cache (engine.SharedStore,
// kvCache) names a sealed page by every token up to its end, and two
// sequences whose prompts agree that far hold the same bytes. A layer's page
// the cache names (PublishKV) is held by every sequence that maps it
// (MapKV) through the sequences' own page tables -- the same id in each, a
// count of holders beside it -- so a warm prompt restores its prefix without a
// byte moving. Nothing else about the pool changes, and the kernels read a
// page wherever its id says.
//
//   - A named page is never written in place: a write into one copies that
//     page on the card first (cowPages), and the sequence's table takes the
//     copy.
//   - A sequence letting a named page go drops its hold (releaseID); the page
//     stays named, for the next prompt, until its room is wanted: then the
//     unheld named pages go first, least recently named or mapped first
//     (reclaimNamed), before the layer grows.
//     Where the unheld named pages took the free pages the pool was grown
//     ahead by (PrewarmKV), a restore mapping a page and a session leaving a
//     layer grow it back, where the card has the room (keepAhead): a pool
//     sized to its sequences' pages otherwise gave the cache none, and a
//     restore's copy of the page it ends in took the page the next prompt
//     restores from. The growth is there, between steps, and never in one,
//     which takes a free page or reclaims and allocates nothing.
//   - Eviction sends a sequence's view of a named page to host memory and drops its
//     hold; compaction gives the unheld named pages back first and leaves a
//     layer with held ones as it is.

// sharedIDs is a layer's named pages: holders per id, the id each name
// answers with, and when each id was last named or mapped (used, on the
// layer's own clock).
type sharedIDs struct {
	holds map[uint32]int
	byKey map[string]uint32
	used  map[uint32]uint64
	// page is each id's page in the sequences holding it: a name stands
	// for the positions up to its end, so every holder has it at one page.
	page  map[uint32]int
	clock uint64
	// order is reclaimNamed's scratch, kept so a reclaim allocates nothing.
	order []uint32
}

// touch marks id named or mapped now.
func (sh *sharedIDs) touch(id uint32) {
	sh.clock++
	sh.used[id] = sh.clock
}

// isNamed says id is a page the prefix cache names.
func (l *kvLayerPool) isNamed(id uint32) bool {
	_, ok := l.sh.holds[id]
	return ok
}

// releaseID drops one hold on id: a named page stays (unheld, until its room
// is wanted); any other is fenced as before.
func (l *kvLayerPool) releaseID(id uint32) {
	if id == 0 {
		return
	}
	if h, ok := l.sh.holds[id]; ok {
		if h > 0 {
			l.sh.holds[id] = h - 1
		}
		return
	}
	l.fenceID(id)
}

// forgetNamed takes id out of the names; it is the caller's to free.
func (l *kvLayerPool) forgetNamed(id uint32) {
	for k, v := range l.sh.byKey {
		if v == id {
			delete(l.sh.byKey, k)
		}
	}
	delete(l.sh.holds, id)
	delete(l.sh.used, id)
	delete(l.sh.page, id)
}

// reclaimNamed frees up to want unheld named pages (fenced, as a released
// page is), least recently named or mapped first: what a growth or an
// allocation needs before it pages anything out. It reports how many went.
//
// The order is the layer's own clock, not the map's: every layer of a prefix
// is named and mapped alike, so each gives back the same prefix's pages. In
// the map's order each layer gave back a different one, leaving prefixes no
// restore could map whole and layers whose free pages, and so their growths,
// differed run to run.
func (l *kvLayerPool) reclaimNamed(want int) int { return l.forgetIDs(l.reclaimOrder(want)) }

// reclaimOrder is the up to want unheld named pages reclaimNamed takes, in
// its order.
func (l *kvLayerPool) reclaimOrder(want int) []uint32 {
	if want <= 0 {
		return nil
	}
	o := l.sh.order[:0]
	for id, h := range l.sh.holds {
		if h == 0 {
			o = append(o, id)
		}
	}
	older := func(a, b uint32) int { return cmp.Compare(l.sh.used[a], l.sh.used[b]) }
	if want == 1 && len(o) > 1 {
		// An allocation's one page: a scan, not a sort.
		o[0] = slices.MinFunc(o, older)
	} else {
		slices.SortFunc(o, older)
	}
	o = o[:min(want, len(o))]
	l.sh.order = o
	return o
}

// forgetIDs frees the named pages o, fenced as a released page is, and
// reports how many went.
func (l *kvLayerPool) forgetIDs(o []uint32) int {
	for _, id := range o {
		l.forgetNamed(id)
		l.fenceID(id)
	}
	if len(o) > 0 {
		l.fence()
	}
	return len(o)
}

// reclaimNamed is l's, each page it takes read back and sent home first
// where the store its names fall under holds no copy of it (storeHomes):
// that store let its own copy go when the card took the page, so this one
// is the last. Callers hold g.mu, outside any submission.
func (g *devTier) reclaimNamed(kp *kvPool, l *kvLayerPool, want int) int {
	o := l.reclaimOrder(want)
	if len(o) > 0 && len(g.storeHomes) > 0 {
		g.homeReclaimed(kp, l, o)
	}
	return l.forgetIDs(o)
}

// reclaimedPage is a page reclaimNamed sends home: its index in the
// read-back rows, its page in the sequences, its home and its names there.
type reclaimedPage struct {
	id       uint32
	at, page int
	home     nn.StoreHome
	keys     []string
}

// homeReclaimed reads back the pages ids of layer l a store holds no copy
// of under one of their names and hands each to that store, under every
// such name. A page it cannot read is let go, as it was. Callers hold g.mu.
func (g *devTier) homeReclaimed(kp *kvPool, l *kvLayerPool, ids []uint32) {
	li := -1
	for k, x := range kp.layers {
		if x == l {
			li = k
			break
		}
	}
	if li < 0 || keyHist(li) != 0 {
		return
	}
	b := keyBlock(li)
	var need []uint32
	var pages []reclaimedPage
	for key, id := range l.sh.byKey {
		if !slices.Contains(ids, id) {
			continue
		}
		page := l.sh.page[id]
		h := g.storeHomeOf(key)
		if h == nil || h.HeldKV(b, page, key) {
			continue
		}
		i := slices.IndexFunc(pages, func(r reclaimedPage) bool { return r.id == id && r.home == h })
		if i < 0 {
			at := slices.Index(need, id)
			if at < 0 {
				at = len(need)
				need = append(need, id)
			}
			i = len(pages)
			pages = append(pages, reclaimedPage{id: id, at: at, page: page, home: h})
		}
		pages[i].keys = append(pages[i].keys, key)
	}
	if len(need) == 0 {
		return
	}
	k, v, err := g.namedRows(l, need)
	if err != nil {
		return
	}
	w := kp.p * l.geom.kvRow
	for _, r := range pages {
		r.home.HomeKV(b, r.page, r.keys, k[r.at*w:(r.at+1)*w], v[r.at*w:(r.at+1)*w])
	}
	g.KVPagesReclaimHomed += len(need)
}

// storeHomeOf is the home a name's prefix names, nil for none. Callers hold
// g.mu.
func (g *devTier) storeHomeOf(key string) nn.StoreHome {
	for prefix, h := range g.storeHomes {
		if strings.HasPrefix(key, prefix) {
			return h
		}
	}
	return nil
}

// HomeReclaimed is nn.KVReclaimDevice: a named page whose key starts with
// prefix goes home to h when the card reclaims it for room and h holds no
// copy of it.
func (g *devTier) HomeReclaimed(prefix string, h nn.StoreHome) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.storeHomes == nil {
		g.storeHomes = map[string]nn.StoreHome{}
	}
	g.storeHomes[prefix] = h
}

// unheldNamed counts the layer's named pages no sequence holds: the prefix
// cache's, room a sequence may take back.
func (l *kvLayerPool) unheldNamed() int {
	n := 0
	for _, h := range l.sh.holds {
		if h == 0 {
			n++
		}
	}
	return n
}

// keepNamed grows layer l to n free pages where the card has the room
// without reclaiming anything for it -- the grown pair and a scratch as large
// as every one built so far fit the budget, and a streaming device keeps its
// slot (prewarmKV's test) -- so the prefix cache keeps the unheld pages a
// growth would otherwise reclaim. It reports whether l has n free pages.
// Callers hold g.mu, outside any submission.
func (g *devTier) keepNamed(kp *kvPool, l *kvLayerPool, n int) bool {
	if len(l.free) >= n {
		return true
	}
	if l.unheldNamed() == 0 {
		return false
	}
	need := l.n + n - len(l.free)
	for _, want := range []int{max(need, 2*l.n), need} {
		if want > kp.maxPages(l) || !g.room(kp.pageBytes(l)*uint64(want)+g.scratch) ||
			!g.keepsSlot(kp.pageBytes(l)*uint64(want-l.n)) {
			continue
		}
		if g.growKVLayer(kp, l, want) == nil {
			return len(l.free) >= n
		}
	}
	return false
}

// keepAhead grows layer l back to the free pages PrewarmKV grew it ahead
// by, where the prefix cache's unheld pages took them (keepNamed). Callers
// hold g.mu, between steps.
func (g *devTier) keepAhead(kp *kvPool, l *kvLayerPool) {
	if g.kvAhead > 0 && kp != nil && kp.p > 0 {
		g.keepNamed(kp, l, (g.kvAhead+kp.p-1)/kp.p)
	}
}

// heldNamed says some named page of the layer is held by a sequence.
func (l *kvLayerPool) heldNamed() bool {
	for _, h := range l.sh.holds {
		if h > 0 {
			return true
		}
	}
	return false
}

// publishKV names sequence s's page j of layer li by key, held by s. A key
// already naming another page is left as it is. Callers hold g.mu.
func (g *devTier) publishKV(kp *kvPool, l *kvLayerPool, s seqID, j int, key string) bool {
	if j >= len(l.owned[s]) {
		return false
	}
	id := l.owned[s][j]
	if id == 0 || key == "" {
		return false
	}
	if _, ok := l.sh.byKey[key]; ok {
		return true
	}
	if l.sh.holds == nil {
		l.sh.holds, l.sh.byKey, l.sh.used = map[uint32]int{}, map[string]uint32{}, map[uint32]uint64{}
	}
	if _, ok := l.sh.holds[id]; !ok {
		l.sh.holds[id] = 1 // s holds it
	}
	if l.sh.page == nil {
		l.sh.page = map[uint32]int{}
	}
	l.sh.page[id] = j
	l.sh.byKey[key] = id
	l.sh.touch(id)
	return true
}

// mapKV puts the page key names into sequence s's page j of layer l, held by
// s: the sequence's run is extended to j and an id it held there before is
// let go. False when no page answers to key. Callers hold g.mu.
func (g *devTier) mapKV(kp *kvPool, l *kvLayerPool, s seqID, j int, key string) (bool, error) {
	id, ok := l.sh.byKey[key]
	if !ok {
		return false, nil
	}
	if err := g.ensureRange(kp, s, j+1); err != nil {
		return false, err
	}
	for len(l.owned[s]) <= j {
		l.owned[s] = append(l.owned[s], 0)
	}
	if old := l.owned[s][j]; old != id {
		l.releaseID(old)
		l.sh.holds[id]++
		l.owned[s][j] = id
	}
	l.sh.touch(id)
	g.tabPend = append(g.tabPend, tabWrite{l.tab, kp.ranges[s].off + j, l.owned[s][j : j+1]})
	g.KVPagesMapped++
	return true, nil
}

// cowPages gives sequence s a page of its own for every named page of l it
// is about to write, positions [start, end): the page copied on the card,
// the sequence's table pointing at the copy, its hold on the named one
// dropped. Callers hold g.mu, outside any submission.
func (g *devTier) cowPages(sid uint64, kp *kvPool, l *kvLayerPool, s seqID, start, end int) error {
	if len(l.sh.holds) == 0 || start < 0 || g.KVCowFault {
		return nil
	}
	P := kp.p
	ids := l.owned[s]
	for j := start / P; j < len(ids) && j*P < end; j++ {
		id := ids[j]
		if id == 0 || !l.isNamed(id) {
			continue
		}
		// A page wholly past start holds nothing the sequence keeps: a fresh
		// one, not a copy.
		fresh := j*P >= start
		// The copy's page is made as any page a call takes (allocPages).
		if err := g.freePages(sid, kp, l, 1); err != nil {
			return err
		}
		nid := l.free[len(l.free)-1]
		l.free = l.free[:len(l.free)-1]
		kw, vw := l.geom.kWords(P), l.geom.vWords(P)
		if !fresh {
			if err := g.dev.Copy(l.k, int(nid)*kw*4, l.k, int(id)*kw*4, kw*4); err != nil {
				return err
			}
			if vw > 0 {
				if err := g.dev.Copy(l.v, int(nid)*vw*4, l.v, int(id)*vw*4, vw*4); err != nil {
					return err
				}
			}
			g.KVPagesCopied++
		}
		l.releaseID(id)
		ids[j] = nid
		g.tabPend = append(g.tabPend, tabWrite{l.tab, kp.ranges[s].off + j, ids[j : j+1]})
	}
	return nil
}

// PublishKV is publishKV for the zero session (nn.KVShareDevice).
func (g *devTier) PublishKV(li, page int, key string) bool { return g.publishKVs(0, li, page, key) }

// MapKV is mapKV for the zero session (nn.KVShareDevice).
func (g *devTier) MapKV(li, page int, key string, end int) bool {
	return g.mapKVs(0, li, page, key, end)
}

// SharePage is the zero session's page of block li (nn.KVShareDevice).
func (g *devTier) SharePage(li int) int { return g.kvPageOf(0, li) }

// kvPageOf is the positions a page of block li's pool holds for session sid,
// 0 where its pages are not named.
func (g *devTier) kvPageOf(sid uint64, li int) int {
	sv := g.as(sid)
	if sv == nil {
		return 0
	}
	defer sv.done()
	g = sv
	g.mu.Lock()
	defer g.mu.Unlock()
	if kp, l := g.sharedLayer(li); l != nil {
		return kp.p
	}
	return 0
}

// PublishKVs is publishKV for the zero session over many names.
func (g *devTier) PublishKVs(lis, pages []int32, keys []string) bool {
	return g.publishKVsBatch(0, lis, pages, keys)
}

// publishKVsBatch names session sid's pages, name i block lis[i]'s page
// pages[i] by keys[i], under one lock: a prompt's names in one call.
func (g *devTier) publishKVsBatch(sid uint64, lis, pages []int32, keys []string) bool {
	sv := g.as(sid)
	if sv == nil {
		return false
	}
	defer sv.done()
	g = sv
	g.mu.Lock()
	defer g.mu.Unlock()
	ok := true
	var refused []unnamedPage
	for i := range lis {
		kp, l := g.sharedLayer(int(lis[i]))
		if l == nil || !g.publishKV(kp, l, seqID{sid, 0}, int(pages[i]), keys[i]) {
			ok = false
			if l == nil {
				continue
			}
			li, j := int(lis[i]), int(pages[i])
			at := slices.IndexFunc(refused, func(u unnamedPage) bool { return u.li == li && u.page == j })
			if at < 0 {
				at = len(refused)
				refused = append(refused, unnamedPage{li: li, page: j, kp: kp, l: l})
			}
			refused[at].keys = append(refused[at].keys, keys[i])
		}
	}
	for _, u := range refused {
		g.homeUnnamed(sid, u.kp, u.l, u.li, u.page, u.keys)
	}
	return ok
}

// unnamedPage is a page of block li the card could not name, by the names
// it was offered.
type unnamedPage struct {
	li, page int
	kp       *kvPool
	l        *kvLayerPool
	keys     []string
}

// homeUnnamed sends session sid's page j of block li home under keys where
// the card cannot name it: room took the page to host memory (kvevict.go)
// before the prompt that wrote it named it, and the store the keys fall
// under holds no copy of it. Callers hold g.mu, outside any submission.
func (g *devTier) homeUnnamed(sid uint64, kp *kvPool, l *kvLayerPool, li, j int, keys []string) {
	s := seqID{sid, 0}
	if keyHist(li) != 0 || j >= len(l.owned[s]) || l.owned[s][j] != 0 || j >= len(l.home[s]) || l.home[s][j] == nil {
		return
	}
	b := keyBlock(li)
	h := g.storeHomeOf(keys[0])
	if h == nil {
		return
	}
	keys = slices.DeleteFunc(keys, func(key string) bool { return g.storeHomeOf(key) != h || h.HeldKV(b, j, key) })
	if len(keys) == 0 {
		return
	}
	n := kp.p * l.geom.kvRow
	k, v := make([]float32, n), make([]float32, n)
	if err := g.pagedMigrateFrom(sid, li, 0, j*kp.p, k, v, (j+1)*kp.p, false, false); err != nil {
		return
	}
	g.KVPositionsMigrated -= kp.p
	h.HomeKV(b, j, keys, k, v)
	g.KVPagesReclaimHomed++
}

// sharedLayer is block li's pool at the type this view's session holds it
// as, when its pages can be named: paged. A name is of one type's pages,
// so a prefix is held once per device per type. Callers hold g.mu.
func (g *devTier) sharedLayer(li int) (*kvPool, *kvLayerPool) {
	kp := g.kvp
	if kp == nil {
		return nil, nil
	}
	l := kp.layers[g.viewKey(li)]
	if l == nil {
		return nil, nil
	}
	return kp, l
}

// publishKVs names session sid's page of block li by key.
func (g *devTier) publishKVs(sid uint64, li, page int, key string) bool {
	sv := g.as(sid)
	if sv == nil {
		return false
	}
	defer sv.done()
	g = sv
	g.mu.Lock()
	defer g.mu.Unlock()
	kp, l := g.sharedLayer(li)
	if l == nil {
		return false
	}
	if !g.publishKV(kp, l, seqID{sid, 0}, page, key) {
		g.homeUnnamed(sid, kp, l, li, page, []string{key})
		return false
	}
	return true
}

// mapKVs puts the page key names into session sid's page of block li, the
// sequence then written to end at least.
func (g *devTier) mapKVs(sid uint64, li, page int, key string, end int) bool {
	sv := g.as(sid)
	if sv == nil {
		return false
	}
	defer sv.done()
	g = sv
	g.mu.Lock()
	defer g.mu.Unlock()
	kp, l := g.sharedLayer(li)
	if l == nil {
		return false
	}
	s := seqID{sid, 0}
	ok, err := g.mapKV(kp, l, s, page, key)
	if err != nil {
		g.fail(fmt.Sprintf("MapKV: block %d: %v", li, err))
		return false
	}
	if ok {
		if kp.written == nil {
			kp.written = map[seqID]int{}
		}
		kp.written[s] = max(kp.written[s], end)
		g.keepAhead(kp, l)
	}
	return ok
}

// namesPages reports that a layer's pool names a page for the prefix cache.
func (g *devTier) namesPages() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed || g.kvp == nil {
		return false
	}
	for _, l := range g.kvp.layers {
		if l != nil && len(l.sh.holds) > 0 {
			return true
		}
	}
	return false
}

// homedPage is a named page a release read back for the host (homeNamed):
// block li's page by its name there, keys and values as rows.
type homedPage struct {
	li, page int
	key      string
	k, v     []float32
}

// homeNamed reads layer l of block li's named pages back as rows before the
// layer is freed, each under every name it answers to, for the release's
// home (leaveLayers): what the card gives up of the prefix cache goes to
// the host's. A page the home holds under every name already
// (nn.HomeHolder) is handed over with no rows and not read. Pages it
// cannot read are let go, as they would have been. Callers hold g.mu.
func (g *devTier) homeNamed(li int, l *kvLayerPool) {
	ids := make([]uint32, 0, len(l.sh.holds))
	for id := range l.sh.holds {
		ids = append(ids, id)
	}
	if hh, ok := g.home.(nn.HomeHolder); ok && len(ids) > 0 {
		held := make(map[uint32]bool, len(ids))
		for _, id := range ids {
			held[id] = true
		}
		for key, id := range l.sh.byKey {
			if held[id] && !hh.HoldsKV(li, l.sh.page[id], key) {
				held[id] = false
			}
		}
		for key, id := range l.sh.byKey {
			if held[id] {
				g.homed = append(g.homed, homedPage{li: li, page: l.sh.page[id], key: key})
			}
		}
		n := len(ids)
		ids = slices.DeleteFunc(ids, func(id uint32) bool { return held[id] })
		g.KVPagesHomeHeld += n - len(ids)
	}
	if len(ids) == 0 {
		return
	}
	k, v, err := g.namedRows(l, ids)
	if err != nil {
		return
	}
	w := g.kvp.p * l.geom.kvRow
	at := make(map[uint32]int, len(ids))
	for i, id := range ids {
		at[id] = i
	}
	for key, id := range l.sh.byKey {
		i, ok := at[id]
		if !ok {
			continue
		}
		g.homed = append(g.homed, homedPage{li, l.sh.page[id], key, k[i*w : (i+1)*w], v[i*w : (i+1)*w]})
	}
	g.KVPagesHomed += len(ids)
}

// sendHome hands what the release read back to home and forgets it.
// Callers hold g.mu.
func (g *devTier) sendHome(home nn.Homer) {
	for i, h := range g.homed {
		home.HomeKV(h.li, h.page, h.key, h.k, h.v)
		g.homed[i] = homedPage{}
	}
	g.homed = g.homed[:0]
	for i, h := range g.homedRecs {
		home.HomeRec(h.li, h.n, h.key, h.conv, h.state)
		g.homedRecs[i] = homedRec{}
	}
	g.homedRecs = g.homedRecs[:0]
}

// uploadKV writes session sid's page j of block li from the rows k and v
// ([P][kvRow] floats, keys then values) and names it key here, held by the
// session as a mapped page is (mapKV): a page of the prefix cache the host
// held while the block was away. The pages below j are the session's
// already, and the sequence is then written to end at least.
func (g *devTier) uploadKV(sid uint64, li, j int, key string, k, v []float32, end int) bool {
	sv := g.as(sid)
	if sv == nil {
		return false
	}
	defer sv.done()
	g = sv
	g.mu.Lock()
	defer g.mu.Unlock()
	kp, l := g.sharedLayer(li)
	s := seqID{sid, 0}
	if l == nil || len(l.owned[s]) != j || key == "" {
		return false
	}
	P := kp.p
	w := kp.written[s]
	if err := g.pagedMigrateFrom(sid, li, 0, j*P, k, v, (j+1)*P, true, true); err != nil {
		g.fail(fmt.Sprintf("UploadKV: block %d: %v", li, err))
		return false
	}
	kp.written[s] = max(w, end)
	if !g.publishKV(kp, l, s, j, key) {
		return false
	}
	g.KVPagesUploaded++
	g.keepAhead(kp, l)
	return true
}
