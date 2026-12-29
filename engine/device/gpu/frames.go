package gpu

import (
	"cmp"
	"fmt"
	"slices"
	"sync"
	"time"
	"unsafe"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/nn"
)

// cardFrames is a card's frames over the files of the blocks placed on it:
// the card reads a block's page from the file into memory of its own --
// page-locked where its backend pins host memory -- uploads it, and drops
// the page once nothing on the card reads it there again.
type cardFrames struct {
	by map[*jlm.File]*jlm.Frames
	// stage is each frames' staging (stagePages of its largest page), capped
	// the page budget the last plan of its file carried, and held what it
	// keeps beyond its staging: the banks of the blocks this card streams,
	// within cap (sizeFrames).
	stage, capped, held map[*jlm.File]uint64
	// whole says held is every streamed bank, uncapped (warmStreams).
	whole map[*jlm.File]bool
	// locks is the host's frames this card has page-locked, by frames
	// (hostlock.go).
	locks map[*jlm.Frames]*hostLocker
}

// stagePages is how many of a file's largest pages a card's frames keep
// between uses: the block being uploaded and the next one read beside it.
// More is a host cache the card does not read from (its blocks are on the
// card); fewer serialises every read behind an upload.
const stagePages = 2

// framesOf is this card's frames over f, made the first time a block of f
// is offered: dense entries are read when a block asks for them, never the
// region whole, and a frame given back drops whatever the card keyed on its
// address.
func (g *devTier) framesOf(f *jlm.File) (*jlm.Frames, error) {
	if f == nil {
		return nil, nil
	}
	g.framesMu.Lock()
	defer g.framesMu.Unlock()
	if fr := g.frames.by[f]; fr != nil {
		return fr, nil
	}
	opts := []jlm.FramesOption{jlm.DenseOnDemand(), jlm.At(jlm.Location{Device: g.dev.Name()})}
	if hp, ok := g.dev.(backend.HostPinner); ok && !g.StreamNoPin && !g.StreamPageableFrames {
		opts = append(opts, jlm.WithFrameMemory(pinnedFrames{hp, &g.pinnedFr}))
	}
	fr, err := jlm.NewFrames(f, opts...)
	if err != nil {
		return nil, fmt.Errorf("gpu: %s: frames over %s: %w", g.dev.Name(), f.Path, err)
	}
	var big uint64
	for p := 0; p < f.NPages(); p++ {
		_, n := f.PageBounds(p)
		big = max(big, n)
	}
	fr.SetBudget(stagePages * big)
	if g.frames.stage == nil {
		g.frames.stage, g.frames.capped, g.frames.held = map[*jlm.File]uint64{}, map[*jlm.File]uint64{}, map[*jlm.File]uint64{}
		g.frames.whole = map[*jlm.File]bool{}
	}
	g.frames.stage[f] = stagePages * big
	fr.OnRecycle(func(p unsafe.Pointer, n uintptr) {
		lo := uintptr(p)
		g.forget(lo, lo+n)
	})
	if g.frames.by == nil {
		g.frames.by = map[*jlm.File]*jlm.Frames{}
	}
	g.frames.by[f] = fr
	return fr, nil
}

// offerFrames is the frames the card reads offered block li into, and w
// bound at them, claimed and unread (nn.LayerWeights.Bind), so admission
// reads shapes and lengths and nothing is read until the card admits. The
// frame is pinned until the caller releases the lease: nothing else read
// into the frames evicts it between the claim and the upload. nil frames
// for weights from no file (a caller that binds its own).
func (g *devTier) offerFrames(li int, p *nn.LayerPlan, w *nn.LayerWeights) (*jlm.Frames, jlm.Lease, error) {
	if w == nil || p.File == nil {
		return nil, jlm.Lease{}, nil
	}
	fr, err := g.framesOf(p.File)
	if err == nil {
		g.framesMu.Lock()
		g.frames.capped[p.File] = p.FrameBudget
		g.framesMu.Unlock()
		if p.HostFrames != nil && fr.Source() != p.HostFrames {
			err = fr.SetSource(p.HostFrames)
		}
	}
	if err != nil || w.Bind == nil {
		return fr, jlm.Lease{}, err
	}
	if err := w.Bind(w, fr); err != nil {
		return fr, jlm.Lease{}, err
	}
	l, err := fr.Hold(p.File.PageOf(li), nil)
	return fr, l, err
}

// SetFrameBudget is nn.FrameBudgeter: every card's frames over f capped at
// bytes from here, and re-sized to it.
func (g *GPU) SetFrameBudget(f *jlm.File, bytes uint64) {
	for _, d := range g.devs {
		d.framesMu.Lock()
		_, has := d.frames.by[f]
		if has {
			d.frames.capped[f] = bytes
		}
		d.framesMu.Unlock()
		if has {
			d.sizeFrames(f)
		}
	}
}

// ownWeight is w read into this card's frames over f, where w is a dense
// entry of f -- the head, a table, a stream's tensor -- from the file into
// the card's own staging rather than from another device's memory; release
// lets the staging go once the upload has copied it. w itself, with a
// release that does nothing, for a weight that is no dense entry of f.
func (g *devTier) ownWeight(f *jlm.File, w nn.Weight) (nn.Weight, func(), error) {
	if f == nil || w.Entry == nil || !f.InDense(w.Entry) {
		return w, func() {}, nil
	}
	fr, err := g.framesOf(f)
	if err != nil {
		return w, func() {}, err
	}
	qs, d, sc := fr.Span(w.Entry)
	if len(qs) == 0 {
		return w, func() {}, fmt.Errorf("reading the entry into the card's frames failed")
	}
	w.Data = qs
	if w.Packed != nil {
		p := *w.Packed
		p.QS, p.D, p.SC = qs, d, sc
		w.Packed = &p
	}
	e := w.Entry
	return w, func() { fr.DropDense(e) }, nil
}

// FramesOf is nn.FramesHolder: the named card's frames over f, nil for a
// card it does not have or that has paged nothing of f.
func (g *GPU) FramesOf(dev string, f *jlm.File) *jlm.Frames {
	d, err := g.device(dev)
	if err != nil {
		return nil
	}
	d.framesMu.Lock()
	defer d.framesMu.Unlock()
	return d.frames.by[f]
}

// sizeFrames sizes this card's frames over f to their staging and the banks
// of the blocks it streams or has streamed -- a streamed block's experts are
// read every token, and frames that keep them are what keeps that read off
// the disk -- capped at the plan's page budget. Frames with a source
// (jlm.Frames.SetSource) whose banks all stream out of the host's frames
// keep their staging alone: the host holds the banks, once, within its own
// budget. A bank streamed out of the card's own frames is held there
// whatever their source: a source such as the page cache's view keeps a
// page by its own policy, and a miss copied out of it every token is a copy
// the frames that keep the bank do not make. Frames that hold every bank
// they stream keep the expert pages they read (jlm.Frames.KeepExperts):
// the host holds no second copy of them.
func (g *devTier) sizeFrames(f *jlm.File) {
	if f == nil {
		return
	}
	fr, keep, b := g.frameBudget(f, g.banksStreamed(f))
	if fr == nil {
		return
	}
	fr.KeepExperts(keep)
	fr.SetBudget(b)
}

// banksStreamed is streamedBanks for a caller not holding g.mu.
func (g *devTier) banksStreamed(f *jlm.File) uint64 {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.streamedBanks(f)
}

// frameBudget is sizeFrames' budget b for f's frames fr, nil when the card
// has none, with need bytes of banks streamed: keep says the frames keep
// their experts.
func (g *devTier) frameBudget(f *jlm.File, need uint64) (fr *jlm.Frames, keep bool, b uint64) {
	g.framesMu.Lock()
	defer g.framesMu.Unlock()
	g.lockFault("frames")
	fr = g.frames.by[f]
	if fr == nil {
		return nil, false, 0
	}
	if src := fr.Source(); src != nil && src.CacheView() != src && need == 0 {
		g.frames.held[f], g.frames.whole[f] = 0, false
		return fr, false, g.frames.stage[f]
	}
	// A bank no block streams now keeps its frames while the cap allows: the
	// next instance to stream it would read it from the disk again.
	held := max(need, g.frames.held[f])
	if c := g.frames.capped[f]; c > 0 && held > c {
		held = c
	}
	g.frames.held[f] = held
	whole := held >= need
	g.frames.whole[f] = whole
	return fr, whole && need > 0, g.frames.stage[f] + held
}

// warmBanks is every streamed bank warmStreams may warm, for a caller not
// holding g.mu.
func (g *devTier) warmBanks() []warmBank {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.lockFault("warm")
	var ws []warmBank
	for _, l := range g.layers {
		if l == nil || l.stream == nil {
			continue
		}
		if st := l.stream; st.pre != nil && st.fr != nil && st.nExpert > 0 {
			w := warmBank{pre: st.pre, fr: st.fr, n: st.nExpert}
			if st.host {
				w.src, w.first = st.fr, st.fr.File().FirstExpertPage(st.li)
			}
			ws = append(ws, w)
		}
	}
	return ws
}

// wholeBanks keeps at the front of ws the n banks whose frames hold their
// file whole, or that read from the host's frames, for a caller not holding
// g.framesMu; fromCache says every one reads through the host's cache.
func (g *devTier) wholeBanks(ws []warmBank) (n int, fromCache bool) {
	g.framesMu.Lock()
	defer g.framesMu.Unlock()
	fromCache = true
	for _, w := range ws {
		if g.frames.whole[w.fr.File()] || w.src != nil && w.first >= 0 {
			ws[n] = w
			n++
			if src := w.fr.Source(); w.src != nil || src == nil || src.CacheView() != src {
				fromCache = false
			}
		}
	}
	return n, fromCache
}

// warmStreams reads every expert of every block this card streams into its
// frames, where they hold every streamed bank (sizeFrames), or into the
// host's frames a block streams out of (streamBank.host), while the host's
// budget has room for them (jlm.Frames.Admit): a block's experts are read on first
// selection otherwise, from the disk inside a token -- a prompt's first
// tokens and every expert decode meets first. It reads behind the caller,
// so placement does not wait for the banks: a demanded read of a page it is
// reading joins it (jlm.Frames.EnsurePage). The read is the fill's own
// (streamBank.pre), warmChunk experts at a time, and a page already there
// costs a check. A warm under way stops first.
func (g *devTier) warmStreams(placing bool) {
	g.stopWarm()
	ws := g.warmBanks()
	n, fromCache := g.wholeBanks(ws)
	if n == 0 {
		return
	}
	g.warmStop.Store(false)
	g.warmWG.Add(1)
	// Frames that keep the banks and copy them out of the process's cache
	// (sizeFrames) are filled before the placement ends, as the host's
	// frames the instance reads at its load are: a prompt's misses would
	// otherwise be the demand that holds the warm back, and each a copy
	// out of the cache.
	if placing && fromCache {
		g.warm(ws[:n])
		return
	}
	go g.warm(ws[:n])
}

// warmBank is one streamed bank warmStreams reads in: through the fill's
// read into fr, or, for a block streaming out of the host's frames src, its
// n expert pages from first on into src.
type warmBank struct {
	pre   func([]uint32, *jlm.Frames) error
	fr    *jlm.Frames
	n     int
	src   *jlm.Frames
	first int
}

// warmChunk is how many of a bank's experts one warming read asks for: a
// stop, and a fill's read, wait for one chunk at most.
const warmChunk = 4

// warm is warmStreams' reader. It takes none of the card's locks, so a
// release holding them can wait for it (stopWarm), and it starts no read
// while a fill is reading (devShared.demanding): a guess never queues in
// front of a demanded read for the disk. A failed read is left to the fill
// that demands the page.
func (g *devTier) warm(ws []warmBank) {
	defer g.warmWG.Done()
	var ids [warmChunk]uint32
	for _, w := range ws {
		for lo := 0; lo < w.n; lo += warmChunk {
			for g.demanding.Load() > 0 && !g.warmStop.Load() {
				time.Sleep(warmYield)
			}
			if g.warmStop.Load() {
				return
			}
			hi := min(lo+warmChunk, w.n)
			if w.src != nil {
				if !admitPages(w.src, w.first+lo, w.first+hi) {
					return
				}
				g.warmed.Add(int64(hi - lo))
				continue
			}
			for e := lo; e < hi; e++ {
				ids[e-lo] = uint32(e)
			}
			if w.pre(ids[:hi-lo], w.fr) != nil {
				return
			}
			g.warmed.Add(int64(hi - lo))
		}
	}
}

// admitPages reads pages [lo, hi) into src while src has room for them
// without evicting anything, and reports whether every one is there: the
// host's spare room filled, nothing it holds given up.
func admitPages(src *jlm.Frames, lo, hi int) bool {
	for p := lo; p < hi; p++ {
		if ok, err := src.Admit(p); !ok || err != nil {
			return false
		}
	}
	return true
}

// warmYield is how long the warm read waits before looking again for a
// fill's read to end.
const warmYield = 200 * time.Microsecond

// stopWarm ends a warm under way and waits for its read in flight, so the
// banks and frames it reads into can go.
func (g *devTier) stopWarm() {
	g.warmStop.Store(true)
	g.warmWG.Wait()
}

// framesHeld is what this card's frames keep of the host's memory beyond
// their staging (sizeFrames): host memory the card spends, which
// HostReserved reports so the CPU device's frames give it up.
func (g *devTier) framesHeld() uint64 {
	g.framesMu.Lock()
	defer g.framesMu.Unlock()
	var n uint64
	for _, h := range g.frames.held {
		n += h
	}
	// The spare page-locked buffers are what the next frames over the model
	// take up as they read (closeFrames): held again, not on top.
	return max(n, g.pinnedFr.spareBytes())
}

// closeFrames closes every frames this card holds: the model whose blocks
// they paged is gone from the card. Not under g.mu: closing tells the card
// of every frame it gives back (forget).
func (g *devTier) closeFrames() {
	g.stopWarm()
	g.framesMu.Lock()
	by, locks := g.frames.by, g.frames.locks
	g.frames = cardFrames{}
	g.framesMu.Unlock()
	for _, h := range locks {
		h.stop()
	}
	// The model's next instance on the card reads the same pages: their
	// page-locked buffers stay for it (pinnedSet.park).
	g.pinnedFr.park(true)
	for _, fr := range by {
		fr.Close()
	}
	g.pinnedFr.park(false)
}

// trimFrames hands back the free frames of every frames this card holds, as
// the host's frames do once a range is offered (jlm.Frames.TrimFree): a
// burst of offers or a move reuses them block to block, and once it ends
// nothing takes them, so a placement keeps no memory past what it placed.
func (g *devTier) trimFrames() {
	g.framesMu.Lock()
	frs := make([]*jlm.Frames, 0, len(g.frames.by))
	for _, fr := range g.frames.by {
		frs = append(frs, fr)
	}
	g.framesMu.Unlock()
	for _, fr := range frs {
		fr.TrimFree()
	}
}

// releasePinned unlocks the page-locked buffers closed frames left spare.
func (g *devTier) releasePinned() {
	if hp, ok := g.dev.(backend.HostPinner); ok {
		g.pinnedFr.release(hp)
	}
}

// pinnedFrames is a card's page-locked host memory as a frames' memory
// (jlm.FrameMemory): a transfer out of it needs no bounce through a staging
// copy. set records each buffer, so a sheet's bytes can be told to be in one.
type pinnedFrames struct {
	hp  backend.HostPinner
	set *pinnedSet
}

// Map takes a buffer a closed frames gave back where one of n bytes is kept
// (pinnedSet.park): locking pages costs the driver about as long as reading
// them from the disk, and it runs where the card's launches wait.
func (p pinnedFrames) Map(n int) ([]byte, error) {
	if b := p.set.reuse(n); b != nil {
		return b, nil
	}
	b, err := p.hp.PinHost(n)
	if err == nil {
		p.set.add(b)
	}
	return b, err
}

func (p pinnedFrames) Unmap(b []byte) {
	p.set.drop(b)
	if !p.set.keep(b) {
		p.hp.UnpinHost(b)
	}
}

// pinnedSet is the page-locked buffers a card's frames hold, by address, in
// order, and spare those frames closed while parking gave back, by size,
// still locked for the next frames over the model (closeFrames). The frames
// map and give back buffers on whichever goroutine paged, so it has a lock
// of its own.
type pinnedSet struct {
	mu      sync.Mutex
	buf     [][2]uintptr
	parking bool
	spare   map[int][][]byte
}

// park keeps what the frames give back while on is set.
func (s *pinnedSet) park(on bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.parking = on
}

// keep holds b spare while parking, and reports whether it did.
func (s *pinnedSet) keep(b []byte) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.parking || len(b) == 0 {
		return false
	}
	if s.spare == nil {
		s.spare = map[int][][]byte{}
	}
	s.spare[len(b)] = append(s.spare[len(b)], b)
	return true
}

// reuse is a spare buffer of n bytes, held again, or nil.
func (s *pinnedSet) reuse(n int) []byte {
	s.mu.Lock()
	l := s.spare[n]
	if len(l) == 0 {
		s.mu.Unlock()
		return nil
	}
	b := l[len(l)-1]
	l[len(l)-1] = nil
	s.spare[n] = l[:len(l)-1]
	s.mu.Unlock()
	s.add(b)
	return b
}

// spareBytes is what the spare buffers hold.
func (s *pinnedSet) spareBytes() uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	var n uint64
	for size, l := range s.spare {
		n += uint64(size) * uint64(len(l))
	}
	return n
}

// release unlocks every spare buffer: the card closes, or another model
// takes it.
func (s *pinnedSet) release(hp backend.HostPinner) {
	s.mu.Lock()
	spare := s.spare
	s.spare = nil
	s.mu.Unlock()
	for _, l := range spare {
		for _, b := range l {
			hp.UnpinHost(b)
		}
	}
}

func (s *pinnedSet) add(b []byte) {
	if len(b) == 0 {
		return
	}
	lo := uintptr(unsafe.Pointer(unsafe.SliceData(b)))
	s.mu.Lock()
	defer s.mu.Unlock()
	i, _ := slices.BinarySearchFunc(s.buf, lo, func(r [2]uintptr, p uintptr) int { return cmp.Compare(r[0], p) })
	s.buf = slices.Insert(s.buf, i, [2]uintptr{lo, lo + uintptr(len(b))})
}

func (s *pinnedSet) drop(b []byte) {
	if len(b) == 0 {
		return
	}
	lo := uintptr(unsafe.Pointer(unsafe.SliceData(b)))
	s.mu.Lock()
	defer s.mu.Unlock()
	if i, ok := slices.BinarySearchFunc(s.buf, lo, func(r [2]uintptr, p uintptr) int { return cmp.Compare(r[0], p) }); ok {
		s.buf = slices.Delete(s.buf, i, i+1)
	}
}

// some reports whether any buffer is held: the card's frames are page-locked.
func (s *pinnedSet) some() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.buf) > 0
}

// holds reports whether p lies wholly inside one of the buffers.
func (s *pinnedSet) holds(p []byte) bool {
	if len(p) == 0 {
		return false
	}
	lo := uintptr(unsafe.Pointer(unsafe.SliceData(p)))
	s.mu.Lock()
	defer s.mu.Unlock()
	i, ok := slices.BinarySearchFunc(s.buf, lo, func(r [2]uintptr, p uintptr) int { return cmp.Compare(r[0], p) })
	if !ok {
		i--
	}
	return i >= 0 && lo+uintptr(len(p)) <= s.buf[i][1]
}

// HostSourcedPages is the part of HostSourced's copied figure that came
// through a page: one page belongs to one block and so to one card, so every
// card's page copies together are the model's pages at most.
func (g *GPU) HostSourcedPages() int64 {
	var n int64
	for _, d := range g.devs {
		n += d.sourcedPages()
	}
	return n
}

// sourcedPages is HostSourcedPages on d, for a caller not holding
// d.framesMu.
func (d *devTier) sourcedPages() (n int64) {
	d.framesMu.Lock()
	defer d.framesMu.Unlock()
	for _, fr := range d.frames.by {
		n += fr.SourcedPages()
	}
	return n
}

// HostLent is the bytes the cards sent straight from the host's frames,
// copied into none of theirs (jlm.Frames.LendFromSource), and copied the
// expert pages' bytes they copied from them into their own first.
func (g *GPU) HostLent() (lent, copied int64) {
	for _, d := range g.devs {
		d.framesMu.Lock()
		for _, fr := range d.frames.by {
			lent += fr.Lent()
			copied += fr.ExpertsSourced()
		}
		d.framesMu.Unlock()
	}
	return lent, copied
}

// HostSourced is the bytes the cards' frames copied from the host's frames
// rather than read from the file (jlm.Frames.SetSource), and the bytes the
// host's frames took in from pages the cards read.
func (g *GPU) HostSourced() (copied, handed int64) {
	var srcs [8]*jlm.Frames
	seen := srcs[:0]
	for _, d := range g.devs {
		var c, h int64
		c, h, seen = d.sourced(seen)
		copied, handed = copied+c, handed+h
	}
	return copied, handed
}

// sourced is HostSourced on d, the host's frames in seen counted already,
// for a caller not holding d.framesMu.
func (d *devTier) sourced(seen []*jlm.Frames) (copied, handed int64, _ []*jlm.Frames) {
	d.framesMu.Lock()
	defer d.framesMu.Unlock()
	for _, fr := range d.frames.by {
		copied += fr.Sourced()
		if s := fr.Source(); s != nil && !slices.Contains(seen, s) {
			seen = append(seen, s)
			handed += s.Adopted()
		}
	}
	return copied, handed, seen
}
