package gpu

import (
	"sync"
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/format/layout"
)

// A page a card takes in -- a block's weight tensor, an expert page, a paged
// block's slot -- comes from the fastest of its holders: the host's frame, or
// another card of the tier holding it resident, copied card to card
// (backend.PeerCopier). A resident page is the container's planes as they
// stood in the file, so the copy writes the bytes the host upload would have.
// Each link's rate is measured once, at a placement (knowLinks); a step only
// reads the table, and a link it does not know is no source.

// FromHost is the host's ordinal in a link (LinkRates).
const FromHost = -1

// LinkRates states the rate of the link from device from (an ordinal of the
// tier, FromHost the host) to device to, in bytes a second. Above zero the
// rate is taken as stated and the link is not measured; zero leaves it
// measured.
type LinkRates func(from, to int) float64

// WithLinkRates states the links' rates (LinkRates) in place of the ones the
// tier measures.
func WithLinkRates(f LinkRates) Option { return func(o *openOpts) { o.links = f } }

// linkProbe is the copy a link is timed over, and linkReps how many times:
// the fastest is the rate.
const (
	linkProbe = 16 << 20
	linkReps  = 3
)

// linkTable is every link's rate, by (from, to) ordinal. A measured link
// that failed is held at zero, so it is not measured again.
type linkTable struct {
	stated LinkRates
	mu     sync.Mutex
	rate   map[[2]int]float64
	// probe serialises the measurements: two at once share the links.
	probe sync.Mutex
}

func newLinkTable(f LinkRates) *linkTable {
	return &linkTable{stated: f, rate: map[[2]int]float64{}}
}

// of is the rate of the link from -> to, zero for one not known.
func (lt *linkTable) of(from, to int) float64 {
	if lt == nil {
		return 0
	}
	if lt.stated != nil {
		if v := lt.stated(from, to); v > 0 {
			return v
		}
	}
	lt.mu.Lock()
	defer lt.mu.Unlock()
	return lt.rate[[2]int{from, to}]
}

// known reports that the link from -> to is stated or was measured.
func (lt *linkTable) known(from, to int) bool {
	if lt.stated != nil && lt.stated(from, to) > 0 {
		return true
	}
	lt.mu.Lock()
	defer lt.mu.Unlock()
	_, ok := lt.rate[[2]int{from, to}]
	return ok
}

func (lt *linkTable) set(from, to int, v float64) {
	lt.mu.Lock()
	defer lt.mu.Unlock()
	lt.rate[[2]int{from, to}] = v
}

// cardList is a tier's devices, read without a lock as GPU.devs is: devices
// are added only with the tier quiesced (GPU.AddDevices).
type cardList struct {
	devs []*devShared
}

// LinkRate is the rate the tier prices the link from device from (FromHost
// the host) to device to at, in bytes a second: stated, measured, or zero
// for a link not known.
func (g *GPU) LinkRate(from, to int) float64 { return g.links.of(from, to) }

// peerOf reports that p is another device of g's backend that g copies from
// card to card.
func (g *devTier) peerOf(p *devShared) bool {
	_, ok := g.dev.(backend.PeerCopier)
	return ok && p != g.devShared && p.dev.API() == g.dev.API()
}

// knowLinks measures, once a pair, the links between this device and every
// other device it copies pages from, both ways, and the host's to each. It
// runs at a placement, before anything is locked: a step never measures.
func (g *devTier) knowLinks() {
	lt := g.links
	if lt == nil || g.cards == nil {
		return
	}
	for _, p := range g.cards.devs {
		if !g.peerOf(p) {
			continue
		}
		for _, l := range [2][2]*devShared{{p, g.devShared}, {g.devShared, p}} {
			from, to := l[0], l[1]
			if !lt.known(FromHost, to.ord) {
				lt.measure(FromHost, to.ord, func() float64 { return hostRate(to.dev) })
			}
			pc, ok := to.dev.(backend.PeerCopier)
			if !ok {
				continue
			}
			// Asked even where the rate is stated: a step reads the answer
			// (fastestHolder) and must find it settled.
			pc.PeerAccess(from.dev)
			if !lt.known(from.ord, to.ord) {
				lt.measure(from.ord, to.ord, func() float64 { return peerRate(pc, to.dev, from.dev) })
			}
		}
	}
}

// measure sets the link's rate to what rate measures, unless another
// placement measured it meanwhile.
func (lt *linkTable) measure(from, to int, rate func() float64) {
	lt.probe.Lock()
	defer lt.probe.Unlock()
	if lt.known(from, to) {
		return
	}
	lt.set(from, to, rate())
}

// hostRate times a host page's upload to d: a write of linkProbe bytes from
// host memory, as resident uploads a container's planes.
func hostRate(d backend.Device) float64 {
	b, err := d.Alloc(linkProbe)
	if err != nil {
		return 0
	}
	defer b.Free()
	p := make([]byte, linkProbe)
	var best time.Duration
	for range linkReps {
		t := time.Now()
		if b.Write(p) != nil {
			return 0
		}
		if dt := time.Since(t); best == 0 || dt < best {
			best = dt
		}
	}
	return linkProbe / best.Seconds()
}

// peerRate times a copy of linkProbe bytes from device from to device to.
// A pair the backend copies between only through the host (no peer access:
// not joined by a link) is no page source at all and is held at zero: the
// host's own upload is the same bytes over the same bus, without the
// driver's second hop.
func peerRate(pc backend.PeerCopier, to, from backend.Device) float64 {
	if !pc.PeerAccess(from) {
		return 0
	}
	sb, err := from.Alloc(linkProbe)
	if err != nil {
		return 0
	}
	defer sb.Free()
	db, err := to.Alloc(linkProbe)
	if err != nil {
		return 0
	}
	defer db.Free()
	var best time.Duration
	for range linkReps {
		t := time.Now()
		if _, err := pc.CopyPeer(db, 0, from, sb, 0, linkProbe); err != nil {
			return 0
		}
		if dt := time.Since(t); best == 0 || dt < best {
			best = dt
		}
	}
	return linkProbe / best.Seconds()
}

// fastestHolder is the device of the tier whose link to this one is the
// fastest of those beating the host's, joined to it card to card (a pair the
// backend copies between only through the host is never faster than the
// host's own upload), and which holds the page (holds,
// asked under that device's lock). It comes back with that lock held, for
// the copy; nil is the host. A holder's page is read, never pinned or
// charged: its budget and its eviction order are its own. Callers hold g.mu.
//
// The holder's lock is what keeps its page in place for the copy: its slots
// change hands (expSpace.take, drop) and its blocks go only under it, and
// the copy waits for the holder's queued work first (backend.PeerCopier).
// So a holder whose lock is taken is passed over at once (Stats.PeerBusy),
// never waited for: the lock is held for as long as the work on that card
// takes, a step across its blocks, and its holder may be asking for this
// card's lock for its own misses. The page comes from the next source.
//
// The holder handed back is held; one asked, and the best so far, are let
// go however the look ends.
func (g *devTier) fastestHolder(holds func(*devShared) bool) *devShared {
	if g.links == nil || g.cards == nil {
		return nil
	}
	pc, ok := g.dev.(backend.PeerCopier)
	if !ok {
		return nil
	}
	var best, asked *devShared
	found := false
	defer func() {
		if found {
			return
		}
		if asked != nil {
			asked.mu.Unlock()
		}
		if best != nil {
			best.mu.Unlock()
		}
	}()
	rate := g.links.of(FromHost, g.ord)
	for _, p := range g.cards.devs {
		if !g.peerOf(p) {
			continue
		}
		r := g.links.of(p.ord, g.ord)
		if r <= rate || !pc.PeerAccess(p.dev) {
			continue
		}
		tl := time.Now()
		got := p.mu.TryLock()
		g.TPeerLock += time.Since(tl)
		if !got {
			g.PeerBusy++
			continue
		}
		asked = p
		if !holds(p) {
			asked = nil
			p.mu.Unlock()
			continue
		}
		asked = nil
		if best != nil {
			best.mu.Unlock()
		}
		best, rate = p, r
	}
	found = true
	return best
}

// peerResident fills r, the tensor of key whose planes are lens bytes, by a
// copy from the fastest card holding the same tensor resident in the same
// layout, and reports whether it did; false leaves r as it was, for the
// host's upload. Callers hold g.mu and the room.
func (g *devTier) peerResident(r *resident, key resKey, lens [3]int) bool {
	var sr *resident
	p := g.fastestHolder(func(p *devShared) bool {
		x := p.res[key]
		if x == nil || !x.ok || x.view || x.shared || x.imported || x.lens != lens ||
			x.qs == nil || x.d == nil || x.sc == nil {
			return false
		}
		sr = x
		return true
	})
	if p == nil {
		return false
	}
	defer p.mu.Unlock()
	pc := g.dev.(backend.PeerCopier)
	var bufs [3]backend.Buf
	free := func() {
		for _, b := range bufs {
			if b != nil {
				b.Free()
			}
		}
	}
	tu := time.Now()
	defer func() { g.TUpload += time.Since(tu) }()
	var n uint64
	for i, src := range [3]backend.Buf{sr.qs, sr.d, sr.sc} {
		b, err := g.alloc(lens[i])
		if err != nil {
			free()
			return false
		}
		bufs[i] = b
		if _, err := pc.CopyPeer(b, 0, p.dev, src, 0, lens[i]); err != nil {
			free()
			return false
		}
		n += uint64(lens[i])
	}
	r.qs, r.d, r.sc, r.ok, r.lens = bufs[0], bufs[1], bufs[2], true, lens
	g.PeerPages++
	g.PeerPageBytes += n
	return true
}

// tookFromHost counts a block's tensor uploaded from the host's frame.
func (g *devTier) tookFromHost(block int, lens [3]int) {
	if block < 0 {
		return
	}
	g.HostPages++
	g.HostPageBytes += uint64(lens[0] + lens[1] + lens[2])
}

// planeLens is the bytes of the three buffers a container tensor's planes
// upload into: each plane's span, a word for an absent one.
func planeLens(pre [3][]byte) [3]int {
	var l [3]int
	for i, p := range pre {
		l[i] = max(len(p), 4)
	}
	return l
}

// peerPages takes the misses of block st.li's fill that another card of the
// tier holds -- in its page space, or in a bank it holds whole -- by a copy
// from the fastest holder whose link beats the host's, and leaves in st.items
// only what the host sends. Only a block in a page space: its misses land in
// slots, whichever they are. Callers hold g.mu.
func (st *streamBank) peerPages(g *devTier, l *layer) {
	if !st.cached() || g.links == nil || g.cards == nil || len(g.cards.devs) < 2 || g.gating {
		return
	}
	pc, ok := g.dev.(backend.PeerCopier)
	if !ok || !st.peerable(l) {
		return
	}
	keep := st.items[:0]
	for _, it := range st.items {
		if n, ok := st.peerPage(g, pc, l, it); ok {
			g.PeerExpertPages++
			g.PeerExpertBytes += uint64(n)
			continue
		}
		keep = append(keep, it)
	}
	st.items = keep
}

// peerable reports that every plane of block l's banks copies as whole
// words: a verbatim bank's expert that does not end on a word goes from the
// host, which copies it a byte at a time.
func (st *streamBank) peerable(l *layer) bool {
	for m := range st.sh {
		r := l.bank(m)
		for _, n := range st.sh[m] {
			if n == 0 {
				continue
			}
			if r == nil || n%4 != 0 || layout.IsRaw(r.t) && rawStride(r.t, n, r.k) != n {
				return false
			}
		}
	}
	return true
}

// peerPage copies miss it -- expert it.e into slot it.slot of the space --
// from the fastest card holding that expert of the block, and reports the
// bytes and whether it did. A holder's space holds the page in a slot of
// the same layout (one copy of the page); a holder with the bank whole holds
// expert e at e sheets into each plane (a copy a plane).
func (st *streamBank) peerPage(g *devTier, pc backend.PeerCopier, l *layer, it streamItem) (int, bool) {
	var hs *streamBank
	var hl *layer
	p := g.fastestHolder(func(p *devShared) bool {
		x := p.layers[st.li]
		if x == nil || !x.ok {
			return false
		}
		if s := x.stream; s != nil {
			if !s.cached() || s.sh != st.sh || int(it.e) >= len(s.slotOf) || s.slotOf[it.e] < 0 {
				return false
			}
			hs = s
			return true
		}
		for m := range st.sh {
			r, mine := x.bank(m), l.bank(m)
			if mine == nil {
				continue
			}
			if r == nil || !r.ok || r.view || r.shared || r.imported || r.t != mine.t || r.k != mine.k ||
				st.nExpert == 0 || r.nrows%st.nExpert != 0 {
				return false
			}
		}
		hl = x
		return true
	})
	if p == nil {
		return 0, false
	}
	defer p.mu.Unlock()
	dsp := st.sp
	if hs != nil {
		_, size := spaceLayout(st.sh)
		if size > st.class().stride || size > hs.class().stride {
			return 0, false
		}
		if _, err := pc.CopyPeer(dsp.buf, dsp.off(int32(it.slot)), p.dev, hs.sp.buf, hs.sp.off(hs.slotOf[it.e]), size); err != nil {
			return 0, false
		}
		return size, true
	}
	var n int
	for m := range st.sh {
		mine, src := l.bank(m), hl.bank(m)
		if mine == nil {
			continue
		}
		dst := [3]backend.Buf{mine.qs, mine.d, mine.sc}
		from := [3]backend.Buf{src.qs, src.d, src.sc}
		for pl, w := range st.sh[m] {
			if w == 0 {
				continue
			}
			if _, err := pc.CopyPeer(dst[pl], it.slot*st.class().stride, p.dev, from[pl], int(it.e)*w, w); err != nil {
				// The slot is half written: the fill sends it again from
				// the host, whole.
				return 0, false
			}
			n += w
		}
	}
	return n, true
}
