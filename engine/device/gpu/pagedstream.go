package gpu

import (
	"fmt"
	"slices"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// Attention over a history whose oldest pages are in host memory (kvevict.go).
//
// The history goes in passes of w pages. A pass over evicted pages first
// uploads them into w of the layer's free ids and points the sequence's table
// at them; every pass then runs the staged decode kernels over its keys alone
// (its descriptors clipped to them) into the scratch's partials, which fold
// into a running partial (kernels.FlashAttentionMergeRun); the last fold is
// finished, sinks and all, into the layer's output. It is the chunk-and-merge
// contract prefill's passes already keep. A prompt chunk streams the same way:
// every row has its own descriptor, so a pass clipped to its keys serves each
// row's causal end, and the evicted prefix goes up once a layer for the whole
// chunk rather than once a row.
//
// Uploads into ids a pass is still reading would race it, so a pass that
// uploads waits for the one before (Session.Sync). The pass width is every id
// the layers have free, so a pool with room streams in few passes, and a pool
// with none reserves a few against a deep prefix rather than streaming it a
// page a pass (streamReserve). The resident history takes no id, and goes in
// passes of the form's width.
//
// Every pass reads its descriptors from a buffer of the scratch's, made with
// the scratch (initPagedScratch) and never at a call: a card full when its
// history went home has no room for them then. A call with more passes than
// buffers points them through the buffers in turn (pagedStream.point): a
// host write into a buffer a launch in flight reads races it, so a pass
// whose buffer holds another's waits first, as an upload does.
//
// A streamed call re-uploads its whole evicted prefix every call (a decode
// token, a prompt chunk). That is the ceiling of streaming from the host; a
// host-side partial over the evicted prefix, merged on the device, is the
// upgrade if long contexts past the card need to be fast rather than
// possible.

// pagedStream is one call's streaming: the sequences with pages in host
// memory, the most pages any has there, each pass's upload, and a descriptor
// set per pass for the full and the windowed history.
type pagedStream struct {
	g       *devTier
	seqs    []streamSeq
	evicted int
	// passes is how many: first a pass a run of at most w of one sequence's
	// evicted pages (up), then the resident history w pages at a time.
	passes, w int
	// evPasses is how many of the passes upload, the first ones.
	evPasses int
	up       []streamUp
	desc     [2][]backend.Buf
	// words is each set's descriptors, pass after pass, for desc.
	words [2][]uint32
	// holds is the pass whose descriptors each buffer of desc holds.
	holds []int
	ids   []uint32
}

// streamSeq is a sequence of a streamed call and its pages in host memory.
type streamSeq struct {
	s       seqID
	evicted int
	// first is the sequence's first row in the call: a windowed layer reads
	// from its window's start there.
	first int
}

// streamUp is a pass's upload: sequence seqs[k]'s evicted pages p0 to p1, or
// for k < 0 none -- a pass over the resident history from position p0.
type streamUp struct{ k, p0, p1 int }

// writes stages each buffer's first pass's descriptors with the call's
// other writes.
func (st *pagedStream) writes(w func(backend.Buf, []byte)) {
	for i, bufs := range st.desc {
		if len(bufs) == 0 {
			continue
		}
		n := len(st.words[i]) / st.passes
		for b, j := range st.holds {
			w(bufs[b], u32view(st.words[i][j*n:(j+1)*n]))
		}
	}
}

// slot is the buffer of desc pass j reads its descriptors from: its own
// where there are buffers enough; else the resident passes keep their own,
// which leave at least one to the passes that upload and wait anyway, and
// those take the rest in turn; else every pass takes them in turn.
func (st *pagedStream) slot(j int) int {
	n := len(st.holds)
	if st.passes <= n {
		return j
	}
	if ev := n - (st.passes - st.evPasses); ev >= 1 {
		if j < st.evPasses {
			return j % ev
		}
		return ev + j - st.evPasses
	}
	return j % n
}

// point readies pass j's descriptors in its buffer: one holding another
// pass's is written again, after the launches in flight that read it
// (synced: the pass waited already). Callers hold g.mu, inside the
// submission's session.
func (st *pagedStream) point(s backend.Session, j int, synced bool) error {
	b := st.slot(j)
	if st.holds[b] == j {
		return nil
	}
	if !synced {
		if err := s.Sync(); err != nil {
			return err
		}
	}
	for i, bufs := range st.desc {
		if len(bufs) == 0 {
			continue
		}
		n := len(st.words[i]) / st.passes
		if err := s.WriteAt(bufs[b], 0, u32view(st.words[i][j*n:(j+1)*n])); err != nil {
			return err
		}
	}
	st.holds[b] = j
	st.g.KVStreamDescWrites++
	return nil
}

// pagedStreamPrep readies the call's streaming, or leaves pg.st nil when no
// row reads an evicted page. Each sequence with pages in host memory streams
// them in passes of its own -- its rows' keys clipped to the pass, every
// other row attending nothing in it -- through the same free ids, one pass
// after another; then the resident history goes in passes reaching the
// furthest live row, each row's keys clipped past its sequence's evicted
// prefix. It allocates nothing: the passes' descriptor buffers are the
// scratch's (initPagedScratch). Callers hold g.mu, outside any submission.
func (g *devTier) pagedStreamPrep(sid uint64, bs *blockScratch, rows []pagedRow) error {
	pg := bs.pkv
	pg.st = nil
	kp := g.kvPages()
	st := &pg.stream
	seqs := st.seqs[:0]
	far, e := 0, 0
	for _, r := range rows {
		if r.pad {
			continue
		}
		far = max(far, r.pos)
		n := kp.evicted[r.s]
		if n == 0 {
			continue
		}
		known := false
		for i := range seqs {
			if seqs[i].s == r.s {
				known, seqs[i].first = true, min(seqs[i].first, r.pos)
			}
		}
		if !known {
			seqs, e = append(seqs, streamSeq{s: r.s, evicted: n, first: r.pos}), max(e, n)
		}
	}
	st.seqs = seqs
	if len(seqs) == 0 {
		return nil
	}
	w := g.stagedPassKeys(bs) / kp.p
	// No pass wider than the pass width: the composer's form over passes
	// is formed for that many keys (passKeys).
	if w == 0 || e < w {
		w = e
	}
	if err := g.heldLayers(sid, func(li int, l *kvLayerPool) error {
		// A layer reading none of its pages at home takes no id for them.
		for _, q := range seqs {
			if h := len(l.home[q.s]); len(l.owned[q.s]) > 0 && h > 0 && l.keyStart(q.first) < h*kp.p {
				w = min(w, g.streamWidth(l, e))
				break
			}
		}
		// A layer's prefix is at most the deepest (kvevict.go); one past it
		// would have the passes read past the descriptors.
		for _, q := range seqs {
			if len(l.home[q.s]) > q.evicted {
				return fmt.Errorf("block %d holds %d page(s) of sequence %v at home and the pool counts %d",
					li, len(l.home[q.s]), q.s, q.evicted)
			}
		}
		return nil
	}); err != nil {
		return err
	}
	if w < 1 {
		return fmt.Errorf("%w: no free page to stream %d evicted page(s) through", ErrKVCapacity, e)
	}
	// What this call's streaming cost, for a run to read (deviceStats): the
	// width it got and the passes the deepest prefix took at it.
	if g.KVStreamWidth == 0 || w < g.KVStreamWidth {
		g.KVStreamWidth = w
	}
	g.KVStreamDeepest = max(g.KVStreamDeepest, (e+w-1)/w)
	// The resident passes go at the form's width: they upload nothing, so
	// the free ids bound only the passes that do.
	keys := max(g.stagedPassKeys(bs), w*kp.p)
	up := st.up[:0]
	for k, q := range seqs {
		for p0 := 0; p0 < q.evicted; p0 += w {
			up = append(up, streamUp{k: k, p0: p0, p1: min(p0+w, q.evicted)})
		}
	}
	st.evPasses = len(up)
	// The resident passes start at the lowest position a row reads past its
	// sequence's evicted prefix.
	lo0 := far + 1
	for _, r := range rows {
		if !r.pad {
			lo0 = min(lo0, kp.evicted[r.s]*kp.p)
		}
	}
	for lo := lo0 / keys * keys; lo <= far; lo += keys {
		up = append(up, streamUp{k: -1, p0: lo})
	}
	st.g, st.evicted, st.w, st.up, st.passes, st.ids = g, e, w, up, len(up), st.ids[:0]
	if len(seqs) > 1 {
		g.KVStreamJoint++
	}
	held := st.passes
	for i, src := range [2][]uint32{pg.desc, pg.descW} {
		if len(src) > 0 {
			held = min(held, len(pg.streamDesc[i]))
		}
	}
	if held == 0 {
		return fmt.Errorf("the scratch of %d rows holds no buffer for a pass's descriptors", bs.rows)
	}
	st.holds = st.holds[:0]
	for range held {
		st.holds = append(st.holds, -1)
	}
	for j := st.passes - 1; j >= 0; j-- {
		st.holds[st.slot(j)] = j
	}
	for i, src := range [2][]uint32{pg.desc, pg.descW} {
		st.desc[i], st.words[i] = nil, nil
		if len(src) == 0 {
			continue
		}
		all := slices.Grow(pg.streamD[i][:0], st.passes*len(src))[:st.passes*len(src)]
		pg.streamD[i] = all
		for j, u := range up {
			d := all[j*len(src) : (j+1)*len(src)]
			copy(d, src)
			for o, ri := 0, 0; o < len(d); o, ri = o+composer.RowWords, ri+1 {
				var lo, hi uint32
				switch {
				case u.k >= 0:
					lo, hi = uint32(u.p0*kp.p), uint32(u.p1*kp.p)
					if ri >= len(rows) || rows[ri].pad || rows[ri].s != seqs[u.k].s {
						hi = lo // another sequence's row attends nothing here
					}
				default:
					lo, hi = uint32(u.p0), uint32(u.p0+keys)
					if ri < len(rows) && !rows[ri].pad {
						lo = min(max(lo, uint32(kp.evicted[rows[ri].s]*kp.p)), hi)
					}
				}
				s0 := d[o+composer.RowStart]
				s, e := min(max(s0, lo), hi), min(max(d[o+composer.RowEnd], lo), hi)
				if e <= s {
					// Nothing of the row in the pass: an empty range at its
					// own first position, so what a form reads for it,
					// clamped, is of its own pages.
					s, e = s0, s0
				}
				d[o+composer.RowStart], d[o+composer.RowEnd] = s, e
			}
		}
		st.desc[i], st.words[i] = pg.streamDesc[i][:held], all
	}
	pg.st = st
	return nil
}

// streamDescs is how many descriptor buffers bs's paged set holds for its
// passes over evicted history: as many as a call over its whole context
// makes at the form's width -- its resident passes, one more where the first
// is not aligned to them, and one over the pages at home. p is the pool's
// page.
func (g *devTier) streamDescs(bs *blockScratch, p int) int {
	return (max(bs.p.MaxSeq, 1)-1)/g.passWidth(bs, p) + 2
}

// devStagedPlane is the plane Config.StagedPassKeys' default is sized to:
// a scratch's score plane, rows x heads x keys floats, at most 64 MiB (its
// weight plane is the same again). A 512-row chunk of 32 heads passes 1024
// keys at a time, a 64-row step 8192; a plan for a 131072-position context
// was 8 GiB a plane at 256 rows.
const devStagedPlane = 64 << 20

// stagedPassKeys is the most keys bs's staged plan is built for, in whole
// pages, or 0 for no bound. Callers hold g.mu.
func (g *devTier) stagedPassKeys(bs *blockScratch) int {
	pg := bs.pkv
	if pg == nil {
		return 0
	}
	kp := g.kvPages()
	if kp == nil || kp.p <= 0 {
		return 0
	}
	return g.passWidth(bs, kp.p)
}

// passWidth is stagedPassKeys at a page of p positions.
func (g *devTier) passWidth(bs *blockScratch, p int) int {
	n := g.StagedPassKeys
	if n <= 0 {
		n = devStagedPlane / 4 / max(bs.rows*bs.p.NHead, 1)
	}
	return max(n/p, 1) * p
}

// passKeys is the key bound of bs's form over passes, as of a history of
// maxSeq positions: a pass is at most the pass width (pagedStreamPrep), so
// the form's planes are its rows by heads by that, not by the whole history.
func (g *devTier) passKeys(bs *blockScratch, maxSeq int) int {
	if k := g.stagedPassKeys(bs); k > 0 && k < maxSeq {
		return k
	}
	return maxSeq
}

// inPasses says block l of this call reads a history with evicted pages, so
// the composer serves it with its form over passes (servedStep).
func (bs *blockScratch) inPasses(l *layer) bool {
	pk := bs.pkv
	return pk != nil && pk.st != nil && pk.st.evicted > 0 && (!l.linear || l.withAttn)
}

// runBufs is bs's running partial's buffers for block li's form over
// passes, grown to its rows' heads: the zeros the first pass folds into,
// then the folds' two sides. The placement makes them (streamServed), so a
// block the budget has no room for them beside is declined for room, a
// partRoomError, rather than meeting the refusal at a call over evicted
// history. Callers hold g.mu, outside any submission.
func (g *devTier) runBufs(bs *blockScratch, l *layer, li int) ([]backend.Buf, error) {
	pg, n := bs.pkv, 0
	if l.graph == nil {
		return nil, fmt.Errorf("block %d has no graph to read its history in passes", li)
	}
	if err := g.selBufs(bs, l); err != nil {
		return nil, err
	}
	for _, o := range l.graph.Ops {
		if o.Kind == graph.OpAttend {
			n = max(n, bs.rows*o.Attr.NHead*(o.Attr.HeadDim+2))
		}
	}
	if n == 0 {
		return nil, fmt.Errorf("block %d reads a history it attends none of", li)
	}
	if pg.runN >= n {
		return pg.run[:2], nil
	}
	defer g.scratchWin().close() // the scratch's own buffers (scratch.go)
	for i, b := range pg.run {
		if b != nil {
			b.Free()
		}
		pg.run[i] = nil
	}
	pg.runN = 0
	for i := range pg.run {
		b, err := g.alloc(n * 4)
		if err != nil {
			return nil, partRoomError{uint64(len(pg.run)) * g.footprint(n*4)}
		}
		pg.run[i] = b
	}
	if err := pg.run[0].Write(make([]byte, n*4)); err != nil {
		return nil, err
	}
	pg.runN = n
	return pg.run[:2], nil
}

// selBufs grows bs's running block scores to block l's selections over its
// whole history (composer.TableSelIn, TableSelOut) -- a group's score a
// block: sel[1] and sel[2] the folds' two sides, sel[0] the side the first
// pass reads, sel[2]: a pass writes every block, and a row's first pass that
// reads its history carries none (composer's carriedOver). Callers hold
// g.mu, outside any submission.
func (g *devTier) selBufs(bs *blockScratch, l *layer) error {
	pg, n, whole := bs.pkv, 0, keyBound(bs.p.MaxSeq)
	for _, o := range l.graph.Ops {
		if o.Kind == graph.OpSelect && o.Attr.Span > 0 {
			n = max(n, bs.rows*o.Attr.NKVHead*((whole+o.Attr.Span-1)/o.Attr.Span))
		}
	}
	if n == 0 || pg.selN >= n {
		return nil
	}
	defer g.scratchWin().close() // the scratch's own buffers (scratch.go)
	pg.freeSel()
	for i := 1; i < len(pg.sel); i++ {
		b, err := g.alloc(n * 4)
		if err != nil {
			return partRoomError{uint64(len(pg.sel)-1) * g.footprint(n*4)}
		}
		pg.sel[i] = b
	}
	pg.sel[0], pg.selN = pg.sel[2], n
	return nil
}

// streamRun launches a form over a history read in passes: its codes before
// the passes, then each sweep's (a selection's, then its attention's): each
// pass's codes over the keys the pass holds -- the evicted pages it covers
// first uploaded into the layer's free ids and the table pointed at them, as
// streamDecode stages them, the rows' descriptors clipped to the pass and
// the sweep's running partial folded from one side into the other -- and
// between two sweeps, and after the last, the codes that read the folds once
// over the whole history. src is the block whose pools the form reads: its
// rows' and each history it keeps past them, whose evicted pages a pass
// uploads beside its rows', as it does those of each other block's history
// in more (layer.kvMore). c is where the host acts in the codes outside
// the passes (cutRun), nil for nowhere; none may lie inside a sweep.
// Callers hold g.mu, inside the submission's session.
func (sv *servedPart) streamRun(g *devTier, lc *launcher, s backend.Session, inst *partInst, kind nn.Part, bs *blockScratch,
	src int, more []graph.HistoryRead, in, out []backend.Buf, c *formCuts) error {
	f, pg := sv.f, bs.pkv
	st, t := pg.st, sv.sl.tables
	copy(sv.in[:sv.n], in)
	copy(sv.out[:sv.m], out)
	in, out = sv.in[:sv.n], sv.out[:sv.m]
	rows, rowsW := t[tableKey(composer.TableRows)], t[tableKey(composer.TableWindows)]
	_, selects := t[tableKey(composer.TableSelIn)]
	defer func() {
		t[tableKey(composer.TableRows)], t[tableKey(composer.TableWindows)], t[tableKey(composer.TableRunIn)], t[tableKey(composer.TableRunOut)] = rows, rowsW, pg.run[0], pg.run[1]
		if selects {
			t[tableKey(composer.TableSelIn)], t[tableKey(composer.TableSelOut)] = pg.sel[0], pg.sel[1]
		}
	}()
	m0, err := sv.launchCut(g, lc, s, bs, inst, c, in, out, 0, f.sweeps[0].lo)
	if err != nil {
		return err
	}
	kp := g.kvPages()
	// upload sends sequence q's evicted pages p0 to p1 of pool l into its
	// first free ids and points the sequence's table at them -- at the dummy
	// page where they lie behind the window every row of the call starts
	// past, which the window masks. A page past the pool's own prefix is on
	// the card: the table keeps its id.
	upload := func(l *kvLayerPool, q streamSeq, p0, p1 int) error {
		kw, vw := l.geom.kWords(kp.p), l.geom.vWords(kp.p)
		home := l.home[q.s]
		at := min(max(len(home), p0), p1)
		if l.keyStart(q.first) >= p1*kp.p {
			st.ids = st.ids[:0]
			for range at - p0 {
				st.ids = append(st.ids, 0)
			}
			st.ids = append(st.ids, l.owned[q.s][at:p1]...)
			return s.WriteAt(l.tab, (kp.ranges[q.s].off+p0)*4, u32view(st.ids))
		}
		if len(l.free) < at-p0 {
			return fmt.Errorf("block %d has %d free page(s) to stream %d of its own through", kp.blockOf(l), len(l.free), at-p0)
		}
		st.ids = append(append(st.ids[:0], l.free[:at-p0]...), l.owned[q.s][at:p1]...)
		for i, id := range st.ids[:at-p0] {
			if g.pagedFaulted("stream") {
				break // the violation: the pass reads whatever the ids held
			}
			page := home[p0+i]
			if page == nil {
				continue // released behind a window every row starts past
			}
			if err := s.WriteAt(l.k, int(id)*kw*4, f32b(page[:kw])); err != nil {
				return err
			}
			if vw > 0 {
				if err := s.WriteAt(l.v, int(id)*vw*4, f32b(page[kw:])); err != nil {
					return err
				}
			}
		}
		return s.WriteAt(l.tab, (kp.ranges[q.s].off+p0)*4, u32view(st.ids))
	}
	at := 0
	for si, sw := range f.sweeps {
		if si > 0 {
			t[tableKey(composer.TableRows)], t[tableKey(composer.TableWindows)] = rows, rowsW
			m, err := sv.launchCut(g, lc, s, bs, inst, c, in, out, at, sw.lo)
			if err != nil {
				return err
			}
			m0.add(m)
		}
		if cut := c.pending(); cut >= 0 && cut < sw.hi {
			return fmt.Errorf("a form whose host acts at code %d, inside its pass over codes %d to %d", cut, sw.lo, sw.hi)
		}
		side, inKey, outKey := pg.run, tableKey(composer.TableRunIn), tableKey(composer.TableRunOut)
		if sw.folds == composer.TableSelOut {
			side, inKey, outKey = pg.sel, tableKey(composer.TableSelIn), tableKey(composer.TableSelOut)
		}
		for j := 0; j < st.passes; j++ {
			synced := false
			if u := st.up[j]; u.k >= 0 {
				q := st.seqs[u.k]
				// The ids the pass before read -- this sweep's, or the sweep
				// before's last -- are this pass's: wait for it.
				if j > 0 || si > 0 {
					if err := s.Sync(); err != nil {
						return err
					}
					synced = true
				}
				for h := range kp.blockHists(src) {
					l := kp.layers[histKey(g.viewKey(src), h)]
					if l == nil {
						continue
					}
					if err := upload(l, q, u.p0, u.p1); err != nil {
						return err
					}
				}
				for _, r := range more {
					if l := g.moreOf(r); l != nil {
						if err := upload(l, q, u.p0, u.p1); err != nil {
							return err
						}
					}
				}
				g.KVStreamPasses++
			}
			if err := st.point(s, j, synced); err != nil {
				return err
			}
			b := st.slot(j)
			t[tableKey(composer.TableRows)] = st.desc[0][b]
			t[tableKey(composer.TableWindows)] = t[tableKey(composer.TableRows)]
			if rowsW == pg.pRowW && len(st.desc[1]) > 0 {
				t[tableKey(composer.TableWindows)] = st.desc[1][b]
			}
			t[inKey], t[outKey] = side[0], side[1+j%2]
			if j > 0 && !g.pagedFaulted("passfold") && !(sw.folds == composer.TableSelOut && g.pagedFaulted("selfold")) {
				t[inKey] = side[1+(j+1)%2]
			}
			m, err := sv.launchCodes(lc, inst, in, out, sw.lo, sw.hi)
			if err != nil {
				return err
			}
			m0.add(m)
			g.ComposedStreamPasses++
		}
		// What reads the sweep's fold reads its last.
		last := side[1+(st.passes-1)%2]
		t[inKey], t[outKey] = last, last
		at = sw.hi
	}
	t[tableKey(composer.TableRows)], t[tableKey(composer.TableWindows)] = rows, rowsW
	m, err := sv.launchCut(g, lc, s, bs, inst, c, in, out, at, len(f.codes))
	if err != nil {
		return err
	}
	g.Steps.Serve(kind)
	g.MatrixLaunches[kind] += m0.matrix + m.matrix
	g.AttendLaunches[kind] += m0.attend + m.attend
	g.TiledLaunches[kind] += m0.tiled + m.tiled
	g.SplitAttends += m0.split + m.split
	g.WholeAttends += m0.whole + m.whole
	g.SplitGroups += m0.parts + m.parts
	return nil
}
