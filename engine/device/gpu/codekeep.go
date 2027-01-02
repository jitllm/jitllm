package gpu

import (
	"fmt"
	"maps"
	"slices"
	"sync"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// A card keeps the code of every block of an instance's range: the blocks it
// holds compose at their placement, the others from their plan alone when
// the instance is made (ComposeCode), and a block leaving keeps its composed
// parts (releaseBlock), as does a card left with no block (dropIfEmpty),
// until the model is released. A part holds buffers -- its instance, its
// scratches' prompt instances and the arena they lie on -- only while the
// card holds a block or the head it serves: one formed from a plan holds
// none, and one whose blocks leave lets them go (bareServed). A card holding
// neither keeps the scratches the code was formed on, so a block coming back
// lands as it would on a card that never let one go; they are the first
// room another need takes (giveKept), and a block arriving after that builds
// them again. A block arriving binds its weights to the parts already here,
// makes their buffers again (refill) and asks the composer for nothing,
// unless its bindings ask for another form than its plan did (boundAsFormed)
// or the room it lands in reserves another width.

// ComposeCode is nn.CodeComposer: every card composes each block of lis
// from its plan in ps where it holds neither the block nor its code.
func (s *gpuSession) ComposeCode(lis []int, ps []*nn.LayerPlan) {
	defer s.leave(s.enter())
	s.g.composeCode(lis, ps)
}

// WarmCode is nn.CodeWarmer: every card composes each block of lis from its
// plan, and the card each part of rows runs on its forms, side by side.
func (s *gpuSession) WarmCode(lis []int, ps []*nn.LayerPlan, rows []*nn.RowsPart) {
	defer s.leave(s.enter())
	s.g.warmCode(s.sid, lis, ps, rows)
}

// Keeps is nn.CodeKeeper: every card holds block li's code from plan p.
func (s *gpuSession) Keeps(li int, p *nn.LayerPlan) bool { return s.g.keeps(li, p) }

// composeCode has the cards compose side by side: each forms its own
// blocks' code, under its own lock, and none reads another's.
func (g *GPU) composeCode(lis []int, ps []*nn.LayerPlan) {
	var own []int
	var plans []*nn.LayerPlan
	for i, p := range ps {
		if p != nil && !g.foreign(p.Model) {
			own, plans = append(own, lis[i]), append(plans, p)
		}
	}
	if len(own) == 0 {
		return
	}
	var wg sync.WaitGroup
	for _, d := range g.devices() {
		wg.Go(func() { d.composeCodes(own, plans) })
	}
	wg.Wait()
}

// warmCode is composeCode without the walk after: each card forms its own
// blocks' code and the forms of the parts of rows that run on it (rowsOn),
// the cards side by side.
func (g *GPU) warmCode(sid uint64, lis []int, ps []*nn.LayerPlan, rows []*nn.RowsPart) {
	var own []int
	var plans []*nn.LayerPlan
	for i, p := range ps {
		if p != nil && !g.foreign(p.Model) {
			own, plans = append(own, lis[i]), append(plans, p)
		}
	}
	ds, on := g.rowsOn(sid, rows)
	if len(own) == 0 && len(ds) == 0 {
		return
	}
	var wg sync.WaitGroup
	for _, d := range g.devices() {
		var rs []*nn.RowsPart
		if i := slices.Index(ds, d); i >= 0 {
			rs = on[i]
		}
		wg.Go(func() { d.warmCodes(own, plans, rs) })
	}
	wg.Wait()
}

func (g *GPU) keeps(li int, p *nn.LayerPlan) bool {
	ds := g.devices()
	for _, d := range ds {
		if !d.keeps(li, p) {
			return false
		}
	}
	return len(ds) > 0
}

func (g *GPU) devices() []*devTier {
	g.mu.Lock()
	defer g.mu.Unlock()
	return append([]*devTier(nil), g.devs...)
}

// CodeWhy is why a card holds no code of block li composed from its plan
// (composeCode), "" where every card that tried holds it.
func (g *GPU) CodeWhy(li int) string {
	for _, d := range g.devices() {
		d.mu.Lock()
		why := d.codeWhy[li]
		d.mu.Unlock()
		if why != "" {
			return d.name + ": " + why
		}
	}
	return ""
}

// keeps says the device holds block li's code from plan p: the block placed
// here with p's graph, or its part as p's block would be served here.
func (g *devTier) keeps(li int, p *nn.LayerPlan) bool {
	if p == nil || p.Graph == nil {
		return false
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if l := g.layers[li]; l != nil && l.ok && l.graph == p.Graph {
		return true
	}
	return g.keptCode(li, p)
}

// keptCode says lane0 holds the part block li of plan p is served under
// here at a step: at the key its geometry's scratch, its history's type
// and geometry give it, formed. A card that gave its scratches back
// (giveKept) keeps the forms and none of the scratches: the key is the one
// a scratch built again gives, at the capacity it was formed for (capped).
// Callers hold g.mu.
func (g *devTier) keptCode(li int, p *nn.LayerPlan) bool {
	l, _ := g.codeLayer(li, p, nil)
	if l == nil || g.lane0 == nil || g.kvp == nil {
		return false
	}
	maxSeq := g.kvCap
	if g.bs != nil {
		if k := geoOf(p); k != g.geoCur {
			if _, ok := g.geoSets[k]; !ok {
				return false
			}
			defer g.useGeom(g.geoCur)
			g.useGeom(k)
		}
		if g.bs == nil {
			return false
		}
		maxSeq = g.bs.p.MaxSeq
	} else if !g.codeHeld || maxSeq == 0 {
		return false
	}
	geom := g.kvGeomOf(p)
	if pl := g.kvp.layers[typedKey(l.kvSrc, poolCode(geom.pool))]; pl != nil {
		geom = pl.geom
	}
	sk := g.blockKey(l, &kvLayerPool{geom: geom}, maxSeq, g.kvp.p, 1, 0, false, g.bs)
	return g.lane0.served[sk] != nil
}

// composeCodes is composeCode for each block of lis from its plan in ps,
// their forms asked of the composer side by side first (formAhead): forming
// them one at a time was most of a second card's start.
func (g *devTier) composeCodes(lis []int, ps []*nn.LayerPlan) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.formAhead(func() {
		for i, li := range lis {
			g.composeCode(li, ps[i])
		}
	})
	// A card that took no block keeps the scratches the forms were formed
	// on, inside its budget only.
	if g.idleKept() && g.over() {
		g.giveKept()
	}
}

// composeCode forms block li's parts from plan p on this device, holding no
// weights of it: on a block laid out from p alone (codeLayer) and, where the
// device holds none, its pools at p's geometry (codePools), since a part's
// form is its graph's, formats' and geometry's and never its buffers'. Its
// weights bind when the block is placed here. A form that fails or does not
// fit is the reason CodeWhy gives, and leaves the device's errors and its
// reserved width as they were. Callers hold g.mu.
func (g *devTier) composeCode(li int, p *nn.LayerPlan) {
	if g.closed || g.PlacedCode || g.layers[li] != nil || p.Graph == nil {
		return
	}
	if g.codeWhy == nil {
		g.codeWhy = map[int]string{}
	}
	if g.keptCode(li, p) {
		delete(g.codeWhy, li)
		return
	}
	fs := g.failSess()
	formErr, last, own, cause, sessCause := g.FormErr, g.LastErr, fs.ownErr(), g.cause.Load(), g.devSess.sessCause.Load()
	used := g.used
	why := g.composePlan(li, p)
	if g.ahead != nil {
		g.FormErr, g.LastErr = formErr, last
		fs.setOwn(own)
		g.cause.Store(cause)
		g.devSess.sessCause.Store(sessCause)
		return
	}
	if why == "" && !g.keptCode(li, p) {
		why = "no block part formed"
	}
	g.FormErr, g.LastErr = formErr, last
	fs.setOwn(own)
	g.cause.Store(cause)
	g.devSess.sessCause.Store(sessCause)
	if why != "" {
		g.codeWhy[li] = why
		g.dropServed(p.Graph)
		return
	}
	delete(g.codeWhy, li)
	g.codeHeld = true
	if g.used > used {
		g.codeBytes += g.used - used
	}
}

// composePlan is composeCode's forming, "" where it formed. Callers hold
// g.mu.
func (g *devTier) composePlan(li int, p *nn.LayerPlan) string {
	ph, err := g.everyRow()
	if err != nil {
		return err.Error()
	}
	l, why := g.codeLayer(li, p, ph)
	if l == nil {
		return why
	}
	// The block's own geometry's scratch set, as its placement takes it.
	sp := scratchPlanOf(p)
	if k := geoOf(p); k != (geoKey{}) {
		g.geoUsed = true
		g.useGeom(k)
		defer g.useGeom(geoKey{})
	}
	if r := g.planConflict(sp); r != "" {
		return r
	}
	if g.bs == nil {
		g.initKVCap(p)
		g.shapeChanged()
		if g.bs = g.initScratch(sp, 1); g.bs == nil {
			return "its scratch does not build here: " + g.LastErr
		}
		g.reserveScratch(sp, 0)
	} else if want := g.bs.p; planUnion(&want, sp) {
		g.dropGraph()
		if !g.rebuildScratch(&want) {
			return "its scratch does not build here: " + g.LastErr
		}
	}
	kp := g.kvPages()
	geom := g.kvGeomOf(p)
	was := g.formAs
	g.formAs = 1 + poolCode(geom.pool)
	defer func() { g.formAs = was }()
	defer g.codePools(kp, l, p, geom, ph)()
	if l.kvSrc == li && (!l.linear || l.withAttn) {
		if l.win > 0 {
			kp.chunked = l.chunked
		}
		if c, ok := geom.convOf(kp.p); ok {
			if err := g.formConv(c); err != nil {
				return err.Error()
			}
		}
		for _, k := range p.Graph.KeptHistories() {
			if err := g.formGeomConv(keptGeom(k, geom.pool), kp.p); err != nil {
				return err.Error()
			}
		}
	}
	if g.layers == nil {
		g.layers = map[int]*layer{}
	}
	g.layers[li] = l
	g.layersHi = max(g.layersHi, li+1)
	defer delete(g.layers, li)
	g.codeOnly = true
	defer func() { g.codeOnly = false }()
	if err := g.blockServes(l, li, &g.bs.p, g.bs, false); err != nil {
		return fmt.Sprintf("the composer does not serve it here (%v)", err)
	}
	for _, w := range []int{g.promptW, g.stepW} {
		if w > 0 && g.bbs[w] == nil {
			g.prepBatch(w)
		}
	}
	room := map[*blockScratch]bool{}
	for _, bb := range g.bbs {
		room[bb] = bb.instNoRoom
		bb.instNoRoom = false
	}
	defer func() {
		for bb, was := range room {
			bb.instNoRoom = was
		}
	}()
	// A set this composing built has its step's tables formed here, as a
	// placement forms them, not at the first block moved onto it.
	g.prewarmComposedTables()
	return g.prewarmComposedBlock(li, false)
}

// codeLayer is block li as plan p states it, holding none of its weights:
// each matrix its graph binds in the format p states, each vector and pool
// on buffer ph, which nothing launches. nil and why where p states no block
// formed so here: an input's, whose set is built for its pictures' rows when
// it is placed. Callers hold g.mu.
func (g *devTier) codeLayer(li int, p *nn.LayerPlan, ph backend.Buf) (*layer, string) {
	s := p.Spec
	switch {
	case s == nil || p.Graph == nil:
		return nil, "no stated block"
	case p.NonCausal:
		return nil, "a non-causal block: its set is built for its pictures' rows when it is placed"
	}
	l := &layer{windowed: p.Windowed, geo: geoOf(p), vFromK: p.VFromK, graph: p.Graph, cut: p.Cut, ok: true, kvSrc: li}
	l.share, l.shareK, l.shareW = splitShareOf(p.Graph)
	l.win, l.chunked = p.Graph.AttendWindow()
	l.linear = p.Recurrent.Keeps()
	l.speculates = l.linear && p.Speculates
	l.recS, l.recC = p.Recurrent.StateLen, p.Recurrent.ConvState
	l.withAttn = l.linear && graphAttends(p.Graph)
	l.noRuns = p.Graph.AttendNoRuns()
	l.rowWins = p.Graph.ReadsRowWindows()
	l.noFFN = p.NoFFN
	l.mla = p.MLA()
	l.wide = p.NStreams > 1 || expertsOwnWidth(p.Graph, p.NEmbd)
	l.kvMore = p.Graph.ReadsMore()
	if h := p.Graph.ReadsHistoryOf(); h >= 0 {
		l.kvSrc = h
		l.rgeom, l.rtail = g.kvGeomOf(p), historyTail(p.Graph)
	}
	l.rkept, l.rbound = s.Hists, s.Bound
	if len(s.Tables) > 0 {
		gs, err := rowTableGathers(p.Graph, nn.RowTableRoles(s.Tables))
		if err != nil {
			return nil, err.Error()
		}
		for _, tg := range gs {
			i := slices.IndexFunc(s.Tables, func(t nn.RowTable) bool { return t.Entry.Role == tg.role })
			if i < 0 {
				continue
			}
			typ, ok := s.Formats[tg.role]
			if !ok {
				return nil, fmt.Sprintf("the row table %v stated in no format", tg.role)
			}
			nt := &rowTable{role: tg.role, typ: typ, rowBytes: s.Tables[i].RowBytes, col: make([]int, len(tg.cols))}
			for c, f := range tg.cols {
				j := slices.IndexFunc(nt.ranges, func(r rowRange) bool { return r.from == f })
				if j < 0 {
					nt.ranges = append(nt.ranges, rowRange{from: f})
					j = len(nt.ranges) - 1
				}
				nt.col[c] = j
			}
			l.rowTabs = append(l.rowTabs, nt)
		}
	}
	for _, o := range p.Graph.Ops {
		for _, w := range o.Weight {
			if rowTableOf(l.rowTabs, w.Role) != nil || l.roleWeight(w.Role) != nil || l.roleVector(w.Role) != nil {
				continue
			}
			if q, ok := planQuant(p, w.Role); ok && w.Rows > 0 {
				n := w.Rows
				if jlm.ExpertBank(w.Role) {
					n *= max(p.NExpert, 1)
				}
				l.mats = append(l.mats, roleRes{role: w.Role, r: &resident{t: q, nrows: n, k: w.K, ok: true}})
				continue
			}
			l.vecs = append(l.vecs, roleBuf{role: w.Role, buf: ph})
		}
	}
	if l.linear {
		l.pool = &recPool{s: [2]backend.Buf{ph, ph}, c: [2]backend.Buf{ph, ph}}
	}
	return l, ""
}

// codePools lays on kp the pools block l binds that the device holds none
// of, at the geometry plan p states and on buffer ph: its history and the
// histories kept past its rows, and the other blocks' it reads. The func it
// returns takes them away. Callers hold g.mu.
func (g *devTier) codePools(kp *kvPool, l *layer, p *nn.LayerPlan, geom kvGeom, ph backend.Buf) func() {
	var keys []int
	hists := maps.Clone(kp.hists)
	add := func(key int, eg kvGeom) {
		if kp.layers[key] != nil {
			return
		}
		pl := &kvLayerPool{geom: eg, k: ph, v: ph, tab: ph, n: 1, win: l.win, chunked: l.chunked, tail: historyTail(p.Graph)}
		// A latent history holds its values in its keys: no V buffer.
		if eg.mla {
			pl.v = nil
		}
		kp.layers[key] = pl
		keys = append(keys, key)
		if h := keyHist(key); h > 0 {
			kp.hists[keyBlock(key)] = max(kp.hists[keyBlock(key)], h+1)
		}
	}
	if !l.linear || l.withAttn {
		key0 := g.viewKey(l.kvSrc)
		add(key0, geom)
		for _, k := range p.Spec.Hists {
			add(histKey(key0, k.Hist), keptGeom(k, geom.pool))
		}
		for j, r := range l.kvMore {
			if j >= len(p.Spec.Bound) {
				break
			}
			b := p.Spec.Bound[j]
			eg := keptGeom(b, geom.pool)
			if r.Hist == 0 {
				eg = kvGeom{kvRow: b.Width, mla: b.ValuesInKeys, pool: geom.pool}
			}
			add(histKey(g.viewKey(r.Block), r.Hist), eg)
		}
	}
	return func() {
		for _, k := range keys {
			delete(kp.layers, k)
		}
		kp.hists = hists
	}
}

// boundAsFormed is sv, a part formed from block li's plan (composeCode),
// now the block is placed here: kept where the block's own bindings, which
// build makes, ask the composer for the form the plan's did, and otherwise
// formed again at this placement, the plan's parts of the block dropped and
// CodeWhy saying how they differed. Callers hold g.mu.
func (g *devTier) boundAsFormed(li int, sk servedKey, sv *servedPart, build func() (composedPart, error)) (*servedPart, error) {
	sl, err := build()
	diff := ""
	if err != nil {
		diff = err.Error()
	} else {
		diff = sv.formed.askDiff(&sl)
	}
	if diff == "" {
		g.eachLane(func(o *lane) {
			if v := o.served[sk]; v != nil {
				v.plan = false
			}
		})
		return sv, nil
	}
	if !g.prewarming {
		g.fail(fmt.Sprintf("the composed %s of a block formed from its plan binds otherwise than the block placed: a step composes nothing", sk.kind))
		return nil, fmt.Errorf("%s", g.LastErr)
	}
	g.CodeReformed++
	if g.codeWhy == nil {
		g.codeWhy = map[int]string{}
	}
	g.codeWhy[li] = fmt.Sprintf("its %s formed from its plan formed again at its placement: %s", sk.kind, diff)
	g.dropServed(sk.graph)
	return g.servedFor(sk, build)
}

// askDiff is the first way part o asks the composer for another form than
// sl did -- its formats, pages, row tables, histories, step, rotaries, or a
// table bound where sl bound none or none where sl bound one -- "" where it
// asks for the same.
func (sl *composedPart) askDiff(o *composedPart) string {
	switch {
	case sl.kind != o.kind || sl.part != o.part || sl.marks != o.marks || sl.apart != o.apart:
		return "its part"
	case sl.history != o.history:
		return fmt.Sprintf("its history %+v, the plan's %+v", o.history, sl.history)
	case !slices.Equal(sl.more, o.more) || !slices.Equal(sl.bound, o.bound):
		return fmt.Sprintf("the histories it reads %+v %+v, the plan's %+v %+v", o.more, o.bound, sl.more, sl.bound)
	case sl.keys != o.keys || sl.page != o.page || sl.context != o.context || sl.seqs != o.seqs:
		return "its step"
	case !maps.Equal(sl.formats, o.formats):
		return fmt.Sprintf("its formats %v, the plan's %v", o.formats, sl.formats)
	case !maps.Equal(sl.paged, o.paged) || !slices.Equal(sl.tableRoles(), o.tableRoles()):
		return "its pages or row tables"
	case !slices.EqualFunc(sl.rotaries, o.rotaries, sameRotary):
		return "its rotaries"
	}
	for k, v := range sl.tables {
		if (v != nil) != (o.tables[k] != nil) {
			return fmt.Sprintf("table %+v bound %v, by the plan %v", k, o.tables[k] != nil, v != nil)
		}
	}
	for k, v := range o.tables {
		if (v != nil) != (sl.tables[k] != nil) {
			return fmt.Sprintf("table %+v bound %v, by the plan %v", k, v != nil, sl.tables[k] != nil)
		}
	}
	return ""
}

func sameRotary(a, b graph.Rotary) bool {
	return a.NRot == b.NRot && a.Base == b.Base && a.Freqs == b.Freqs && a.Grid == b.Grid && a.Merge == b.Merge &&
		a.Window == b.Window && a.Lead == b.Lead && a.Origin == b.Origin && slices.Equal(a.Axes, b.Axes)
}

// planQuant is the format the device holds role r of plan p's block in, as
// p states it.
func planQuant(p *nn.LayerPlan, r jlm.Role) (layout.Quant, bool) {
	f, ok := p.Spec.Formats[r]
	if !ok {
		return 0, false
	}
	t, ok := jlm.SourceType(f)
	if !ok {
		return 0, false
	}
	q, ok := quantOf(t)
	if back, known := jlmType(q); !ok || !known || back != f {
		return 0, false
	}
	return q, true
}

// ownInst says a part of key sk holds an instance of its own: a prompt
// part's is its scratch's (promptInst), a form over passes is laid on its
// scratch's arena (streamPart), and a part the rows calls run takes theirs
// (rowsInst).
func ownInst(sk servedKey) bool { return sk.kind != nn.PartPrompt && !sk.stream && !sk.onRows }

// refill makes bare part sv of key sk its buffers again: its instance here,
// and its scratches' prompt instances where its placement asks for them
// (promptInst). Callers hold g.mu.
func (g *devTier) refill(sk servedKey, sv *servedPart) error {
	if g.capturing {
		return errServedCold
	}
	if ownInst(sk) {
		in, err := g.instance(sv.f)
		if err != nil {
			err = fmt.Errorf("the composed %s: %w", sk.kind, err)
			g.fail(err.Error())
			return err
		}
		sv.inst = in
	}
	sv.bare = false
	if g.prewarming {
		g.PartsRefilled++
	} else {
		g.RefilledAtStep++
	}
	return nil
}

// bareServed lets go of the buffers of every lane's parts whose key in
// says the device holds no block or head they serve, each part's form and
// bindings kept: a part's instance, and each scratch's prompt instance of a
// form no part left holding buffers launches, with an arena no prompt
// instance is laid on any more. Callers hold g.mu and drop the graph.
func (g *devTier) bareServed(in func(servedKey) bool) {
	bared := map[*partForm]bool{}
	g.eachLane(func(l *lane) {
		for sk, sv := range l.served {
			if sv == nil || !in(sk) {
				continue
			}
			if i := sv.inst; i != nil {
				i.free()
				g.refund(i.bytes)
				g.instBytes -= i.bytes
				sv.inst = nil
			}
			sv.bare = true
			bared[sv.f] = true
		}
	})
	if len(bared) == 0 {
		return
	}
	// A form is shared by the parts of every key the composer forms alike.
	g.eachLane(func(l *lane) {
		for _, sv := range l.served {
			if sv != nil && !sv.bare {
				delete(bared, sv.f)
			}
		}
	})
	drop := func(bs *blockScratch) {
		if bs == nil {
			return
		}
		dropped := false
		for f := range bs.prompt {
			if bared[f] {
				g.dropPromptInst(bs, f)
				dropped = true
			}
		}
		if dropped && len(bs.prompt) == 0 {
			g.freeArena(bs)
		}
	}
	g.eachLane(func(l *lane) {
		drop(l.bs)
		for _, b := range l.bbs {
			drop(b)
		}
		for _, s := range l.geoSets {
			drop(s.bs)
			for _, b := range s.bbs {
				drop(b)
			}
		}
	})
	g.placeGen.Add(1)
}

// idleKept says the card holds no block and no head and keeps, beside the
// model's code, the scratches and staging a block coming back runs on
// (dropIfEmpty): buffers no step reads, which another need takes before
// anything that runs (giveKept). Not while the device is in a submission or
// let its lock go in the middle of its own operation. Callers hold g.mu.
func (g *devTier) idleKept() bool {
	bs := g.lane0.bs
	return g.codeHeld && len(g.layers) == 0 && (bs == nil || bs.head == nil) &&
		g.scratch+g.instBytes > 0 && !g.inSub && !g.prologueHeld && !g.lentLock
}

// giveKept lets go of what a card holding no block keeps for the blocks that
// come back (idleKept): the parts' buffers, every scratch and the staging,
// and the history conversions' staging. The forms stay, and the marks arena
// the kept rotary tables read. The next block placed builds them again, as
// on a card that never held one, and forms its conversions' staging again
// (formConv). Callers hold g.mu.
func (g *devTier) giveKept() {
	d := g.dv
	d.dropGraph()
	d.dropHeadParts()
	d.bareServed(func(servedKey) bool { return true })
	d.dropAllScratch()
	d.unstageConvs()
	d.codeBytes = 0
	d.KeptGiven++
}
