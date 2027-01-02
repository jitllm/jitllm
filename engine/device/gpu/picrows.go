package gpu

import (
	"fmt"
	"slices"
	"unsafe"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// Rows apart from any block's step (nn.ComposedRows, nn.RowsPart): a
// chained run's block over its input's rows, a prediction block's entry
// over its tokens and the trunk's hidden rows (nn.ComposedMTP), graphs of
// generic ops the model states, formed by the composer and run on the card
// holding the highest block, in a submission of their own, the rows
// uploaded and read back. The weights are held for the model as the head
// is, at no block's slot; a call forms nothing past the first.

// rowsState is a card's rows parts: the weights and vectors it holds of
// them, the buffers a call binds, and the call a submission runs.
type rowsState struct {
	w map[resKey]*resident
	v map[rowsVec]backend.Buf
	// users counts the placements holding each graph's part (PrepRows,
	// ReleaseRows); held is what each formed part holds of w and v.
	users map[*graph.Graph]int
	held  map[*graph.Graph]rowsHeld
	// in, out, req, pos and tok are a call's rows, its request, its
	// positions and its rows' tokens, each of size bytes; more holds the
	// values a call reads past its first, moreN their sizes (a chained
	// block's skip and its grouping bounds).
	in, out, req, pos, tok      backend.Buf
	inN, outN, reqN, posN, tokN int
	more                        []backend.Buf
	moreN                       []int
	// call is the call's live rows, its one word written from callW at every
	// call (composer.TableCall).
	call  backend.Buf
	callN int
	callW [1]uint32
	// busy is a rows part being formed or called, whose buffers its room
	// was counted beside (giveRowsCalls).
	busy bool
	// scr holds the rows parts' instances, one a form, their passing
	// buffers laid on its one arena (partArena): the calls run one after
	// another, so every part's share them (rowsInst).
	scr                         *blockScratch
	sv                          *servedPart
	inst                        *partInst
	inB, outB, reqB, posB, tokB []byte
	moreB                       [][]byte
	// kind is what the call is counted as (nn.RowsPart.Kind).
	kind nn.Part
	err  error
	to   launchTo
	lc   launcher
	fn   func(backend.Session)
	// at is the view the call is the session of (see embRead.at).
	at   *devTier
	ins  []backend.Buf
	outs [1]backend.Buf
}

// RunRows runs p over live rows on the card holding the highest block, in
// (a value of the graph's inputs in order, the first at most p.Rows rows)
// from the host and out read back, req the request's words, pos the
// positions' and toks the rows' tokens (nil for none); false where the card
// does not, its reason counted (Stats.Steps).
func (g *GPU) RunRows(p *nn.RowsPart, live int, req, pos, toks []uint32, out []float32, in ...[]float32) bool {
	return g.runRows(0, p, live, req, pos, toks, out, in...)
}

// runRows is RunRows in session sid's view of the card.
func (g *GPU) runRows(sid uint64, p *nn.RowsPart, live int, req, pos, toks []uint32, out []float32, in ...[]float32) bool {
	d := g.rowsDevice(sid, p)
	if d == nil {
		return false
	}
	v := d.as(sid)
	if v == nil {
		return false
	}
	defer v.done()
	return v.RunRows(p, live, req, pos, toks, out, in...)
}

// RunRows is nn.RowsRunner under this session's device locks.
func (s *gpuSession) RunRows(p *nn.RowsPart, live int, req, pos, toks []uint32, out []float32, in ...[]float32) bool {
	defer s.leave(s.enter())
	return s.g.runRows(s.sid, p, live, req, pos, toks, out, in...)
}

// PrepRows forms p on the card it names, else the card holding its block
// (rowsDevice), naming that card in p.On, its tensors and a call's buffers
// held: at a placement, so no call forms it.
func (g *GPU) PrepRows(p *nn.RowsPart) bool {
	return g.prepRows(0, p)
}

// prepRows is PrepRows in session sid's view of the card.
func (g *GPU) prepRows(sid uint64, p *nn.RowsPart) bool {
	d := g.rowsDevice(sid, p)
	if d == nil {
		return false
	}
	v := d.as(sid)
	if v == nil {
		return false
	}
	defer v.done()
	if !v.PrepRows(p) {
		return false
	}
	if p.On == "" {
		p.On = d.label()
	}
	return true
}

// ReleaseRows lets one PrepRows of p go on every card holding it.
func (g *GPU) ReleaseRows(p *nn.RowsPart) {
	g.mu.Lock()
	devs := slices.Clone(g.devs)
	g.mu.Unlock()
	for _, d := range devs {
		d.ReleaseRows(p)
	}
}

// AskRows asks each card the parts of ps run on for their forms side by side,
// holding nothing (nn.RowsAsker): the PrepRows after find them made.
func (g *GPU) AskRows(ps []*nn.RowsPart) {
	g.askRows(0, ps)
}

// AskRows is GPU.AskRows under this session's device locks.
func (s *gpuSession) AskRows(ps []*nn.RowsPart) {
	defer s.leave(s.enter())
	s.g.askRows(s.sid, ps)
}

// askRows is AskRows in session sid's view of the cards.
func (g *GPU) askRows(sid uint64, ps []*nn.RowsPart) {
	ds, on := g.rowsOn(sid, ps)
	for i, d := range ds {
		if v := d.as(sid); v != nil {
			v.askRows(on[i])
			v.done()
		}
	}
}

// rowsOn is each card a part of ps runs on in session sid's view
// (rowsDevice), with the parts it runs.
func (g *GPU) rowsOn(sid uint64, ps []*nn.RowsPart) ([]*devTier, [][]*nn.RowsPart) {
	var ds []*devTier
	var on [][]*nn.RowsPart
	for _, p := range ps {
		d := g.rowsDevice(sid, p)
		if d == nil {
			continue
		}
		i := slices.Index(ds, d)
		if i < 0 {
			ds, on, i = append(ds, d), append(on, nil), len(ds)
		}
		on[i] = append(on[i], p)
	}
	return ds, on
}

// askRows asks the composer for each width of each of ps side by side,
// holding nothing.
func (g *devTier) askRows(ps []*nn.RowsPart) {
	g.mu.Lock()
	defer g.mu.Unlock()
	n0 := g.composerRuns()
	g.askAhead(func() { g.askRowsForms(ps) })
	g.FormedAhead += g.composerRuns() - n0
	g.RowsFormedLate += g.composerRuns() - n0
}

// askRowsForms asks, inside a walk ahead (askAhead), for the form of each
// width of each of ps the card forms: their tensors are not on the card
// yet, so each form is asked by the formats servedRows binds them in
// (rowsFormats). It returns the forms it asked for. Callers hold g.mu.
func (g *devTier) askRowsForms(ps []*nn.RowsPart) int {
	was := g.prewarming
	g.prewarming = true
	defer func() { g.prewarming = was }()
	defer func() { g.ahead.rowsAsk = false }()
	n := 0
	for _, p := range ps {
		if rowsRefused(p) != "" {
			continue
		}
		formats, ok := rowsFormats(p)
		if !ok {
			continue
		}
		for _, w := range rowsWidths(p) {
			sk := servedKey{kind: p.Kind(), graph: p.Graph, rows: w, onRows: true}
			if g.served[sk] != nil {
				continue
			}
			g.ahead.rowsKey, g.ahead.rowsAsk = sk, true
			g.servedFor(sk, func() (composedPart, error) {
				return composedPart{kind: sk.kind, graph: p.Graph, formats: formats, apart: true}, nil
			})
			n++
		}
	}
	return n
}

// rowsRefused is why a card forms no part p, which PrepRows states; "" for
// none.
func rowsRefused(p *nn.RowsPart) string {
	if len(p.Graph.In) == 0 {
		return "the rows part reads no rows a call hands the card, only the call's words"
	}
	return ""
}

// rowsFormats is the format servedRows binds each tensor of p in, read from
// p alone; false where one has none, which PrepRows states.
func rowsFormats(p *nn.RowsPart) (map[jlm.Role]jlm.Type, bool) {
	fs := map[jlm.Role]jlm.Type{}
	for _, o := range p.Graph.Ops {
		for _, b := range o.Weight {
			if w, ok := p.Weights[b.Role]; ok {
				q, ok := quantOf(w.T)
				if !ok {
					return nil, false
				}
				if fs[b.Role], ok = jlmType(q); !ok {
					return nil, false
				}
				continue
			}
			if len(p.Vectors[b.Role]) == 0 {
				return nil, false
			}
			fs[b.Role] = jlm.TypeF32
		}
	}
	return fs, true
}

// ReleaseRows is GPU.ReleaseRows under this session's device locks.
func (s *gpuSession) ReleaseRows(p *nn.RowsPart) {
	defer s.leave(s.enter())
	s.g.ReleaseRows(p)
}

// PrepRows is GPU.PrepRows under this session's device locks.
func (s *gpuSession) PrepRows(p *nn.RowsPart) bool {
	defer s.leave(s.enter())
	return s.g.prepRows(s.sid, p)
}

// PrepRows is GPU.PrepRows on this card. A part whose calls take rows of
// their own (RowsPart.First) makes its call's buffers and instance at a
// call, at the width the call takes, and gives them back where the card
// wants room (giveRowsCalls): the placement holds none of them. Any other
// part makes them here, where its room is found.
func (g *devTier) PrepRows(p *nn.RowsPart) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	defer g.scratchWin().close()
	if why := rowsRefused(p); why != "" {
		g.fail(why)
		return false
	}
	g.rows.busy = true
	defer g.rows.idle()
	gr := p.Graph
	ws := rowsWidths(p)
	inW, outW := gr.Values[gr.In[0]].Width, gr.Values[gr.Out[0]].Width
	in, out, req, pos, tok := 4*p.Rows*inW, 4*max(p.Rows, outRows(p, p.Rows))*outW, 4*(composer.RequestRows+p.Rows), 4*(p.Rows+1), 4*p.Rows
	if p.First > 0 {
		in, out = 4, 4
	}
	if !g.rowsRoom(g.partNeed(p) + g.rowsGrowth(in, out, req, pos, tok)) {
		return false
	}
	rs := &g.rows
	if rs.users == nil {
		rs.users = map[*graph.Graph]int{}
	}
	rs.users[gr]++
	was := g.prewarming
	g.prewarming = true
	defer func() { g.prewarming = was }()
	// The buffers are made where their room was found: the instance's
	// arena checks its own room after them, and counts them there.
	err := g.rowsBufs(in, out, req, pos, tok)
	for _, w := range ws {
		if err != nil {
			break
		}
		var sv *servedPart
		n0 := g.composerRuns()
		sv, err = g.servedRows(p, w)
		g.RowsFormedLate += g.composerRuns() - n0
		if err == nil {
			delete(g.rowsAhead, servedKey{kind: p.Kind(), graph: p.Graph, rows: w, onRows: true})
		}
		if err == nil && p.First == 0 {
			_, err = g.rowsInst(sv.f)
		}
	}
	if err != nil {
		// What the part made before the refusal goes with it.
		g.letRowsGo(p)
		g.fail("the composed picture rows: " + err.Error())
		return false
	}
	return true
}

// rowsHeld is what a formed rows part holds on the card: its tensors'
// residents and its vectors' keys.
type rowsHeld struct {
	res []*resident
	vec []rowsVec
}

// ReleaseRows lets one PrepRows of p go on this card: the last, its form,
// and each tensor and vector no other part holds, are given back, and the
// calls' buffers with the last part's. A part no placement formed here is
// left alone.
func (g *devTier) ReleaseRows(p *nn.RowsPart) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.letRowsGo(p)
}

// letRowsGo is ReleaseRows. Callers hold g.mu.
func (g *devTier) letRowsGo(p *nn.RowsPart) {
	rs := &g.rows
	gr := p.Graph
	if rs.users[gr] == 0 {
		return
	}
	if rs.users[gr]--; rs.users[gr] > 0 {
		return
	}
	delete(rs.users, gr)
	defer g.scratchWin().close()
	g.dropServed(gr)
	g.dropRowsInsts(false)
	h := rs.held[gr]
	delete(rs.held, gr)
	other := func(f func(rowsHeld) bool) bool {
		for _, o := range rs.held {
			if f(o) {
				return true
			}
		}
		return false
	}
	for _, r := range h.res {
		if other(func(o rowsHeld) bool { return slices.Contains(o.res, r) }) {
			continue
		}
		for k, v := range rs.w {
			if v == r {
				delete(rs.w, k)
			}
		}
		for k, v := range g.res {
			if v == r {
				delete(g.res, k)
			}
		}
		if r.ok {
			g.refund(r.bytes())
			g.freeResident(r)
		}
	}
	for _, k := range h.vec {
		if other(func(o rowsHeld) bool { return slices.Contains(o.vec, k) }) {
			continue
		}
		if b, ok := rs.v[k]; ok {
			b.Free()
			delete(rs.v, k)
		}
	}
	if len(rs.users) == 0 && len(rs.held) == 0 {
		g.closeRows()
	}
}

// bytes is what the rows calls hold on the card: their buffers, and their
// forms' instances and arena.
func (rs *rowsState) bytes() uint64 {
	n := uint64(rs.inN + rs.outN + rs.reqN + rs.posN + rs.tokN + rs.callN)
	for _, m := range rs.moreN {
		n += uint64(m)
	}
	if bs := rs.scr; bs != nil {
		for _, in := range bs.prompt {
			n += in.bytes
		}
		if bs.arena != nil {
			for _, m := range bs.arena.n {
				n += uint64(m)
			}
		}
	}
	return n
}

func (rs *rowsState) idle() { rs.busy = false }

// giveRowsCalls gives back what the rows calls hold between calls -- their
// rows' buffers and their forms' instances and arena -- where room is
// wanted: the next call makes them again at its width, composing nothing.
// The request's, positions' and tokens' buffers stay, bound in the forms'
// tables. Nothing goes while a rows part is formed or called. Callers hold
// g.mu, outside a submission.
func (g *devTier) giveRowsCalls() {
	rs := &g.rows
	if rs.busy {
		return
	}
	if rs.bytes() > uint64(rs.reqN+rs.posN+rs.tokN+rs.callN) {
		g.RowsCallsGiven++
	}
	g.dropRowsInsts(true)
	for _, b := range [...]*backend.Buf{&rs.in, &rs.out} {
		if *b != nil {
			(*b).Free()
			*b = nil
		}
	}
	rs.inN, rs.outN = 0, 0
	for j := range rs.more {
		if rs.more[j] != nil {
			rs.more[j].Free()
			rs.more[j] = nil
		}
		rs.moreN[j] = 0
	}
}

// rowsWidths is each width p is formed at: First, doubled, to Rows, or Rows
// alone. A graph stating a grid of its own (graph.Value.Rows) is formed at
// Rows alone: the grid was stated at the most rows a call takes, and an op
// over it reads and writes its rows whatever the step's (a fold of 120000
// rows into 30000), so a form at fewer rows would hold the rows feeding it
// short.
func rowsWidths(p *nn.RowsPart) []int {
	if p.First <= 0 || p.First >= p.Rows || statesGrid(p.Graph) {
		return []int{p.Rows}
	}
	var ws []int
	for w := p.First; ; w = min(2*w, p.Rows) {
		ws = append(ws, w)
		if w >= p.Rows {
			return ws
		}
	}
}

// statesGrid says a value of g has rows of its own.
func statesGrid(g *graph.Graph) bool {
	for _, v := range g.Values {
		if v.Rows > 0 {
			return true
		}
	}
	return false
}

// rowsWidth is the width a call of live rows of p takes: the smallest it is
// formed at that holds them.
func rowsWidth(p *nn.RowsPart, live int) int {
	if p.First <= 0 || p.First >= p.Rows || statesGrid(p.Graph) {
		return p.Rows
	}
	w := p.First
	for w < live && w < p.Rows {
		w = min(2*w, p.Rows)
	}
	return w
}

// outRows is the rows p writes over live rows: its output's own where the
// graph states a grid of them, else live.
func outRows(p *nn.RowsPart, live int) int {
	if r := p.Graph.Values[p.Graph.Out[0]].Rows; r > 0 {
		return r
	}
	return live
}

// RunRows is GPU.RunRows on this card.
func (g *devTier) RunRows(p *nn.RowsPart, live int, req, pos, toks []uint32, out []float32, in ...[]float32) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	defer g.scratchWin().close()
	g.rows.busy = true
	defer g.rows.idle()
	kind := p.Kind()
	wd := rowsWidth(p, live)
	sv, err := g.servedRows(p, wd)
	if err != nil {
		g.fail("the composed picture rows: " + err.Error())
		g.Steps.Decline(kind, partNotFormed)
		return false
	}
	gr := p.Graph
	on := outRows(p, live)
	if gr.Values[gr.Out[0]].Rows > 0 {
		// A grid's rows read back are the caller's to name, as many as out
		// holds: those its live rows reach.
		on = min(on, len(out)/max(gr.Values[gr.Out[0]].Width, 1))
	}
	if live > p.Rows || len(in) != len(gr.In) || len(in[0]) > p.Rows*gr.Values[gr.In[0]].Width ||
		len(out) < on*gr.Values[gr.Out[0]].Width || len(toks) > p.Rows {
		g.fail(fmt.Sprintf("the composed picture rows: %d live rows of the %d the form holds, in %d values of its %d",
			live, p.Rows, len(in), len(gr.In)))
		g.Steps.Decline(kind, partCaller)
		return false
	}
	rs := &g.rows
	inW, outW := gr.Values[gr.In[0]].Width, gr.Values[gr.Out[0]].Width
	// The request is as long as the call hands it: a chained block reads
	// each live row's key range past a word a row (OpRowsAttend's Offset).
	bin, bout, breq, bpos, btok := 4*wd*inW, 4*max(wd, on)*outW, 4*max(composer.RequestRows+p.Rows, len(req)), 4*(p.Rows+1), 4*p.Rows
	if !g.rowsRoom(g.rowsGrowth(bin, bout, breq, bpos, btok) + g.moreGrowth(p, in)) {
		g.Steps.Decline(kind, partNoRoom)
		return false
	}
	if err := g.rowsBufs(bin, bout, breq, bpos, btok); err != nil {
		g.fail("the composed picture rows: " + err.Error())
		g.Steps.Decline(kind, partNoRoom)
		return false
	}
	if err := g.moreBufs(p, in); err != nil {
		g.fail("the composed picture rows: " + err.Error())
		g.Steps.Decline(kind, partNoRoom)
		return false
	}
	inst, err := g.rowsInst(sv.f)
	if err != nil {
		g.fail("the composed picture rows: " + err.Error())
		g.Steps.Decline(kind, partNoRoom)
		return false
	}
	rs.bindTables(sv)
	// The call's rows choose its codes and size their launches: a code
	// combining across threads is held to them by its launch alone.
	sv.rows = live
	rs.sv, rs.inst, rs.kind = sv, inst, kind
	rs.inB, rs.outB = f32b(in[0]), f32b(out[:on*outW])
	for j, x := range in[1:] {
		rs.moreB[j] = f32b(x)
	}
	rs.reqB, rs.posB, rs.tokB = u32b(req), u32b(pos), u32b(toks)
	rs.callW[0] = uint32(live)
	rs.err = nil
	rs.lc = launcher{to: &rs.to, err: &rs.err}
	rs.at = g
	if rs.fn == nil {
		rs.fn = rs.session
	}
	g.dev.Session(rs.fn)
	err = rs.err
	rs.sv, rs.inst, rs.inB, rs.outB, rs.reqB, rs.posB, rs.tokB, rs.err, rs.at = nil, nil, nil, nil, nil, nil, nil, nil, nil
	clear(rs.moreB)
	if err != nil {
		g.fail("the composed picture rows: " + err.Error())
		return false
	}
	return true
}

// session runs the call's rowsSession on the view that made it.
func (rs *rowsState) session(s backend.Session) { rs.at.rowsSession(s) }

// rowsSession is RunRows' submission: the rows and words written, the
// form run, its rows read back.
func (g *devTier) rowsSession(s backend.Session) {
	rs := &g.rows
	if rs.err = s.Write(rs.in, rs.inB); rs.err != nil {
		return
	}
	if len(rs.reqB) > 0 {
		if rs.err = s.Write(rs.req, rs.reqB); rs.err != nil {
			return
		}
	}
	if len(rs.posB) > 0 {
		if rs.err = s.Write(rs.pos, rs.posB); rs.err != nil {
			return
		}
	}
	if len(rs.tokB) > 0 {
		if rs.err = s.Write(rs.tok, rs.tokB); rs.err != nil {
			return
		}
	}
	if rs.err = s.Write(rs.call, u32b(rs.callW[:])); rs.err != nil {
		return
	}
	for j, b := range rs.moreB {
		if len(b) == 0 {
			continue
		}
		if rs.err = s.Write(rs.more[j], b); rs.err != nil {
			return
		}
	}
	rs.to.s = s
	defer rs.to.leave()
	rs.ins[0], rs.outs[0] = rs.in, rs.out
	for j := range rs.moreB {
		rs.ins[1+j] = rs.more[j]
	}
	if err := rs.sv.runAs(g, &rs.lc, rs.inst, rs.kind, rs.ins[:1+len(rs.moreB)], rs.outs[:]); err != nil {
		rs.err = err
		return
	}
	rs.err = s.Read(rs.out, rs.outB)
}

// moreBufs holds a call's buffers for the values past its first at the
// bytes in holds of each, grown where one is short, and sizes the call's
// slices to the values it reads. The slices grow only where a wider call
// arrives, so a warm call of the same shape allocates nothing.
func (g *devTier) moreBufs(p *nn.RowsPart, in [][]float32) error {
	rs := &g.rows
	n := len(in) - 1
	// Each slice is grown against its own length: moreB is sized to the
	// call's values every call, so a shorter call leaves it shorter than the
	// buffers beside it.
	for len(rs.more) < n {
		rs.more = append(rs.more, nil)
	}
	for len(rs.moreN) < n {
		rs.moreN = append(rs.moreN, 0)
	}
	for len(rs.moreB) < n {
		rs.moreB = append(rs.moreB, nil)
	}
	rs.moreB = rs.moreB[:n]
	for len(rs.ins) < n+1 {
		rs.ins = append(rs.ins, nil)
	}
	for j, x := range in[1:] {
		want := moreWant(p, j, x)
		if rs.more[j] != nil && rs.moreN[j] >= want {
			continue
		}
		if rs.more[j] != nil {
			rs.more[j].Free()
			rs.more[j] = nil
		}
		b, err := g.alloc(want)
		if err != nil {
			return err
		}
		g.poisonBuf(b, want)
		rs.more[j], rs.moreN[j] = b, want
	}
	return nil
}

// rowsBufs holds the call's buffers at the sizes given, each grown where
// it is short.
func (g *devTier) rowsBufs(in, out, req, pos, tok int) error {
	for _, b := range g.rows.bufRows(in, out, req, pos, tok) {
		if *b.buf != nil && *b.n >= b.want {
			continue
		}
		if *b.buf != nil {
			(*b.buf).Free()
			*b.buf = nil
		}
		nb, err := g.alloc(b.want)
		if err != nil {
			return err
		}
		g.poisonBuf(nb, b.want)
		*b.buf, *b.n = nb, b.want
	}
	return nil
}

type rowsBufsRow struct {
	buf  *backend.Buf
	n    *int
	want int
}

// bufRows is each of the call's buffers beside the size asked of it.
func (rs *rowsState) bufRows(in, out, req, pos, tok int) [6]rowsBufsRow {
	return [...]rowsBufsRow{{&rs.in, &rs.inN, in}, {&rs.out, &rs.outN, out}, {&rs.req, &rs.reqN, req}, {&rs.pos, &rs.posN, pos}, {&rs.tok, &rs.tokN, max(tok, 4)},
		{&rs.call, &rs.callN, 4}}
}

// moreWant is the bytes the buffer of p's value 1+j holds for x: the
// value's stated grid where it has one.
func moreWant(p *nn.RowsPart, j int, x []float32) int {
	want := 4 * len(x)
	if v := p.Graph.Values[p.Graph.In[1+j]]; v.Rows > 0 {
		want = 4 * v.Rows * v.Width
	}
	return max(want, 4)
}

// grown is what making a buffer of want bytes in place of one of have
// adds to the card, the driver's rounding included.
func (g *devTier) grown(have, want int) uint64 {
	if have >= want {
		return 0
	}
	n := g.footprint(want)
	if have > 0 {
		n -= min(n, g.footprint(have))
	}
	return n
}

// rowsGrowth is what rowsBufs adds to the card at these sizes. Callers
// hold g.mu.
func (g *devTier) rowsGrowth(in, out, req, pos, tok int) uint64 {
	var n uint64
	for _, b := range g.rows.bufRows(in, out, req, pos, tok) {
		have := 0
		if *b.buf != nil {
			have = *b.n
		}
		n += g.grown(have, b.want)
	}
	return n
}

// moreGrowth is what moreBufs adds to the card for in. Callers hold g.mu.
func (g *devTier) moreGrowth(p *nn.RowsPart, in [][]float32) uint64 {
	rs := &g.rows
	var n uint64
	for j, x := range in[1:] {
		have := 0
		if j < len(rs.more) && rs.more[j] != nil {
			have = rs.moreN[j]
		}
		n += g.grown(have, moreWant(p, j, x))
	}
	return n
}

// partNeed is what forming p uploads that the rows do not hold yet: its
// weights and its vectors, at the driver's footprint. Callers hold g.mu.
func (g *devTier) partNeed(p *nn.RowsPart) uint64 {
	rs := &g.rows
	var n uint64
	seen := map[jlm.Role]bool{}
	for _, o := range p.Graph.Ops {
		for _, b := range o.Weight {
			if seen[b.Role] {
				continue
			}
			seen[b.Role] = true
			if w, ok := p.Weights[b.Role]; ok {
				n += g.rowsWeightNeed(w)
				continue
			}
			v := p.Vectors[b.Role]
			if _, held := rs.v[rowsVec{p.Graph.Block, p.Tap, b.Role}]; held || len(v) == 0 {
				continue
			}
			n += g.footprint(4 * len(v))
			if b.Rows > 1 && b.K > 0 && len(v) == b.Rows*b.K {
				n += g.rowsWeightNeed(nn.Weight{T: quant.F32, Data: f32b(v), Rows: b.Rows, K: b.K})
			}
		}
	}
	return n
}

// rowsWeightNeed is what holding w for the rows uploads, zero where they
// hold it. Callers hold g.mu.
func (g *devTier) rowsWeightNeed(w nn.Weight) uint64 {
	q, ok := quantOf(w.T)
	if !ok {
		return 0
	}
	data := w.Data
	if len(data) == 0 && w.Packed != nil {
		data = w.Packed.QS
	}
	if r, ok := g.rows.w[adhocKey(w.Entry, data, q, w.Rows, w.K)]; ok && r.ok {
		return 0
	}
	n, err := g.planesFootprint(q, w.Rows, w.K)
	if err != nil {
		return 0
	}
	return n
}

// rowsRoom makes room for the n bytes the rows are about to allocate,
// paging blocks out for it as a history's room is made, and holds it for
// the window's buffers; where there is none, the part does not fit and the
// CPU runs it. Callers hold g.mu, inside the window.
func (g *devTier) rowsRoom(n uint64) bool {
	if n == 0 {
		return true
	}
	if !g.roomOrReclaim(n) {
		g.fail(fmt.Sprintf("the rows part needs %d bytes on the card, %d of %d used", n, g.used, g.limit))
		return false
	}
	if err := g.winAhead(n); err != nil {
		g.fail("the composed picture rows: " + err.Error())
		return false
	}
	return true
}

// bindTables points sv's tables at the call's buffers, which a buffer
// grown since it was formed replaced.
func (rs *rowsState) bindTables(sv *servedPart) {
	sv.sl.tables[tableKey(composer.TableRequest)], sv.sl.tables[tableKey(composer.TablePos)] = rs.req, rs.pos
	sv.sl.tables[tableKey(composer.TableCall)], sv.sl.tables[tableKey(composer.TableTokens)] = rs.call, rs.tok
}

// servedRows is p's form on the card at rows rows, its weights and vectors
// held.
func (g *devTier) servedRows(p *nn.RowsPart, rows int) (*servedPart, error) {
	rs := &g.rows
	sk := servedKey{kind: p.Kind(), graph: p.Graph, rows: rows, onRows: true}
	if sv := g.served[sk]; sv != nil && rs.req != nil {
		rs.bindTables(sv)
		return sv, nil
	}
	formats := map[jlm.Role]jlm.Type{}
	weights := map[jlm.Role]*resident{}
	vectors := map[jlm.Role]backend.Buf{}
	for _, o := range p.Graph.Ops {
		for _, b := range o.Weight {
			if w, ok := p.Weights[b.Role]; ok {
				r, err := g.rowsWeight(p.File, w)
				if err != nil {
					return nil, fmt.Errorf("%v: %w", b.Role, err)
				}
				t, _ := jlmType(r.t)
				formats[b.Role], weights[b.Role] = t, r
				continue
			}
			v, ok := p.Vectors[b.Role]
			if !ok || len(v) == 0 {
				return nil, fmt.Errorf("the rows read %v, which the model hands no tensor of", b.Role)
			}
			buf, err := g.rowsVector(p, b.Role, v)
			if err != nil {
				return nil, fmt.Errorf("%v: %w", b.Role, err)
			}
			formats[b.Role], vectors[b.Role] = jlm.TypeF32, buf
			if b.Rows > 1 && b.K > 0 && len(v) == b.Rows*b.K {
				r, err := g.rowsWeight(p.File, nn.Weight{T: quant.F32, Data: f32b(v), Rows: b.Rows, K: b.K})
				if err != nil {
					return nil, fmt.Errorf("%v: %w", b.Role, err)
				}
				weights[b.Role] = r
			}
		}
	}
	if err := g.rowsBufs(4, 4, 4*(composer.RequestRows+p.Rows), 4*(p.Rows+1), 4*p.Rows); err != nil {
		return nil, err
	}
	sv, err := g.servedFor(sk, func() (composedPart, error) {
		return composedPart{kind: sk.kind, graph: p.Graph, formats: formats, weights: weights, vectors: vectors, apart: true,
			tables: map[composer.TableKey]backend.Buf{tableKey(composer.TableRequest): rs.req, tableKey(composer.TablePos): rs.pos,
				tableKey(composer.TableCall): rs.call, tableKey(composer.TableTokens): rs.tok}}, nil
	})
	if err != nil {
		return nil, fmt.Errorf("%v: %w", p.Kind(), err)
	}
	var h rowsHeld
	for _, r := range weights {
		h.res = append(h.res, r)
	}
	for role := range vectors {
		h.vec = append(h.vec, rowsVec{p.Graph.Block, p.Tap, role})
	}
	if rs.held == nil {
		rs.held = map[*graph.Graph]rowsHeld{}
	}
	rs.held[p.Graph] = h
	rs.bindTables(sv)
	return sv, nil
}

// rowsWeight is w held on the card for the picture rows, at no block's
// slot.
func (g *devTier) rowsWeight(f *jlm.File, w nn.Weight) (*resident, error) {
	rs := &g.rows
	data := w.Data
	if len(data) == 0 && w.Packed != nil {
		data = w.Packed.QS
	}
	if len(data) == 0 && w.Entry == nil {
		return nil, fmt.Errorf("no bytes")
	}
	q, ok := quantOf(w.T)
	if !ok {
		return nil, fmt.Errorf("format %v", w.T)
	}
	key := adhocKey(w.Entry, data, q, w.Rows, w.K)
	if r, ok := rs.w[key]; ok && r.ok {
		return r, nil
	}
	if _, ok := jlmType(q); !ok {
		return nil, fmt.Errorf("format %v has no container type", w.T)
	}
	if w.Entry != nil && f != nil && !f.InDense(w.Entry) {
		own, release, err := g.blockWeight(f, w)
		if err != nil {
			return nil, err
		}
		defer release()
		w, data = own, own.Data
	} else if w.Entry != nil {
		own, release, err := g.ownWeight(f, w)
		if err != nil {
			return nil, err
		}
		defer release()
		w = own
		if data = w.Data; len(data) == 0 && w.Packed != nil {
			data = w.Packed.QS
		}
	}
	r := g.resident(-1, 0, w.Entry, q, data, w.Rows, w.K, w.Packed)
	if r == nil || !r.ok {
		return nil, fmt.Errorf("not held: %s", g.LastErr)
	}
	if rs.w == nil {
		rs.w = map[resKey]*resident{}
	}
	rs.w[key] = r
	return r, nil
}

// rowsVec names a vector of the model: its block's, its tap's
// (nn.RowsPart.Tap) and its role, the role alone naming one in every block
// over rows of their own and every tap of an input.
type rowsVec struct {
	block, tap int
	role       jlm.Role
}

// rowsVector is part p's vector under r, v, uploaded for the rows once
// while the model holds the card: by its block, tap and role, which name
// one vector of the model, never by v's address, which a later instance's
// vector may take once this one's is gone.
func (g *devTier) rowsVector(p *nn.RowsPart, r jlm.Role, v []float32) (backend.Buf, error) {
	rs := &g.rows
	key := rowsVec{p.Graph.Block, p.Tap, r}
	if b, ok := rs.v[key]; ok {
		return b, nil
	}
	b, err := g.allocBytes(unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), 4*len(v)))
	if err != nil {
		return nil, err
	}
	if rs.v == nil {
		rs.v = map[rowsVec]backend.Buf{}
	}
	rs.v[key] = b
	return b, nil
}

// releaseRows gives back what the rows hold of the model: their weights'
// residents, and what closeRows frees. The buffers and vectors were charged
// as scratch (PrepRows and RunRows run in a scratch window), so they are
// freed in one too, which refunds them. Callers hold g.mu and drop the
// graph (dropServed).
func (g *devTier) releaseRows() {
	defer g.scratchWin().close()
	// A rows part's form binds the weights and vectors freed here: it goes
	// with them, never kept bare to be refilled over what they were.
	for gr := range g.rows.held {
		g.dropServed(gr)
	}
	for _, r := range g.rows.w {
		for k, v := range g.res {
			if v == r {
				delete(g.res, k)
			}
		}
		if r != nil && r.ok {
			g.refund(r.bytes())
			g.freeResident(r)
		}
	}
	g.closeRows()
}

// closeRows frees the picture rows' buffers and vectors; its weights are
// the residents' (freed with them).
func (g *devTier) closeRows() {
	g.dropRowsInsts(true)
	rs := &g.rows
	for _, b := range rs.bufRows(0, 0, 0, 0, 0) {
		if *b.buf != nil {
			(*b.buf).Free()
			*b.buf = nil
		}
		*b.n = 0
	}
	for j := range rs.more {
		if rs.more[j] != nil {
			rs.more[j].Free()
			rs.more[j] = nil
		}
		rs.moreN[j] = 0
	}
	for k, b := range rs.v {
		b.Free()
		delete(rs.v, k)
	}
	clear(rs.w)
	clear(rs.users)
	clear(rs.held)
}

// rowsInst is the rows calls' instance of form f, made where they hold
// none: one a form, shared by every part of it, its passing buffers laid on
// the arena every rows part's are (rowsState.scr). Callers hold g.mu.
func (g *devTier) rowsInst(f *partForm) (*partInst, error) {
	rs := &g.rows
	if rs.scr == nil {
		rs.scr = &blockScratch{}
	}
	if in := rs.scr.prompt[f]; in != nil {
		return in, nil
	}
	in, err := g.instanceOn(f, rs.scr)
	if err != nil {
		return nil, err
	}
	if rs.scr.prompt == nil {
		rs.scr.prompt = map[*partForm]*partInst{}
	}
	rs.scr.prompt[f] = in
	g.placeGen.Add(1)
	return in, nil
}

// dropRowsInsts gives back the rows calls' instance of each form no part
// launches any more, or of every form where all, and their arena with the
// last. Callers hold g.mu, with no call running.
func (g *devTier) dropRowsInsts(all bool) {
	bs := g.rows.scr
	if bs == nil {
		return
	}
	for f := range bs.prompt {
		if all || f.refs == 0 {
			g.dropPromptInst(bs, f)
		}
	}
	if len(bs.prompt) == 0 {
		if bs.arena != nil {
			g.freeArena(bs)
		}
		g.rows.scr = nil
	}
}

// rowsDevice is the card p names, nil where none attached has that name;
// where it names none, the card session sid runs p's block on, rowsTier
// where that is -1 or on no card. For a caller not holding g.mu.
func (g *GPU) rowsDevice(sid uint64, p *nn.RowsPart) *devTier {
	g.mu.Lock()
	defer g.mu.Unlock()
	if p.On != "" {
		d, err := g.device(p.On)
		if err != nil {
			g.rows.err = err.Error()
			return nil
		}
		return d
	}
	if p.Block >= 0 {
		if d := g.at(sid, p.Block); d != nil {
			return d
		}
	}
	return g.rowsTier()
}

// label is the name a placement names d by: the one -devices gave it, else
// its backend's and ordinal's.
func (d *devTier) label() string {
	if d.name != "" {
		return d.name
	}
	return d.canon
}

// rowsTier is the card a rows part runs on: the one holding the highest
// block, or the first the GPU holds where no block is placed (where the
// blocks run as forms over their rows). Callers hold g.mu.
func (g *GPU) rowsTier() *devTier {
	if d := g.tail(); d != nil {
		return d
	}
	if len(g.devs) > 0 {
		return g.devs[0]
	}
	return nil
}

// blockWeight is w, an entry of a block's page in f, read into this card's
// frames over f: the page held while the upload copies its planes, which
// release lets go.
func (g *devTier) blockWeight(f *jlm.File, w nn.Weight) (nn.Weight, func(), error) {
	fr, err := g.framesOf(f)
	if err != nil {
		return w, nil, err
	}
	e := w.Entry
	qn, dn, sn := f.SpanLen(e)
	var rs []jlm.Range
	for _, r := range [...]jlm.Range{{Off: e.QSOff, N: qn}, {Off: e.DOff, N: dn}, {Off: e.SCOff, N: sn}} {
		if r.N != 0 {
			rs = append(rs, r)
		}
	}
	l, err := fr.Hold(f.BlockOf(e), rs)
	if err != nil {
		return w, nil, err
	}
	qs, d, sc := fr.Span(w.Entry)
	if len(qs) == 0 {
		l.Release()
		return w, nil, fmt.Errorf("reading the block's entry into the card's frames failed")
	}
	w.Data = qs
	p := nn.Packed{}
	if w.Packed != nil {
		p = *w.Packed
	}
	p.QS, p.D, p.SC = qs, d, sc
	w.Packed = &p
	return w, l.Release, nil
}
