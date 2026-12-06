package gpu

import (
	"fmt"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// A card keeps the code of every block of an instance's range: the blocks it
// holds compose at their placement, the others from their plan when the
// instance is made (ComposeCode), and a block leaving keeps its composed
// parts (releaseBlock). A block arriving binds its weights to the parts
// already here and asks the composer for nothing.

// ComposeCode is nn.CodeComposer: every card composes block li from plan p
// where it holds neither the block nor its code.
func (s *gpuSession) ComposeCode(li int, p *nn.LayerPlan) {
	defer s.leave(s.offer())
	s.g.composeCode(s.sid, li, p)
}

// Keeps is nn.CodeKeeper: every card holds block li's code from plan p.
func (s *gpuSession) Keeps(li int, p *nn.LayerPlan) bool { return s.g.keeps(li, p) }

func (g *GPU) composeCode(sid uint64, li int, p *nn.LayerPlan) {
	if p == nil || g.foreign(p.Model) {
		return
	}
	for _, d := range g.devices() {
		d.composeCode(sid, li, p)
	}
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

// keeps says the device holds block li's code from plan p: the block placed
// here with p's graph, or its composed parts.
func (g *devTier) keeps(li int, p *nn.LayerPlan) bool {
	if p == nil || p.Graph == nil {
		return false
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if l := g.layers[li]; l != nil && l.ok && l.graph == p.Graph {
		return true
	}
	return g.keptCode(p.Graph)
}

// keptCode says lane0 holds a composed block part of graph gr, and no part
// of it that failed to form. Callers hold g.mu.
func (g *devTier) keptCode(gr *graph.Graph) bool {
	if g.lane0 == nil {
		return false
	}
	block := false
	for sk, sv := range g.lane0.served {
		if sk.graph != gr {
			continue
		}
		if sv == nil {
			return false
		}
		block = block || sk.kind == nn.PartBlock
	}
	return block
}

// composeCode forms block li's parts from plan p on this device without its
// weights: on the bindings of a block placed here that binds what p's graph
// binds, at the same history geometry, in the formats p states: a part's
// form is its graph's, formats' and geometry's, never its buffers'. Its weights bind when the block is placed here. A block with no
// such block placed here forms at its placement, as before, and CodeWhy
// says why.
func (g *devTier) composeCode(sid uint64, li int, p *nn.LayerPlan) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.closed || g.layers[li] != nil || g.keptCode(p.Graph) {
		return
	}
	if g.codeWhy == nil {
		g.codeWhy = map[int]string{}
	}
	d, why := g.bindingsFor(sid, p)
	if d == nil {
		g.codeWhy[li] = why
		return
	}
	sh := *d
	sh.graph = p.Graph
	sh.mats = make([]roleRes, len(d.mats))
	for i, m := range d.mats {
		sh.mats[i] = m
		if q, ok := planQuant(p, m.role); ok && m.r != nil && m.r.t != q {
			r := *m.r
			r.t = q
			sh.mats[i].r = &r
		}
	}
	g.layers[li] = &sh
	g.codeOnly = true
	formed := g.formingAs(sid, li)
	was := g.LastErr
	why = g.prewarmComposedBlock(li, false)
	formed()
	g.codeOnly = false
	delete(g.layers, li)
	switch {
	case why == "" && g.keptCode(p.Graph):
		delete(g.codeWhy, li)
		return
	case why == "" && g.LastErr != was:
		why = g.LastErr
	case why == "":
		why = "no block part formed"
	}
	g.codeWhy[li] = fmt.Sprintf("on block %d's bindings: %s", d.kvSrc, why)
	g.dropServed(p.Graph)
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

// bindingsFor is a block placed here whose parts bind what plan p's graph
// binds: the same kind of block and history geometry, its history its own; or nil and why none is. Callers hold g.mu.
func (g *devTier) bindingsFor(sid uint64, p *nn.LayerPlan) (*layer, string) {
	s := p.Spec
	switch {
	case s == nil || p.Graph == nil:
		return nil, "no stated block"
	case p.NonCausal || p.Graph.ReadsHistoryOf() >= 0 || len(p.Graph.ReadsMore()) != 0 ||
		len(s.Tables) != 0 || len(s.Hists) != 0 || len(s.Bound) != 0:
		return nil, "a block reading other histories or row tables"
	}
	why := "no block placed here"
	best := -1
	for di, l := range g.layers {
		if best >= 0 && di > best || l == nil {
			continue
		}
		if w := g.unlike(sid, di, l, p); w != "" {
			if why == "no block placed here" {
				why = ""
			}
			why += fmt.Sprintf("; block %d: %s", di, w)
			continue
		}
		best = di
	}
	if best < 0 {
		return nil, why
	}
	return g.layers[best], ""
}

// unlike is the first way block l, at di, binds otherwise than plan p's
// graph would for session sid, "" where it binds alike. Callers hold g.mu.
func (g *devTier) unlike(sid uint64, di int, l *layer, p *nn.LayerPlan) string {
	linear := p.Recurrent.Keeps()
	withAttn := linear && graphAttends(p.Graph)
	win, chunked := p.Graph.AttendWindow()
	switch {
	case !l.ok || l.nonCausal || l.kvSrc != di || len(l.kvMore) != 0 || len(l.rowTabs) != 0 || len(l.rkept) != 0 || len(l.rbound) != 0:
		return "reads other histories or row tables"
	case l.stream != nil:
		return "streams its experts"
	case l.linear != linear || l.withAttn != withAttn || l.recS != p.Recurrent.StateLen || l.recC != p.Recurrent.ConvState:
		return "another mixer"
	case l.windowed != p.Windowed || l.win != win || l.chunked != chunked || l.noRuns != p.Graph.AttendNoRuns() || l.rowWins != p.Graph.ReadsRowWindows():
		return "another window"
	case l.geo != geoOf(p) || l.vFromK != p.VFromK || l.cut != p.Cut || l.noFFN != p.NoFFN || l.mla != p.MLA():
		return "another geometry"
	}
	if !linear || withAttn {
		pl := g.kvp.layerOf(g.sessKey(sid, di))
		switch {
		case pl == nil:
			return "no history pool"
		case pl.geom != g.kvGeomOf(p):
			return fmt.Sprintf("history geometry %+v, the plan's %+v", pl.geom, g.kvGeomOf(p))
		case g.kvp.blockHists(di) != 1:
			return "keeps several histories"
		}
	}
	for _, o := range p.Graph.Ops {
		for _, w := range o.Weight {
			if w.Rows > 0 && (l.roleVector(w.Role) == nil || l.roleWeight(w.Role) != nil) {
				r := l.roleWeight(w.Role)
				if r == nil {
					return fmt.Sprintf("holds no %v", w.Role)
				}
				if _, ok := planQuant(p, w.Role); !ok {
					return fmt.Sprintf("no format of %v the device holds", w.Role)
				}
				continue
			}
			if l.roleVector(w.Role) == nil {
				return fmt.Sprintf("holds no vector %v", w.Role)
			}
		}
	}
	return ""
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
