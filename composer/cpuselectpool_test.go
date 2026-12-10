package composer

import (
	"math"
	"math/rand"
	"sort"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// pooledCase is a pooled selection's shape (QSA's): the attention's H heads
// over KV kv heads of Dk in a history row of W, the selection's Hi index
// heads of Di at Off in one group, blocks of B, K complete blocks kept, the
// pooled key normed and turned by a rotary of NRot (NEOX where Neox) and
// kept as binary16 where Half; R rows ending at position pos.
type pooledCase struct {
	name                 string
	H, KV, Dk, W, Hi, Di int
	Off, B, K, NRot      int
	Neox, Half           bool
	pos, R               int
}

// pooledFault is a departure from the definition a gate must see.
type pooledFault int

const (
	pooledExact     pooledFault = iota
	pooledFirstKey              // a block's pool its first key alone
	pooledTailRanks             // the incomplete block ranked, not kept
	pooledTurnLate              // a block turned at its last position
)

// pooledKey is block b's pooled key as main's QSA (engine/model/qsa.go
// qsaMask) makes it: its keys averaged, RMS-normed by w, turned at the
// block's first position, rounded to binary16 where the history keeps it
// so.
func pooledKey(pc pooledCase, keys [][]float32, w []float32, b int, fault pooledFault) []float64 {
	const eps = 1e-6
	key := make([]float64, pc.Di)
	cnt := pc.B
	if fault == pooledFirstKey {
		cnt = 1
	}
	for t := b * pc.B; t < b*pc.B+cnt; t++ {
		for e := range pc.Di {
			key[e] += float64(keys[t][pc.Off+e])
		}
	}
	var ss float64
	for e := range key {
		key[e] /= float64(cnt)
		ss += key[e] * key[e]
	}
	inv := 1 / math.Sqrt(ss/float64(pc.Di)+eps)
	for e := range key {
		key[e] *= inv * float64(w[e])
	}
	p := float64(b * pc.B)
	if fault == pooledTurnLate {
		p += float64(pc.B - 1)
	}
	half := pc.NRot / 2
	for i := range half {
		th := p * math.Pow(10000, -2*float64(i)/float64(pc.NRot))
		a, c := 2*i, 2*i+1
		if pc.Neox {
			a, c = i, i+half
		}
		x0, x1 := key[a], key[c]
		key[a], key[c] = x0*math.Cos(th)-x1*math.Sin(th), x0*math.Sin(th)+x1*math.Cos(th)
	}
	if pc.Half {
		for e := range key {
			key[e] = float64(quant.DecodeHalf(quant.EncodeHalf(float32(key[e]))))
		}
	}
	return key
}

// pooledOracle is the selection main's QSA makes over n positions: each
// complete block's pooled key (pooledKey) scored by the sum over heads of
// the ReLU of each query head's dot with it; the K best complete blocks
// and the incomplete tail kept, every position where the complete blocks
// number at most K.
func pooledOracle(pc pooledCase, keys [][]float32, iq, w []float32, n int, fault pooledFault) []bool {
	keep := make([]bool, n)
	nb := n / pc.B
	if nb <= pc.K {
		for t := range keep {
			keep[t] = true
		}
		return keep
	}
	score := make([]float64, nb)
	for b := range nb {
		key := pooledKey(pc, keys, w, b, fault)
		for h := range pc.Hi {
			var d float64
			for e := range pc.Di {
				d += float64(iq[h*pc.Di+e]) * key[e]
			}
			score[b] += math.Max(d, 0)
		}
	}
	order := make([]int, nb)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return score[order[a]] > score[order[b]] })
	for _, b := range order[:pc.K] {
		for t := b * pc.B; t < (b+1)*pc.B; t++ {
			keep[t] = true
		}
	}
	for t := nb * pc.B; t < n && fault != pooledTailRanks; t++ {
		keep[t] = true
	}
	return keep
}

// TestComposedCPUSelectPooled executes the composer's pooled selection
// (graph.Attrs.Pooled, QSA's) and the attention over what it keeps on the
// CPU, over a paged binary16 history and the history of pooled keys a
// block appends as each block completes (graph.Builder.PoolKeys): the
// indexer's key one more head of the key row, blocks of four, held to
// main's procedure with each row's count. Decode rows over a history the
// gate wrote, a prompt's rows past it, and a prompt from the start whose
// every pooled key the composed code made; a NEOX and a pairwise rotary,
// rows whose tail is incomplete and one whose blocks are all complete, and
// one whose complete blocks number no more than it keeps. Each departure
// -- a block pooled from its first key, the incomplete tail ranked rather
// than kept, a block turned at its last position -- must move the output.
func TestComposedCPUSelectPooled(t *testing.T) {
	for _, pc := range []pooledCase{
		{name: "neox", H: 4, KV: 2, Dk: 8, W: 24, Hi: 4, Di: 8, Off: 16, B: 4, K: 4, NRot: 8, Neox: true, pos: 70, R: 1},
		{name: "pairs", H: 4, KV: 2, Dk: 8, W: 24, Hi: 4, Di: 8, Off: 16, B: 4, K: 4, NRot: 4, pos: 70, R: 1},
		{name: "whole", H: 4, KV: 2, Dk: 8, W: 24, Hi: 4, Di: 8, Off: 16, B: 4, K: 4, NRot: 8, Neox: true, pos: 75, R: 1},
		{name: "dense", H: 4, KV: 2, Dk: 8, W: 24, Hi: 4, Di: 8, Off: 16, B: 4, K: 18, NRot: 8, Neox: true, pos: 70, R: 1},
		{name: "prompt", H: 4, KV: 2, Dk: 8, W: 24, Hi: 4, Di: 8, Off: 16, B: 4, K: 4, NRot: 8, Neox: true, pos: 75, R: 9},
		{name: "prompt-from-start", H: 4, KV: 2, Dk: 8, W: 24, Hi: 4, Di: 8, Off: 16, B: 4, K: 4, NRot: 8, Neox: true, pos: 40, R: 41},
	} {
		pc.Half = true
		t.Run(pc.name, func(t *testing.T) { composedCPUSelectPooled(t, hostArm(), pc) })
	}
}

// pooledGraph is a block of pc's selection: the row's key and value
// appended, its pooled key appended as history 1's entry each block, the
// selection over the history by those entries and the attention over what
// it keeps.
func pooledGraph(pc pooledCase) (g *graph.Graph, sel graph.ValueID) {
	b := graph.New()
	k, v := b.In("k", pc.W), b.In("v", pc.W)
	h := graph.StateRef{State: graph.StateKV, Version: b.KVAppend(k, v, 0)}
	layout := graph.RopeNorm
	if pc.Neox {
		layout = graph.RopeNeox
	}
	sa := graph.Attrs{NHead: pc.Hi, NKVHead: 1, HeadDim: pc.Di, Offset: pc.Off, Width: pc.W, Span: pc.B, TopK: pc.K, Fn: graph.MapMax}
	pa := sa
	pa.Eps, pa.NRot, pa.Base, pa.Layout = 1e-6, pc.NRot, 10000, layout
	ents := b.PoolKeys(h, 1, 0, pa, jlm.RoleIdxKNorm)
	iq := b.In("iq", pc.Hi*pc.Di)
	sel = b.SelectPooled(iq, h, ents, sa)
	q := b.In("q", pc.H*pc.Dk)
	b.Out(b.AttendSelected(q, h, sel, graph.Attrs{NHead: pc.H, NKVHead: pc.KV, HeadDim: pc.Dk, Scale: 0.125, Width: pc.W}))
	return b.G, sel
}

func composedCPUSelectPooled(t *testing.T, cpuOn cpuArm, pc pooledCase) {
	const page, npg = 32, 4
	R := pc.R
	n, p0 := pc.pos+1, pc.pos+1-R
	g, sel := pooledGraph(pc)
	if err := graph.Verify(g, graph.Facts{Inventory: map[jlm.Role]graph.Shape{jlm.RoleIdxKNorm: {K: pc.Di}}}); err != nil {
		t.Fatal(err)
	}
	ent := History{ValuesInKeys: true, Period: pc.B}
	_, codes, err := Default().Form(Request{Graph: g, History: History{Keys: Pool{ByDim: true}}, More: []History{ent},
		Rotaries: []graph.Rotary{{NRot: pc.NRot, Base: 10000}},
		Step:     Step{Rows: R, Page: page, Keys: npg * page, ActWindow: 32, Seqs: 1},
		Device:   Device{Kind: DeviceCPU, Slots: 6, Lanes: 8, ISA: uint64(cpuOn.tg.Features().ISA()), ExactDiv: true}})
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(7))
	vec := func(m int) []float32 {
		x := make([]float32, m)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
		}
		return x
	}
	keys, vals := make([][]float32, n), make([][]float32, n)
	for p := range n {
		keys[p], vals[p] = vec(pc.W), vec(pc.W)
	}
	var kin, vin []float32
	for p := p0; p < n; p++ {
		kin, vin = append(kin, keys[p]...), append(vin, vals[p]...)
	}
	slots := ent.slots(page)
	kpool, vpool, epool := make([]uint32, npg*page*pc.W/2), make([]uint32, npg*page*pc.W/2), make([]uint32, npg*slots*pc.Di/2)
	put := func(pool []uint32, i int, x float32) {
		h := uint32(quant.EncodeHalf(x))
		if i%2 == 0 {
			pool[i/2] = pool[i/2]&0xFFFF0000 | h
		} else {
			pool[i/2] = pool[i/2]&0xFFFF | h<<16
		}
	}
	for p := range n {
		for d := range pc.W {
			keys[p][d] = float32(quant.DecodeHalf(quant.EncodeHalf(keys[p][d])))
			vals[p][d] = float32(quant.DecodeHalf(quant.EncodeHalf(vals[p][d])))
			if p >= p0 {
				continue
			}
			put(kpool, (p/page*pc.W+d)*page+p%page, keys[p][d])
			put(vpool, p*pc.W+d, vals[p][d])
		}
	}
	wv := vec(pc.Di)
	for i := range wv {
		wv[i] = 0.5 + float32(math.Abs(float64(wv[i])))
	}
	// The entries of the blocks closed before the rows: what the rows' own
	// appends would have written.
	for j := 0; (j+1)*pc.B <= p0; j++ {
		last := (j+1)*pc.B - 1
		for e, x := range pooledKey(pc, keys, wv, j, pooledExact) {
			put(epool, ((last/page)*slots+last%page/pc.B)*pc.Di+e, float32(x))
		}
	}
	qv, iqv := vec(R*pc.H*pc.Dk), vec(R*pc.Hi*pc.Di)
	want := func(r int, keep []bool) []float64 {
		m := p0 + r + 1
		out := make([]float64, pc.H*pc.Dk)
		gqa := pc.H / pc.KV
		for hh := range pc.H {
			kv := hh / gqa
			mx := math.Inf(-1)
			s := make([]float64, m)
			for p := range m {
				if keep != nil && !keep[p] {
					s[p] = math.Inf(-1)
					continue
				}
				for d := range pc.Dk {
					s[p] += float64(qv[(r*pc.H+hh)*pc.Dk+d]) * float64(keys[p][kv*pc.Dk+d])
				}
				s[p] *= 0.125
				mx = math.Max(mx, s[p])
			}
			var sum float64
			for p := range s {
				s[p] = math.Exp(s[p] - mx)
				sum += s[p]
			}
			for d := range pc.Dk {
				var o float64
				for p := range s {
					o += s[p] / sum * float64(vals[p][kv*pc.Dk+d])
				}
				out[hh*pc.Dk+d] = o
			}
		}
		return out
	}
	rows, pos := make([]uint32, 0, 4*R), []uint32{uint32(R)}
	for r := range R {
		rows = append(rows, 0, 0, uint32(p0+r+1), uint32(p0+r))
		pos = append(pos, uint32(p0+r))
	}
	planes := nn.Rope{NRot: pc.NRot, Base: 10000, Neox: pc.Neox}.TabPlanes(pc.NRot / 2)
	bufs := map[string][]uint32{"q": f32Words(qv), "k": f32Words(kin), "v": f32Words(vin), "iq": f32Words(iqv),
		"rows": rows, "rows.n": {uint32(R)}, "q.off": make([]uint32, 4*R), jlm.RoleIdxKNorm.String(): f32Words(wv)}
	for _, c := range codes {
		for _, bd := range c.Binds {
			switch o := bd.Operand; {
			case o.Kind != OperandTable:
			case o.Table == TableKeys && o.Instance == 0:
				bufs[o.Name] = kpool
			case o.Table == TableValues && o.Instance == 0:
				bufs[o.Name] = vpool
			case o.Table == TableKeys:
				bufs[o.Name] = epool
			case o.Table == TablePages:
				bufs[o.Name] = []uint32{0, 1, 2, 3}
			case o.Table == TablePos:
				bufs[o.Name] = pos
			case o.Table == TablePlanes:
				bufs[o.Name] = f32Words(planes)
			}
		}
	}
	count := make([]uint32, R)
	bufs[g.Values[sel].Name] = count
	got := make([]float32, R*pc.H*pc.Dk)
	bufs[g.Values[g.Out[0]].Name] = f32Words(got)
	if err := runCPURows(cpuOn, codes, g, bufs, R); err != nil {
		t.Fatal(err)
	}
	nmse := func(r int, want []float64) float64 {
		var num, den float64
		for i := range want {
			d := float64(got[r*pc.H*pc.Dk+i]) - want[i]
			num += d * d
			den += want[i] * want[i]
		}
		return num / den
	}
	keepOf := func(r int, f pooledFault) []bool {
		return pooledOracle(pc, keys, iqv[r*pc.Hi*pc.Di:(r+1)*pc.Hi*pc.Di], wv, p0+r+1, f)
	}
	worst, dropped := 0.0, false
	for r := range R {
		keep := keepOf(r, pooledExact)
		kept := 0
		for _, k := range keep {
			if k {
				kept++
			}
		}
		dropped = dropped || kept < p0+r+1
		if c := math.Float32frombits(count[r]); c != float32(kept) {
			t.Errorf("row %d: the selection keeps %v positions, the definition %d", r, c, kept)
		}
		e := nmse(r, want(r, keep))
		worst = max(worst, e)
		if math.IsNaN(e) || e > 1e-10 {
			t.Errorf("row %d at position %d: the composed pooled selection is %.3e NMSE from the definition", r, p0+r, e)
		}
	}
	t.Logf("%d rows to position %d: worst NMSE %.3e against the definition", R, pc.pos, worst)
	if !dropped {
		return
	}
	if e := nmse(R-1, want(R-1, nil)); !(e > 1e-6) {
		t.Errorf("against the dense attention the NMSE is %.3e: the selection dropped nothing", e)
	}
	for _, f := range []struct {
		fault pooledFault
		name  string
	}{{pooledFirstKey, "a block pooled from its first key"}, {pooledTailRanks, "the incomplete tail ranked"},
		{pooledTurnLate, "a block turned at its last position"}} {
		seen, applies := 0.0, false
		for r := range R {
			if f.fault == pooledTailRanks && (p0+r+1)%pc.B == 0 {
				continue
			}
			applies = true
			seen = max(seen, nmse(r, want(r, keepOf(r, f.fault))))
		}
		if !applies {
			continue
		}
		t.Logf("violation %q: NMSE %.3e at worst", f.name, seen)
		if !(seen > 1e-6) {
			t.Errorf("against the definition with %s the NMSE is %.3e: the gate cannot see it", f.name, seen)
		}
	}
}
