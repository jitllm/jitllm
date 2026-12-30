package gpu

import (
	"encoding/binary"
	"math"
	"math/rand"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/oracle"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
)

// TestARowsPartHoldsACallOfFewerRows forms a prediction block's entry -- a
// token's row of a Q8_0 table and a hidden row, normed apart, side by side
// through a Q8_0 projection -- as a rows part of 64 rows on every card, and
// calls it at 1, 2, 3, 17, 63 and 64 live rows of distinct tokens and rows,
// every live row held to the host's reference (internal/oracle). A call of
// fewer rows than its form runs the codes its rows choose (Code.Band) at
// their launches (Code.LiveGroups), as the card's every other call does: a
// code combining across threads is held to a call's rows by its launch
// alone. Launched as the whole form, a card with no matrix unit (Vulkan's)
// ran the projection's vector code of more than two rows at a call of one,
// and left every call's last live row zero.
func TestARowsPartHoldsACallOfFewerRows(t *testing.T) {
	const D, V, R, eps = 1024, 512, 64, 1e-6
	rng := rand.New(rand.NewSource(11))
	q8 := func(rows, k int) []byte {
		b := make([]byte, rows*k/32*34)
		for i := 0; i < len(b); i += 34 {
			binary.LittleEndian.PutUint16(b[i:], 0x2000+uint16(rng.Intn(1024)))
			for j := 2; j < 34; j++ {
				b[i+j] = byte(rng.Intn(256))
			}
		}
		return b
	}
	vec := func(n int, base, sd float64) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(base + sd*rng.NormFloat64())
		}
		return v
	}
	emb, proj := q8(V, D), q8(D, 2*D)
	tn, hn := vec(D, 1, 0.3), vec(D, 1, 0.3)

	b := graph.New()
	e := b.Emit(graph.OpEmbed, nil, []graph.Result{{Name: "e", Width: D}},
		[]graph.Binding{{Role: jlm.RolePredictEmbd, K: D, Rows: V}}, graph.Attrs{}, nil, nil)[0]
	x := b.In("x", D)
	ne, nx := b.Norm(e, jlm.RolePredictTokenNorm, eps), b.Norm(x, jlm.RolePredictHiddenNorm, eps)
	eh := b.Emit(graph.OpConcat, []graph.ValueID{ne, nx}, []graph.Result{{Name: "eh", Width: 2 * D}}, nil, graph.Attrs{}, nil, nil)[0]
	b.Out(b.MatVec(eh, jlm.RolePredictProj, D))
	p := &nn.RowsPart{Graph: b.G, Rows: R, Part: nn.PartMTP,
		Weights: map[jlm.Role]nn.Weight{
			jlm.RolePredictEmbd: {T: quant.Q8_0, Data: emb, Rows: V, K: D},
			jlm.RolePredictProj: {T: quant.Q8_0, Data: proj, Rows: D, K: 2 * D}},
		Vectors: map[jlm.Role][]float32{jlm.RolePredictTokenNorm: tn, jlm.RolePredictHiddenNorm: hn}}

	toks := make([]uint32, R)
	for i := range toks {
		toks[i] = uint32(rng.Intn(V))
	}
	hid := vec(R*D, 0, 1)
	want := make([]float32, R*D)
	row, cat := make([]float32, D), make([]float32, 2*D)
	rowBytes := D / 32 * 34
	for r := range R {
		if err := quant.Dequant32(quant.Q8_0, emb[int(toks[r])*rowBytes:][:rowBytes], row); err != nil {
			t.Fatal(err)
		}
		oracle.RMSNorm32(cat[:D], row, tn, eps)
		oracle.RMSNorm32(cat[D:], hid[r*D:(r+1)*D], hn, eps)
		if err := oracle.MatVec(want[r*D:(r+1)*D], quant.Q8_0, proj, cat, D, 2*D); err != nil {
			t.Fatal(err)
		}
	}

	ran := 0
	for _, spec := range testdevices.Specs("cuda:0", "vulkan:0", "metal") {
		g, err := OpenWith(WithAdmit(testdevices.Admit()), WithDevices(spec), WithDeviceTune(TuneOff))
		if err != nil || g == nil {
			t.Logf("%s: %v", spec, err)
			continue
		}
		ran++
		t.Run(spec, func(t *testing.T) {
			defer g.Close()
			// A part names the card it was formed on (GPU.PrepRows): each
			// card's arm forms it afresh.
			p.On = ""
			if !g.PrepRows(p) {
				t.Fatalf("the card did not form the entry: %s", g.Err())
			}
			defer g.ReleaseRows(p)
			for _, k := range []int{1, 2, 3, 17, 63, 64} {
				out := make([]float32, k*D)
				if !g.RunRows(p, k, nil, nil, toks[:k], out, hid[:k*D]) {
					t.Fatalf("a call of %d rows declined: %s", k, g.Err())
				}
				worst := 0.0
				for r := range k {
					n := rowsNMSE(out[r*D:(r+1)*D], want[r*D:(r+1)*D])
					if !(n < 1e-3) {
						t.Errorf("a call of %d of the form's %d rows: row %d is %.3g from the reference (NMSE)", k, R, r, n)
					}
					worst = max(worst, n)
				}
				t.Logf("a call of %d of %d rows: worst row NMSE %.3g", k, R, worst)
			}
		})
	}
	if ran == 0 {
		testdevices.NoCard(t, "no card opened -- this gate proved nothing")
	}
}

// rowsNMSE is got's squared error against want over want's energy; +Inf
// where got is not finite or want has none.
func rowsNMSE(got, want []float32) float64 {
	var num, den float64
	for i, w := range want {
		g := float64(got[i])
		if math.IsNaN(g) || math.IsInf(g, 0) {
			return math.Inf(1)
		}
		d := g - float64(w)
		num += d * d
		den += float64(w) * float64(w)
	}
	if den == 0 {
		return math.Inf(1)
	}
	return num / den
}

// TestARowsPartOfManyWidthsHoldsItsCallsWidth forms a rows part of 64 rows
// whose calls take from 4 (nn.RowsPart.First), as a picture's head is, and
// holds the card to three things. The placement forms every width and
// makes no call's buffers: they are made at the call, at the smallest width
// that holds it, so a call of 3 rows holds 4 rows' and one of 17 holds 32's.
// What the calls hold goes back where the card wants room (giveRowsCalls,
// on the path a step's history takes, stepFits), and a call after it makes
// them again; no call composes anything (the card asks its form cache
// nothing past the placement, its composer forms nothing, and no part is
// asked unformed). Each call's rows are held to the host's
// reference. A placement making the buffers at 64 rows, or a card keeping
// them past a want of room, fails it.
func TestARowsPartOfManyWidthsHoldsItsCallsWidth(t *testing.T) {
	const D, R, First, eps = 512, 64, 4, 1e-6
	rng := rand.New(rand.NewSource(12))
	vec := func(n int, base, sd float64) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(base + sd*rng.NormFloat64())
		}
		return v
	}
	nv := vec(D, 1, 0.3)
	b := graph.New()
	b.Out(b.Norm(b.In("x", D), jlm.RolePredictHiddenNorm, eps))
	p := &nn.RowsPart{Graph: b.G, Rows: R, First: First, Part: nn.PartMTP,
		Weights: map[jlm.Role]nn.Weight{}, Vectors: map[jlm.Role][]float32{jlm.RolePredictHiddenNorm: nv}}
	hid := vec(R*D, 0, 1)
	want := make([]float32, R*D)
	for r := range R {
		oracle.RMSNorm32(want[r*D:(r+1)*D], hid[r*D:(r+1)*D], nv, eps)
	}

	ran := 0
	for _, spec := range testdevices.Specs("cuda:0", "vulkan:0", "metal") {
		g, err := OpenWith(WithAdmit(testdevices.Admit()), WithDevices(spec), WithDeviceTune(TuneOff))
		if err != nil || g == nil {
			t.Logf("%s: %v", spec, err)
			continue
		}
		ran++
		t.Run(spec, func(t *testing.T) {
			defer g.Close()
			// A part names the card it was formed on (GPU.PrepRows): each
			// card's arm forms it afresh.
			p.On = ""
			d := g.devs[0]
			call := func(k int) {
				t.Helper()
				out := make([]float32, k*D)
				if !g.RunRows(p, k, nil, nil, nil, out, hid[:k*D]) {
					t.Fatalf("a call of %d rows declined: %s", k, g.Err())
				}
				for r := range k {
					if n := rowsNMSE(out[r*D:(r+1)*D], want[r*D:(r+1)*D]); !(n < 1e-6) {
						t.Fatalf("a call of %d rows: row %d is %.3g from the reference (NMSE)", k, r, n)
					}
				}
			}
			inOf := func() int {
				d.mu.Lock()
				defer d.mu.Unlock()
				return d.rows.inN
			}
			if !g.PrepRows(p) {
				t.Fatalf("the card did not form the part: %s", g.Err())
			}
			defer g.ReleaseRows(p)
			formed := 0
			d.mu.Lock()
			for _, w := range rowsWidths(p) {
				if d.served[servedKey{kind: p.Kind(), graph: p.Graph, rows: w, onRows: true}] != nil {
					formed++
				}
			}
			d.mu.Unlock()
			if want := len(rowsWidths(p)); formed != want || want != 5 {
				t.Fatalf("the placement formed %d of the part's %d widths, want 5 (4 to 64)", formed, want)
			}
			if n := inOf(); n > 4 {
				t.Fatalf("the placement made the call's rows buffer of %d bytes, before any call", n)
			}
			placed := g.Stats().RowsBytes
			d.mu.Lock()
			formed0 := d.composer.Formed()
			d.mu.Unlock()
			asks0 := g.Stats().FormAsks
			call(3)
			if n := inOf(); n != 4*First*D {
				t.Fatalf("a call of 3 rows holds a rows buffer of %d bytes, want %d (4 rows)", n, 4*First*D)
			}
			call(17)
			if n := inOf(); n != 4*32*D {
				t.Fatalf("a call of 17 rows holds a rows buffer of %d bytes, want %d (32 rows)", n, 4*32*D)
			}
			called := g.Stats().RowsBytes
			if called <= placed {
				t.Fatalf("the rows parts hold %d bytes after two calls and %d placed", called, placed)
			}
			d.mu.Lock()
			fit := d.stepFits(d.limit - min(d.limit, d.used) + called/2)
			d.mu.Unlock()
			left := g.Stats().RowsBytes
			t.Logf("%s: rows parts hold %d bytes placed, %d after calls of 3 and 17 rows, %d after a step wanted the room (fit %v)",
				spec, placed, called, left, fit)
			if left > placed || inOf() != 0 {
				t.Fatalf("a step wanting the room left the rows calls %d bytes (%d placed, rows buffer %d)", left, placed, inOf())
			}
			call(17)
			d.mu.Lock()
			composed := d.composer.Formed() - formed0
			d.mu.Unlock()
			if s := g.Stats(); s.UnformedAtStep != 0 || composed != 0 || s.FormAsks != asks0 {
				t.Fatalf("the calls formed %d parts, asked the form cache %d times and asked for %d unformed ones",
					composed, s.FormAsks-asks0, s.UnformedAtStep)
			}
		})
	}
	if ran == 0 {
		testdevices.NoCard(t, "no card opened -- this gate proved nothing")
	}
}

// TestAGriddedPartIsFormedAtItsGridsRows forms a part whose graph folds each
// four of a call's rows into a grid stated at its 64 rows' quarter as a
// picture's head, its calls of rows of their own (RowsPart.First): the card
// forms it at the 64 rows the grid reads and no fewer (rowsWidths), and a
// form asked at First's rows is refused naming the part and the grid, where
// it would otherwise hold the rows feeding the grid short and the grid's
// codes write past them.
func TestAGriddedPartIsFormedAtItsGridsRows(t *testing.T) {
	const D, R, First, k = 64, 64, 4, 4
	b := graph.NewBlock(-1)
	x := b.In("x", D)
	b.Out(b.Emit(graph.OpFold, []graph.ValueID{x}, []graph.Result{{Name: "folded", Width: k * D, Rows: R / k}},
		nil, graph.Attrs{Span: k}, nil, nil)[0])
	p := &nn.RowsPart{Graph: b.G, Rows: R, First: First, Part: nn.PartMTP,
		Weights: map[jlm.Role]nn.Weight{}, Vectors: map[jlm.Role][]float32{}}
	if ws := rowsWidths(p); len(ws) != 1 || ws[0] != R {
		t.Fatalf("a gridded part's widths are %v, want its grid's %d rows alone", ws, R)
	}
	ran := 0
	for _, spec := range testdevices.Specs("cuda:0", "vulkan:0", "metal") {
		g, err := OpenWith(WithAdmit(testdevices.Admit()), WithDevices(spec), WithDeviceTune(TuneOff))
		if err != nil || g == nil {
			t.Logf("%s: %v", spec, err)
			continue
		}
		ran++
		t.Run(spec, func(t *testing.T) {
			defer g.Close()
			p.On = ""
			d := g.devs[0]
			if !g.PrepRows(p) {
				t.Fatalf("the card did not form the part: %s", g.Err())
			}
			defer g.ReleaseRows(p)
			d.mu.Lock()
			d.prewarming = true
			_, err := d.servedRows(p, First)
			d.prewarming = false
			d.mu.Unlock()
			if err == nil || !strings.Contains(err.Error(), "feeds the grid %folded") || !strings.Contains(err.Error(), p.Kind().String()) {
				t.Fatalf("a %d-row form of a part whose grid reads %d rows: %v, want a refusal naming the part (%v) and the grid", First, R, err, p.Kind())
			}
			t.Logf("%s: %v", spec, err)
		})
	}
	if ran == 0 {
		testdevices.NoCard(t, "no card opened -- this gate proved nothing")
	}
}
