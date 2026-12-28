package gpu

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/oracle"
	"github.com/jitllm/jitllm/internal/testdevices"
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
	p := &device.RowsPart{Graph: b.G, Rows: R, Part: device.PartMTP,
		Weights: map[jlm.Role]jlm.Weight{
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
