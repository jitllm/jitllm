package composer

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestComposedCPUNGramTailRows forms the n-gram block's two ops over the
// tail of its recurrent state in one graph (graph.TailOp): the hashed
// n-gram rows over each row's token window, and the dilated convolution
// whose window follows it, at a prompt step on the CPU at the AVX2 tier
// (cpu.AtTier), and holds the form to the oracle
// (gateComposedCPUNGramTailRows). Formed together, the window's map held
// more values across its loop than the registers below the body's, and one
// of the hash's words, a constant on every row, was stored from a register
// it never held.
func TestComposedCPUNGramTailRows(t *testing.T) {
	arm := cpuArm{tg: cpu.New(cpu.AtTier(cpu.TierAVX2))}
	t.Logf("the CPU at the %v tier", arm.tg.Tier())
	gateComposedCPUNGramTailRows(t, arm)
}

// gateComposedCPUNGramTailRows runs a step of eight rows in three runs over
// six live rows, a picture's row among them, each run's token window and
// convolution window read from its slot of one pool and written to its slot
// of another. Every live row's n-gram rows and convolution, and every run's
// predecessors and window after it, are held to the definitions
// (tokenWindowOracle, NGramRef, the convolution of the run's rows after its
// window); the slot no run names stays untouched. Read with the slots'
// predecessors and windows as zeros, the oracle must part.
func gateComposedCPUNGramTailRows(t *testing.T, cpuOn cpuArm) {
	const R, live, img = 8, 6, 999
	runs := [][]int{{1, 3, 0, 4}, {2}, {5}}
	in, out := []int{1, 3, 5}, []int{2, 4, 6}
	rng := rand.New(rand.NewSource(37))
	parted := 0
	shapes := []struct{ n, per, rowW, T, D, C int }{
		// The n-gram block's: 3-grams, four taps three rows apart over
		// four streams of 64.
		{3, 2, 8, 4, 3, 256},
		{2, 1, 4, 4, 3, 8},
		{4, 1, 3, 3, 1, 33},
	}
	for _, s := range shapes {
		name := fmt.Sprintf("%d-grams x%d, %d taps %d apart over %d", s.n, s.per, s.T, s.D, s.C)
		heads := (s.n - 1) * s.per
		h := &jlm.NGramHash{EOS: 248044, Image: img, HeadsPer: uint32(s.per)}
		words := []uint64{uint64(h.EOS)}
		for range s.n {
			m := rng.Uint64()>>20 | 1
			h.Mul = append(h.Mul, m)
			words = append(words, m)
		}
		var at, most uint64
		for k := range heads {
			voc := uint64(23 + 6*k)
			h.Off, h.Voc = append(h.Off, at), append(h.Voc, voc)
			words = append(words, at, voc)
			at += voc
			most = max(most, voc)
		}
		W := heads * s.rowW
		H := (s.T - 1) * s.D
		const off = 5
		keep := s.n - 1
		span := off + keep + H*s.C + 3

		b := graph.New()
		x := b.In("x", s.C)
		ng, kept, err := graph.TailOp(b, nil, &jlm.StatedOp{Code: jlm.TOpNGramRows, Span: int32(s.n), Width: int32(W),
			Bind: []jlm.Role{jlm.RoleNGramTable}, Hash: h}, off, span)
		if err != nil {
			t.Fatal(err)
		}
		conv, _, err := graph.TailOp(b, []graph.ValueID{x}, &jlm.StatedOp{Code: jlm.TOpTailConv, Span: int32(s.T), Offset: int32(s.D),
			Width: int32(s.C), Bind: []jlm.Role{jlm.RoleNGramConv}}, off+kept, span)
		if err != nil {
			t.Fatal(err)
		}
		b.Out(ng)
		b.Out(conv)
		_, codes, err := Default().Form(Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleNGramTable: jlm.TypeF32, jlm.RoleNGramConv: jlm.TypeF32},
			Step: Step{Rows: R, Page: 64, Keys: 1}, Device: cpuDevice(cpuOn), Apart: true})
		if err != nil {
			t.Fatalf("%s at %d rows: %v", name, R, err)
		}

		table, taps := randF32(rng, int(most)*s.rowW), randF32(rng, s.C*s.T)
		nan := math.Float32bits(float32(math.NaN()))
		pool, outPool := make([]uint32, 7*span), make([]uint32, 7*span)
		for i := range pool {
			pool[i], outPool[i] = math.Float32bits(float32(rng.NormFloat64())), nan
		}
		// Each slot's predecessors are ids plus one, an end of sequence and
		// none among them.
		for sl := range 7 {
			for k := range keep {
				p := uint32(rng.Intn(248320)) + 1
				switch rng.Intn(4) {
				case 0:
					p = 0
				case 1:
					p = h.EOS + 1
				}
				pool[sl*span+off+k] = p
			}
		}
		toks := make([]uint32, R)
		for r := range toks {
			toks[r] = uint32(rng.Intn(248320))
		}
		toks[3] = ^uint32(0)
		xs := randF32(rng, R*s.C)
		for i := live * s.C; i < len(xs); i++ {
			xs[i] = float32(math.NaN())
		}
		vals := map[graph.ValueID][]uint32{b.G.In[0]: slices.Clone(f32Words(xs))}
		tables := map[string][]uint32{"tokens": toks, "rec.state": pool, "rec.state.out": outPool, "rec.rows": scanDesc(runs, live, in, out)}
		gr := *b.G
		gr.Values = slices.Clone(b.G.Values)
		for i := range gr.Values {
			gr.Values[i].Width *= R
		}
		byRole := map[jlm.Role][]uint32{jlm.RoleNGramTable: f32Words(table), jlm.RoleNGramConv: f32Words(taps)}
		if err := runCPUGridValues(cpuOn, codes, &gr, vals, [3][]uint32{}, tables, nil, byRole); err != nil {
			t.Fatalf("%s at %d rows: %v", name, R, err)
		}
		gotRows, gotConv := wordsF32(vals[b.G.Out[0]]), wordsF32(vals[b.G.Out[1]])

		// rowsOf is the n-gram rows of each live row from the runs'
		// predecessors held: each head's row of the table as the form reads
		// it, at the hash less the head's first row (the binding's From).
		rowsOf := func(held [][]uint32) ([][]float32, [][]uint32) {
			wins, after := tokenWindowOracle(toks[:live], runs, held, s.n, img)
			emb := make([][]float32, live)
			for r, w := range wins {
				hs, _ := NGramRef(w, words, s.per, true, -1)
				for k, row := range hs {
					i := int(uint64(row)-h.Off[k]) * s.rowW
					emb[r] = append(emb[r], table[i:i+s.rowW]...)
				}
			}
			return emb, after
		}
		held, zeros := make([][]uint32, len(runs)), make([][]uint32, len(runs))
		for j := range runs {
			held[j] = slices.Clone(pool[in[j]*span+off : in[j]*span+off+keep])
			zeros[j] = make([]uint32, keep)
		}
		want, after := rowsOf(held)
		for r := range live {
			for i, v := range want[r] {
				if got := gotRows[r*W+i]; got != v {
					t.Fatalf("%s: row %d's n-gram rows word %d is %v, the definition's %v", name, r, i, got, v)
				}
			}
		}
		if z, _ := rowsOf(zeros); !slices.EqualFunc(z, want, slices.Equal) {
			parted++
		}
		var worst, zeroed float64
		for j, run := range runs {
			base := in[j]*span + off + keep
			seq, zero := make([]float64, 0, (H+len(run))*s.C), make([]float64, H*s.C, (H+len(run))*s.C)
			for i := range H * s.C {
				seq = append(seq, float64(math.Float32frombits(pool[base+i])))
			}
			for _, r := range run {
				for c := range s.C {
					seq = append(seq, float64(xs[r*s.C+c]))
					zero = append(zero, float64(xs[r*s.C+c]))
				}
			}
			for e, r := range run {
				p := H + e
				for c := range s.C {
					var w, wz float64
					for k := range s.T {
						at := (p-(s.T-1-k)*s.D)*s.C + c
						w += float64(taps[c*s.T+k]) * seq[at]
						wz += float64(taps[c*s.T+k]) * zero[at]
					}
					worst = max(worst, math.Abs(float64(gotConv[r*s.C+c])-w))
					zeroed = max(zeroed, math.Abs(float64(gotConv[r*s.C+c])-wz))
				}
			}
			last := len(seq)/s.C - H
			for i := range H * s.C {
				worst = max(worst, math.Abs(float64(math.Float32frombits(outPool[out[j]*span+off+keep+i]))-seq[last*s.C+i]))
			}
			for k, p := range after[j] {
				if got := outPool[out[j]*span+off+k]; got != p {
					t.Fatalf("%s: run %d's predecessor %d after it is %d, the definition's %d", name, j, k, got, p)
				}
			}
		}
		for i := range span {
			if w := outPool[i]; w != nan {
				t.Fatalf("%s: the form wrote %#x in slot 0, which no run names", name, w)
			}
		}
		if !(worst <= 1e-5) {
			t.Fatalf("%s at %d rows: the composed convolution is %g from the oracle", name, R, worst)
		}
		if zeroed > 1e-3 {
			parted++
		}
	}
	if parted != 2*len(shapes) {
		t.Fatalf("the slots read as zeros parted from the oracle %d of %d times: the gate cannot see the windows", parted, 2*len(shapes))
	}
	t.Logf("%d shapes held to the oracle over a step of %d live rows in %d runs", len(shapes), live, len(runs))
}
