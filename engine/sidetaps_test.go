package engine

import (
	"image"
	"image/color"
	"math"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// sideInputsNMSE is how far the restated model's logits may sit from the
// fixture's on one device: the two run the same arithmetic on the residual,
// so only a side input laid out wrong moves them, and a per-layer row read
// as a tap moves them by orders more.
const sideInputsNMSE = 1e-9

// TestSideInputsCarryTapsAndPerLayerRows holds the side input of a model
// with a picture's taps and per-layer inputs both -- the taps' zero rows
// joined to the per-layer rows (front.json's taps.zero and concat), a
// picture's taps written over its rows' zeros -- on synth-qwen3vl restated
// with per-layer inputs (perLayerSuffix), whose blocks read the taps and
// never the per-layer rows:
//
//   - the input rows' side, a token's and a given row's, is zeros where the
//     taps go and then the per-layer rows the text half writes alone, on
//     rows of a ragged count;
//   - a text prompt and a picture's, prefilled and decoded past them, answer
//     as the fixture without per-layer inputs does, on the CPU device and on
//     each card with every block placed.
func TestSideInputsCarryTapsAndPerLayerRows(t *testing.T) {
	text, proj := testmodels.Path("synth-qwen3vl.gguf"), testmodels.Path("mmproj-synth-qwen3vl.gguf")
	if !sourcePresent(text, proj) {
		testmodels.Missing(t, "MODEL MISSING: %s and its mmproj (set JITLLM_MODELS) -- run scripts/qwenvlgold.py synth-qwen3vl (RULE 11)", text)
	}
	open := func(p, mm string) *model.Model {
		t.Helper()
		m, err := model.Open(jlmOfPair(t, p, mm))
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	ref := open(text, proj)
	defer ref.Close()
	both := open(text+perLayerSuffix, proj)
	defer both.Close()
	alone := open(text+perLayerSuffix, "")
	defer alone.Close()
	c := both.Cfg
	if c.DeepTaps == 0 || c.PLEDim == 0 || alone.Cfg.DeepTaps != 0 || ref.Cfg.PLEDim != 0 {
		t.Fatalf("taps %d and per-layer rows %d wide, text half's taps %d, fixture's per-layer rows %d: not the models this gate holds",
			c.DeepTaps, c.PLEDim, alone.Cfg.DeepTaps, ref.Cfg.PLEDim)
	}
	T, W := c.TapsWidth(), c.SideWidth()
	if W != T+alone.Cfg.SideWidth() {
		t.Fatalf("the side is %d wide over %d of taps, and the text half's %d", W, T, alone.Cfg.SideWidth())
	}
	// The input rows state the taps' zero rows and the join, a token's and a
	// given row's both.
	f := both.FrontGraphs()
	for _, g := range []struct {
		name string
		g    *graph.Graph
	}{{"token", f.CpuEmbed}, {"given", f.Given}} {
		zero, join := sideOps(g.g, T, W)
		if zero != 1 || join != 1 {
			t.Fatalf("the %s rows' graph states %d zero rows %d wide and %d joins %d wide, want one each", g.name, zero, T, join, W)
		}
	}
	t.Run("rows", func(t *testing.T) { sideRowsFollowTheTextHalf(t, both, alone) })
	img := sideInputsPicture()
	t.Run("cpu", func(t *testing.T) { sideInputsAnswerAsTheFixture(t, both, ref, img, nil, "the CPU device") })
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
			if err != nil || g == nil {
				noDevice(t, dev, err)
			}
			defer g.Close()
			sideInputsAnswerAsTheFixture(t, both, ref, img, g, dev)
		})
	}
}

// sideOps counts g's maps writing taps zero rows and its joins writing
// side wide ones.
func sideOps(g *graph.Graph, taps, side int) (zero, join int) {
	if g == nil {
		return 0, 0
	}
	for _, o := range g.Ops {
		switch w := g.Values[o.Out[0]].Width; {
		case o.Kind == graph.OpMap && w == taps && o.Attr.Fn == graph.MapMul && o.Attr.Const == 0:
			zero++
		case o.Kind == graph.OpConcat && w == side:
			join++
		}
	}
	return zero, join
}

// sideRowsFollowTheTextHalf runs both's and alone's input rows on the CPU
// device over the same rows, tokens and given rows of a ragged count: both's
// side rows are zeros where the taps go and alone's per-layer rows after
// them, to the bit, and the residual rows alike.
func sideRowsFollowTheTextHalf(t *testing.T, both, alone *model.Model) {
	c := both.Cfg
	E, T, W, P := c.NEmbd, c.TapsWidth(), c.SideWidth(), alone.Cfg.SideWidth()
	for _, n := range []int{1, 3, 7, 13} {
		toks, pos := make([]int32, n), make([]int, n)
		given := make([]float32, n*E)
		for i := range toks {
			toks[i], pos[i] = int32((7+i*13)%c.NVocab), 5+i
		}
		for i := range given {
			given[i] = float32(math.Sin(float64(i)*0.37)) * 0.8
		}
		rowsOf := func(m *model.Model, w int, giv bool) (x, side []float32) {
			t.Helper()
			s := testInstance(t, m, 64)
			defer s.Close()
			if s.parts[0].inputs == nil {
				t.Fatalf("%d-row call: the instance has no input rows", n)
			}
			x, side = make([]float32, n*E), make([]float32, n*w)
			for i := range side {
				side[i] = float32(math.NaN())
			}
			var why nn.Decline
			if giv {
				why = s.parts[0].inputs.Given(x, side, given, toks, pos, s.plane(n))
			} else {
				why = s.parts[0].inputs.Embed(x, side, toks, pos, s.plane(n))
			}
			if why != nn.DeclineServes {
				t.Fatalf("%d-row call: the input rows declined (%s)", n, nn.DeclineName(int(why)))
			}
			return x, side
		}
		for _, giv := range []bool{false, true} {
			bx, bs := rowsOf(both, W, giv)
			ax, as := rowsOf(alone, P, giv)
			if !slices.Equal(bx, ax) {
				t.Fatalf("%d rows (given %v): the residual rows differ from the text half's", n, giv)
			}
			for r := range n {
				for i := range T {
					if v := bs[r*W+i]; v != 0 {
						t.Fatalf("%d rows (given %v): row %d's tap value %d is %v, not zero", n, giv, r, i, v)
					}
				}
				for i := range P {
					if g, w := bs[r*W+T+i], as[r*P+i]; math.Float32bits(g) != math.Float32bits(w) {
						t.Fatalf("%d rows (given %v): row %d's per-layer value %d is %v past the taps, the text half's %v",
							n, giv, r, i, g, w)
					}
				}
			}
		}
	}
	t.Logf("token and given rows (1, 3, 7, 13 of them): %d tap zeros, then the text half's %d per-layer values, to the bit", T, P)
}

// sideInputsPicture is a picture of its own size with structure in every
// channel.
func sideInputsPicture() image.Image {
	img := image.NewNRGBA(image.Rect(0, 0, 72, 56))
	for y := range 56 {
		for x := range 72 {
			img.Set(x, y, color.NRGBA{uint8(x * 255 / 71), uint8(y * 255 / 55), uint8((x ^ y) * 4), 255})
		}
	}
	return img
}

// sideInputsAnswerAsTheFixture prefills a text prompt and a picture's on
// both and on ref, every block on d (the CPU device where d is nil), and
// decodes the same tokens past each: both's logits at every step sit within
// sideInputsNMSE of ref's.
func sideInputsAnswerAsTheFixture(t *testing.T, both, ref *model.Model, img image.Image, d *gpu.GPU, where string) {
	toks := make([]int32, 13)
	for i := range toks {
		toks[i] = int32((7 + i*13) % both.Cfg.NVocab)
	}
	prompts := []struct {
		name  string
		spans func(*model.Model) []model.Span
	}{
		{"text", func(*model.Model) []model.Span { return []model.Span{{Tokens: toks}} }},
		{"picture", func(m *model.Model) []model.Span {
			t.Helper()
			pic, err := m.PictureSpan(img)
			if err != nil {
				t.Fatal(err)
			}
			return []model.Span{{Tokens: toks[:5]}, pic, {Tokens: toks[5:9]}}
		}},
	}
	run := func(m *model.Model, spansOf func(*model.Model) []model.Span, next []int32) [][]float32 {
		t.Helper()
		spans := spansOf(m)
		s := testInstance(t, m, 512)
		defer s.Close()
		if d != nil {
			s.SetDeviceFallback(false)
			if err := readyOf(s, jlm.FrontInputPixels); err != nil {
				t.Fatal(err)
			}
			if err := s.SetDevice(d); err != nil {
				t.Fatal(err)
			}
			nb := len(pixelGraphs(m).Blocks)
			if n, pn := s.GPULayers(), rangeOn(s, inputOf(s, jlm.FrontInputPixels)); n != m.Cfg.NLayer || pn != nb {
				t.Fatalf("%d of %d blocks and %d of the picture's %d placed on the card: %v", n, m.Cfg.NLayer, pn, nb, d.Err())
			}
		}
		lg, err := s.PrefillMixed(spans...)
		if err != nil {
			t.Fatal(err)
		}
		out := [][]float32{slices.Clone(lg)}
		for _, tok := range next {
			if lg, err = s.Forward(tok); err != nil {
				t.Fatal(err)
			}
			out = append(out, slices.Clone(lg))
		}
		return out
	}
	for _, p := range prompts {
		want := run(ref, p.spans, nil)
		next := []int32{Greedy(want[0])}
		for range 3 {
			next = append(next, int32((int(next[len(next)-1])*31+11)%both.Cfg.NVocab))
		}
		want = run(ref, p.spans, next)
		got := run(both, p.spans, next)
		worst := 0.0
		for i := range want {
			e, md := nmseOf(got[i], want[i])
			if math.IsNaN(e) || e > sideInputsNMSE {
				t.Fatalf("%s prompt on %s, step %d: NMSE %.3e (max|d| %.3g) from the fixture without per-layer inputs, bound %.0e",
					p.name, where, i, e, md, sideInputsNMSE)
			}
			worst = max(worst, e)
		}
		t.Logf("%s prompt on %s: the prompt and %d decodes at worst NMSE %.3e from the fixture without per-layer inputs",
			p.name, where, len(next), worst)
	}
}
