package engine

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
	"github.com/jitllm/jitllm/tok"
)

// tagGold is a token classifier's golden (scripts/tokclassgold.py):
// transformers' class over each text, every row's logits, and the
// pipeline's entities under the "simple" and "none" aggregations.
type tagGold struct {
	Dir    string   `json:"dir"`
	Class  string   `json:"class"`
	Labels []string `json:"labels"`
	Bytes  int64    `json:"bytes"`
	Texts  []struct {
		Text     string       `json:"text"`
		IDs      []int32      `json:"ids"`
		Special  []int        `json:"special"`
		Offsets  [][2]int32   `json:"offsets"`
		Logits   [][]float64  `json:"logits"`
		Label    []int32      `json:"label"`
		Score    []float64    `json:"score"`
		Entities []tagGoldEnt `json:"entities"`
		None     []tagGoldEnt `json:"entities_none"`
		Redacted string       `json:"redacted"`
	} `json:"texts"`
}

type tagGoldEnt struct {
	Group     string  `json:"entity_group"`
	Entity    string  `json:"entity"`
	Score     float64 `json:"score"`
	StartByte int     `json:"start_byte"`
	EndByte   int     `json:"end_byte"`
}

// tagScoreTol is how far a probability may sit from the golden's, which
// rounds it to 7 places from transformers' f32.
const tagScoreTol = 2e-5

// tagCardNMSE bounds a card's logits against the host's: the cards read
// 1.8e-10 at worst (the real ModernBERT, 22 blocks on a V100 under CUDA).
const tagCardNMSE = 1e-8

// tagTol bounds a card's readout row against the host's, value by value,
// for the relocation gates.
const tagTol = 2e-2

func tagGolds(t *testing.T) []string {
	t.Helper()
	golds, _ := filepath.Glob(filepath.Join("..", "testdata", "golden", "tokclass", "*.json"))
	if len(golds) == 0 {
		t.Fatal("no goldens -- run scripts/tokclassgold.py gold; this gate proved nothing")
	}
	return golds
}

func readTagGold(t *testing.T, g string) *tagGold {
	t.Helper()
	b, err := os.ReadFile(g)
	if err != nil {
		t.Fatal(err)
	}
	var gold tagGold
	if err := json.Unmarshal(b, &gold); err != nil {
		t.Fatal(err)
	}
	if len(gold.Texts) == 0 || gold.Dir == "" {
		t.Fatalf("%s: no texts or no model directory", g)
	}
	return &gold
}

// tagGoldDir is the model directory golden g was recorded from, under
// $JITLLM_MODELS.
func tagGoldDir(g string) string {
	b, err := os.ReadFile(g)
	if err != nil {
		return ""
	}
	var gold struct {
		Dir string `json:"dir"`
	}
	if json.Unmarshal(b, &gold) != nil {
		return ""
	}
	return gold.Dir
}

// tagModels are the classifier fixtures the five principles' gates run.
func tagModels() []string { return []string{"synth-bert-tokclass", "synth-modernbert-tokclass"} }

func eachTagModel(t *testing.T, fn func(t *testing.T, path string)) {
	for _, name := range tagModels() {
		t.Run(name, func(t *testing.T) { fn(t, jlmOf(t, testmodels.Path(name))) })
	}
}

func openTagModel(t *testing.T, path string) *model.Model {
	t.Helper()
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Cfg.Labels) == 0 {
		m.Close()
		t.Fatal("the container states no token labels")
	}
	if m.Vocab == nil {
		m.Close()
		t.Fatalf("no tokenizer: %v", m.TokErr)
	}
	return m
}

// tagReadoutOf is ids' whole readout from tg, a TagWidth row a token,
// copied.
func tagReadoutOf(t testing.TB, tg *Tagger, ids []int32) []float32 {
	t.Helper()
	n, w := len(ids), tg.st.c.NEmbd
	if err := tg.st.TagRows(ids, tg.rows[:n*w]); err != nil {
		t.Fatal(err)
	}
	req := tg.req[:TagRequestWords(n)]
	clear(req)
	if err := tg.st.TagReadout(tg.rows, n, req, tg.out); err != nil {
		t.Fatal(err)
	}
	out := slices.Clone(tg.out[:n*TagWidth(len(tg.Labels()))])
	for _, v := range out {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatal("a non-finite readout")
		}
	}
	return out
}

// tagIDsOf is every principle text's ids, its specials among them.
func tagIDsOf(t testing.TB, m *model.Model) [][]int32 {
	t.Helper()
	var out [][]int32
	for _, s := range embedPrincipleTexts() {
		ids, _, err := m.Vocab.EncodeOffsets(s, true, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, ids)
	}
	return out
}

func tagEach(t testing.TB, m *model.Model, tg *Tagger) [][]float32 {
	t.Helper()
	var out [][]float32
	for _, ids := range tagIDsOf(t, m) {
		out = append(out, tagReadoutOf(t, tg, ids))
	}
	return out
}

// tagLogits is row r's logits out of a readout of labels labels.
func tagLogits(ro []float32, labels, r int) []float32 {
	tw := TagWidth(labels)
	return ro[r*tw+TagColProbs+labels : r*tw+TagColProbs+2*labels]
}

// tagAgainstGold holds tg to gold text by text: the ids and byte offsets,
// every row's logits within hfNMSE, the label and probability of every row,
// the pipeline's spans under both aggregations and the redaction. It is
// every text's readout and the worst NMSE.
func tagAgainstGold(t *testing.T, m *model.Model, tg *Tagger, gold *tagGold) ([][]float32, float64) {
	t.Helper()
	L := len(gold.Labels)
	tw := TagWidth(L)
	worst := 0.0
	var outs [][]float32
	for k, tx := range gold.Texts {
		ids, offs, err := m.Vocab.EncodeOffsets(tx.Text, true, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(ids, tx.IDs) {
			t.Errorf("text %d: ids\n  ours      %v\n  reference %v", k, ids, tx.IDs)
			outs = append(outs, nil)
			continue
		}
		for i, o := range offs {
			if tx.Special[i] == 0 && (o.Start != tx.Offsets[i][0] || o.End != tx.Offsets[i][1]) {
				t.Errorf("text %d token %d: bytes [%d,%d), reference %v", k, i, o.Start, o.End, tx.Offsets[i])
			}
		}
		ro := tagReadoutOf(t, tg, ids)
		outs = append(outs, ro)
		for r := range ids {
			nmse := hfRowNMSE(tagLogits(ro, L, r), tx.Logits[r])
			if math.IsNaN(nmse) || math.IsInf(nmse, 0) || nmse > hfNMSE {
				t.Fatalf("text %d row %d: logits NMSE %.3e against transformers (bound %.0e)", k, r, nmse, hfNMSE)
			}
			worst = max(worst, nmse)
			if got := int32(ro[r*tw+TagColLabel]); got != tx.Label[r] {
				t.Errorf("text %d row %d: label %d, transformers %d", k, r, got, tx.Label[r])
			}
			if d := math.Abs(float64(ro[r*tw+TagColScore]) - tx.Score[r]); !(d <= tagScoreTol) {
				t.Errorf("text %d row %d: score %.7f, transformers %.7f", k, r, ro[r*tw+TagColScore], tx.Score[r])
			}
		}
		spans, err := tg.Tag(tx.Text)
		if err != nil {
			t.Fatal(err)
		}
		sameSpans(t, k, "simple", spans, tx.Entities, func(e tagGoldEnt) string { return e.Group })
		none, err := tg.Tag(tx.Text, WithAggregation(AggNone))
		if err != nil {
			t.Fatal(err)
		}
		sameSpans(t, k, "none", none, tx.None, func(e tagGoldEnt) string { return e.Entity })
		red, err := tg.Redact(tx.Text)
		if err != nil {
			t.Fatal(err)
		}
		if red != tx.Redacted {
			t.Errorf("text %d: redacted\n  ours      %q\n  reference %q", k, red, tx.Redacted)
		}
	}
	return outs, worst
}

func sameSpans(t *testing.T, k int, agg string, got []Span, want []tagGoldEnt, label func(tagGoldEnt) string) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("text %d (%s): %d spans, the pipeline %d\n  ours      %+v\n  reference %+v", k, agg, len(got), len(want), got, want)
		return
	}
	for i, s := range got {
		w := want[i]
		if s.Start != w.StartByte || s.End != w.EndByte || s.Label != label(w) {
			t.Errorf("text %d (%s) span %d: %s [%d,%d), the pipeline %s [%d,%d)", k, agg, i, s.Label, s.Start, s.End, label(w), w.StartByte, w.EndByte)
		}
		if d := math.Abs(float64(s.Score) - w.Score); !(d <= tagScoreTol) {
			t.Errorf("text %d (%s) span %d: score %.7f, the pipeline %.7f", k, agg, i, s.Score, w.Score)
		}
	}
}

// TestTaggerMatchesTransformers holds each token classifier to
// transformers' class and pipeline (scripts/tokclassgold.py) on each CPU
// tier, and each card with every block placed and with half of them against
// the host.
func TestTaggerMatchesTransformers(t *testing.T) {
	for _, g := range tagGolds(t) {
		gold := readTagGold(t, g)
		t.Run(strings.TrimSuffix(filepath.Base(g), ".json"), func(t *testing.T) {
			m := openTagModel(t, hfContainer(t, gold.Dir))
			defer m.Close()
			if !slices.Equal(m.Cfg.Labels, gold.Labels) {
				t.Fatalf("labels %v, the class's %v", m.Cfg.Labels, gold.Labels)
			}
			var host [][]float32
			for _, tier := range []string{"", "cpu:sse"} {
				name := tier
				if name == "" {
					name = "cpu"
				}
				t.Run(name, func(t *testing.T) {
					opts := []Option{WithKVF16(false)}
					if tier != "" {
						opts = append(opts, WithDevices(tier))
					}
					tg, err := NewTagger(m, opts...)
					if err != nil {
						t.Fatal(err)
					}
					defer tg.Close()
					outs, worst := tagAgainstGold(t, m, tg, gold)
					t.Logf("%d texts, worst logits NMSE %.2e", len(gold.Texts), worst)
					if tier == "" {
						host = outs
					}
				})
			}
			if host == nil {
				t.Fatal("the host arm did not run")
			}
			tagOnCards(t, m, gold, host)
		})
	}
}

// tagOnCards runs gold's texts with every block of m and with half of them
// on each card, each row's logits held to the host's.
func tagOnCards(t *testing.T, m *model.Model, gold *tagGold, host [][]float32) {
	L, nb := len(gold.Labels), m.Cfg.NLayer
	tw := TagWidth(L)
	for _, spec := range testdevices.Specs("cuda", "vulkan", "metal") {
		t.Run(spec, func(t *testing.T) {
			for _, n := range []int{nb / 2, -1} {
				g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff)}, testTierOpts(t)...)...)
				if err != nil || g == nil {
					noDevice(t, spec, err)
				}
				tg, err := NewTagger(m, WithKVF16(false))
				if err != nil {
					t.Fatal(err)
				}
				if err := tg.SetDeviceLayers(g, n); err != nil {
					t.Fatal(err)
				}
				placed := tg.DeviceBlocks()
				if n < 0 && placed != nb || n >= 0 && placed != n {
					t.Fatalf("placed %d blocks, offered %d of %d: %v %s", placed, n, nb, tg.DeviceDeclines(), g.Err())
				}
				s0 := g.Stats().Submits
				worst, flips := 0.0, 0
				for k, tx := range gold.Texts {
					if host[k] == nil {
						continue
					}
					ro := tagReadoutOf(t, tg, tx.IDs)
					for r := range tx.IDs {
						hl := tagLogits(host[k], L, r)
						h64 := make([]float64, L)
						for i, v := range hl {
							h64[i] = float64(v)
						}
						nmse := hfRowNMSE(tagLogits(ro, L, r), h64)
						if math.IsNaN(nmse) || nmse > tagCardNMSE {
							t.Fatalf("%d blocks on %s, text %d row %d: logits NMSE %.3e against the host (bound %.0e)", placed, spec, k, r, nmse, tagCardNMSE)
						}
						worst = max(worst, nmse)
						if ro[r*tw+TagColLabel] != host[k][r*tw+TagColLabel] {
							flips++
							if m := tagMargin(hl); m > 1e-2 {
								t.Errorf("%d blocks on %s, text %d row %d: label %v, the host's %v by a margin of %.4f",
									placed, spec, k, r, ro[r*tw+TagColLabel], host[k][r*tw+TagColLabel], m)
							}
						}
					}
				}
				if s := g.Stats().Submits - s0; s < len(gold.Texts) {
					t.Fatalf("%d submission(s) for %d texts: the placed blocks did not run on the card", s, len(gold.Texts))
				}
				t.Logf("%d of %d blocks on %s: worst logits NMSE to the host %.2e, %d label(s) on a near tie moved", placed, nb, spec, worst, flips)
				tg.Close()
				g.Close()
			}
		})
	}
}

// tagMargin is how far a row's largest logit stands above its second.
func tagMargin(lg []float32) float64 {
	a, b := math.Inf(-1), math.Inf(-1)
	for _, v := range lg {
		switch x := float64(v); {
		case x > a:
			a, b = x, a
		case x > b:
			b = x
		}
	}
	return a - b
}

// withPool has m's readout graph rewritten by f until the returned func
// runs; an instance made in between composes the rewrite.
func withPool(t *testing.T, m *model.Model, f func(*graph.Graph) *graph.Graph) func() {
	t.Helper()
	s := m.FrontGraphs()
	if s.Pool == nil {
		t.Fatal("the model states no readout")
	}
	set := *s
	set.Pool = f(s.Pool)
	m.Front.Mu.Lock()
	was := m.Front.Set
	m.Front.Set = &set
	m.Front.Mu.Unlock()
	return func() {
		m.Front.Mu.Lock()
		m.Front.Set = was
		m.Front.Mu.Unlock()
	}
}

// opWith is the index of g's first op of kind k whose first weight is role
// r, -1 where none is.
func opWith(g *graph.Graph, k graph.OpKind, r jlm.Role) int {
	return slices.IndexFunc(g.Ops, func(o graph.Op) bool {
		return o.Kind == k && len(o.Weight) > 0 && o.Weight[0].Role == r
	})
}

// noHeadNorm is the readout with the prediction head's LayerNorm gone, its
// readers reading its input.
func noHeadNorm(t *testing.T) func(*graph.Graph) *graph.Graph {
	return func(g *graph.Graph) *graph.Graph {
		i := opWith(g, graph.OpLayerNorm, jlm.RoleScorerNorm)
		if i < 0 {
			t.Fatal("the readout has no head norm")
		}
		from, to := g.Ops[i].Out[0], g.Ops[i].In[0]
		out := *g
		out.Ops = slices.Delete(slices.Clone(g.Ops), i, i+1)
		for j := range out.Ops {
			out.Ops[j].In = slices.Clone(out.Ops[j].In)
			for a, v := range out.Ops[j].In {
				if v == from {
					out.Ops[j].In[a] = to
				}
			}
		}
		return &out
	}
}

// noClassifierBias is the readout with the classifier's bias unread.
func noClassifierBias(t *testing.T) func(*graph.Graph) *graph.Graph {
	return func(g *graph.Graph) *graph.Graph {
		i := opWith(g, graph.OpMatVec, jlm.RoleScorerOut)
		if i < 0 || len(g.Ops[i].Weight) < 2 {
			t.Fatal("the readout reads no classifier bias")
		}
		out := *g
		out.Ops = slices.Clone(g.Ops)
		out.Ops[i].Weight = out.Ops[i].Weight[:1]
		return &out
	}
}

// bypass is g without the ops drop, each reader of a value alias names, the
// graph's outputs among them, reading the value it names instead.
func bypass(g *graph.Graph, drop []int, alias map[graph.ValueID]graph.ValueID) *graph.Graph {
	out := *g
	out.Ops = nil
	for i, o := range g.Ops {
		if slices.Contains(drop, i) {
			continue
		}
		o.In = slices.Clone(o.In)
		for a, v := range o.In {
			if to, ok := alias[v]; ok {
				o.In[a] = to
			}
		}
		out.Ops = append(out.Ops, o)
	}
	out.Out = slices.Clone(g.Out)
	for a, v := range out.Out {
		if to, ok := alias[v]; ok {
			out.Out[a] = to
		}
	}
	return &out
}

// firstReader is the index of the first op of g reading v, -1 where none does.
func firstReader(g *graph.Graph, v graph.ValueID) int {
	return slices.IndexFunc(g.Ops, func(o graph.Op) bool { return slices.Contains(o.In, v) })
}

// noHeadDense is the readout with the prediction head's dense layer and its
// GELU gone, the head's norm reading the final norm's rows.
func noHeadDense(t *testing.T) func(*graph.Graph) *graph.Graph {
	return func(g *graph.Graph) *graph.Graph {
		i := opWith(g, graph.OpMatVec, jlm.RoleScorer)
		if i < 0 {
			t.Fatal("the readout has no head dense layer")
		}
		k := firstReader(g, g.Ops[i].Out[0])
		if k < 0 || g.Ops[k].Kind != graph.OpExpr {
			t.Fatal("the head's dense layer is read by no activation")
		}
		return bypass(g, []int{i, k}, map[graph.ValueID]graph.ValueID{g.Ops[k].Out[0]: g.Ops[i].In[0]})
	}
}

// tanhGELU is g with each erf GELU (0.5 a (1 + erf(a / sqrt 2))) in its
// expressions written as GELU's tanh form.
func tanhGELU(t *testing.T) func(*graph.Graph) *graph.Graph {
	return func(g *graph.Graph) *graph.Graph {
		hit := false
		out := *g
		out.Ops = slices.Clone(g.Ops)
		for i, o := range out.Ops {
			if o.Kind != graph.OpExpr {
				continue
			}
			k := slices.IndexFunc(o.Attr.Expr, func(x graph.Term) bool { return x.Fn == graph.MapErf })
			if k < 0 {
				continue
			}
			out.Ops[i].Attr.Expr = tanhGELUTerms(t, o.Attr.Expr, k)
			hit = true
		}
		if !hit {
			return g
		}
		return &out
	}
}

// tanhGELUTerms is ex with its erf term k, of a times 1/sqrt 2 at term k-1,
// replaced by tanh(sqrt(2/pi) (a + 0.044715 a^3)).
func tanhGELUTerms(t *testing.T, ex []graph.Term, k int) []graph.Term {
	j := k - 1
	if j < 0 || ex[k].Args[0] != (graph.Arg{Kind: graph.ArgTerm, Index: j}) || ex[j].Fn != graph.MapMul {
		t.Fatalf("the erf term %d does not read a scaled operand: %+v", k, ex)
	}
	a := ex[j].Args[0]
	if a.Kind == graph.ArgConst {
		a = ex[j].Args[1]
	}
	out := slices.Clone(ex[:j])
	term := func(fn graph.MapFn, x, y graph.Arg) graph.Arg {
		out = append(out, graph.Term{Fn: fn, Args: [3]graph.Arg{x, y}})
		return graph.Arg{Kind: graph.ArgTerm, Index: len(out) - 1}
	}
	num := func(v float64) graph.Arg { return graph.Arg{Kind: graph.ArgConst, Const: v} }
	cube := term(graph.MapMul, a, term(graph.MapMul, a, a))
	inner := term(graph.MapMul, num(0.7978845608028654), term(graph.MapAdd, a, term(graph.MapMul, num(0.044715), cube)))
	th := term(graph.MapTanh, inner, graph.Arg{})
	shift := th.Index - k
	for _, x := range ex[k+1:] {
		for a := range x.Args {
			if x.Args[a].Kind != graph.ArgTerm {
				continue
			}
			switch idx := x.Args[a].Index; {
			case idx == j || idx == k:
				x.Args[a].Index = th.Index
			case idx > k:
				x.Args[a].Index = idx + shift
			}
		}
		out = append(out, x)
	}
	return out
}

// noTokenTypes is the model's entry without the token type rows added.
func noTokenTypes(t *testing.T, m *model.Model) func() {
	t.Helper()
	s := m.FrontGraphs()
	set := *s
	hit := 0
	for _, e := range []**graph.Graph{&set.Embed, &set.CpuEmbed} {
		g := *e
		if g == nil {
			continue
		}
		i := slices.IndexFunc(g.Ops, func(o graph.Op) bool { return len(o.Weight) > 0 && o.Weight[0].Role == jlm.RoleTokenTypes })
		if i < 0 {
			continue
		}
		k := firstReader(g, g.Ops[i].Out[0])
		if k < 0 || g.Ops[k].Kind != graph.OpAdd {
			t.Fatal("the token type rows are added by no add")
		}
		other := g.Ops[k].In[0]
		if other == g.Ops[i].Out[0] {
			other = g.Ops[k].In[1]
		}
		*e = bypass(g, []int{i, k}, map[graph.ValueID]graph.ValueID{g.Ops[k].Out[0]: other})
		hit++
	}
	if hit == 0 {
		t.Fatal("the entry adds no token type rows")
	}
	m.Front.Mu.Lock()
	was := m.Front.Set
	m.Front.Set = &set
	m.Front.Mu.Unlock()
	return func() {
		m.Front.Mu.Lock()
		m.Front.Set = was
		m.Front.Mu.Unlock()
	}
}

// TestTokClassFeaturesAreLoadBearing removes each feature of the classifier
// fixtures' graphs and requires the logits to leave transformers' by more
// than TestTaggerMatchesTransformers' bound: the classifier's bias, the
// blocks' erf GELU, ModernBERT's head (its dense layer, its erf GELU and its
// norm) and local window, and BERT's token type rows.
func TestTokClassFeaturesAreLoadBearing(t *testing.T) {
	for _, name := range tagModels() {
		t.Run(name, func(t *testing.T) {
			gold := readTagGold(t, filepath.Join("..", "testdata", "golden", "tokclass", name+".json"))
			m := openTagModel(t, hfContainer(t, gold.Dir))
			defer m.Close()
			L := len(gold.Labels)
			worst := func() float64 {
				tg, err := NewTagger(m, WithKVF16(false))
				if err != nil {
					t.Fatal(err)
				}
				defer tg.Close()
				w := 0.0
				for _, tx := range gold.Texts {
					ro := tagReadoutOf(t, tg, tx.IDs)
					for r := range tx.IDs {
						w = max(w, hfRowNMSE(tagLogits(ro, L, r), tx.Logits[r]))
					}
				}
				return w
			}
			base := worst()
			if !(base <= hfNMSE) {
				t.Fatalf("the fixture itself reads NMSE %.3e (bound %.0e)", base, hfNMSE)
			}
			type violation struct {
				what string
				on   func() func()
			}
			vs := []violation{
				{"no classifier bias", func() func() { return withPool(t, m, noClassifierBias(t)) }},
				{"tanh GELU in the blocks", func() func() { return rewriteEveryBlock(m, t, tanhGELU(t)) }},
			}
			if strings.Contains(name, "modernbert") {
				vs = append(vs,
					violation{"no head dense layer", func() func() { return withPool(t, m, noHeadDense(t)) }},
					violation{"tanh GELU in the head", func() func() { return withPool(t, m, tanhGELU(t)) }},
					violation{"no head norm", func() func() { return withPool(t, m, noHeadNorm(t)) }},
					violation{"no local window", func() func() { return rewriteEveryBlock(m, t, unwindowed(t)) }})
			} else {
				vs = append(vs, violation{"no token type rows", func() func() { return noTokenTypes(t, m) }})
			}
			for _, v := range vs {
				undo := v.on()
				w := worst()
				undo()
				t.Logf("%s: NMSE %.3e against the fixture's %.3e", v.what, w, base)
				if !(w > hfNMSE) {
					t.Errorf("%s: NMSE %.3e within the bound %.0e -- the gate cannot see it", v.what, w, hfNMSE)
				}
			}
		})
	}
}

// TestTaggerWindowsOwnTheirTokens reads a text longer than a window in
// windows and holds each token's label and probability to the window it is
// most central in, read alone.
func TestTaggerWindowsOwnTheirTokens(t *testing.T) {
	const room, stride = 40, 10
	for _, name := range tagModels() {
		t.Run(name, func(t *testing.T) {
			gold := readTagGold(t, filepath.Join("..", "testdata", "golden", "tokclass", name+".json"))
			m := openTagModel(t, hfContainer(t, gold.Dir))
			defer m.Close()
			text := gold.Texts[len(gold.Texts)-1].Text
			ids, _, err := m.Vocab.EncodeOffsets(text, false, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			n := len(ids)
			if n <= 2*room {
				t.Fatalf("%d tokens: the text needs more than two windows of %d", n, room)
			}
			tg, err := NewTagger(m, WithKVF16(false))
			if err != nil {
				t.Fatal(err)
			}
			defer tg.Close()
			pre, post := tg.specials()
			want := make([]TokenTag, n)
			far := make([]int, n)
			for i := range far {
				far[i] = -1
			}
			buf := make([]TokenTag, tg.MaxTokens())
			windows := 0
			for a := 0; ; a += room - stride {
				b := min(a+room, n)
				win := slices.Concat(pre, ids[a:b], post)
				if err := tg.TagIDs(win, buf); err != nil {
					t.Fatal(err)
				}
				windows++
				for j := a; j < b; j++ {
					if d := min(j-a, b-1-j); d > far[j] {
						far[j], want[j] = d, buf[len(pre)+j-a]
					}
				}
				if b == n {
					break
				}
			}
			spans, err := tg.Tag(text, WithWindow(room), WithStride(stride), WithAggregation(AggNone), WithIgnoreLabels())
			if err != nil {
				t.Fatal(err)
			}
			if len(spans) != n {
				t.Fatalf("%d spans for %d tokens", len(spans), n)
			}
			for j, s := range spans {
				if s.Label != m.Cfg.Labels[want[j].Label] || s.Score != want[j].Score {
					t.Errorf("token %d: %s %.7f, its window's %s %.7f", j, s.Label, s.Score, m.Cfg.Labels[want[j].Label], want[j].Score)
				}
			}
			t.Logf("%d tokens in %d windows of %d, stride %d", n, windows, room, stride)
		})
	}
}

// tagPagesWithTheSameAnswer is TestPagingDoesNotChangeTheAnswer on a token
// classifier: the readouts under budgets below the model, bit for bit the
// resident run's, each arm reading pages again.
func tagPagesWithTheSameAnswer(t *testing.T, path string) {
	run := func(frames int) ([][]float32, int64, int, int) {
		m := openTagModel(t, path)
		defer m.Close()
		var opts []Option
		if frames > 0 {
			opts = append(opts, WithPageBudget(sched.Bytes(uint64(frames)*m.PageSize())))
		}
		tg, err := NewTagger(m, opts...)
		if err != nil {
			t.Fatal(err)
		}
		defer tg.Close()
		out := tagEach(t, m, tg)
		_, reads, _ := m.PageStats(tg.st.fr)
		return out, reads, m.Container.NPages(), m.Cfg.NLayer
	}
	whole, once, pages, nb := run(0)
	tried := 0
	for _, frames := range []int{1, nb / 2, nb - 1} {
		if frames < 1 || frames >= nb || frames == tried {
			continue
		}
		tried = frames
		paged, reads, _, _ := run(frames)
		if reads <= once {
			t.Fatalf("a budget of %d of the %d block pages read %d, the resident run %d: nothing was evicted", frames, pages, reads, once)
		}
		sameVectors(t, "paged", whole, paged)
		t.Logf("%d frame(s) of %d block pages: %d page reads against %d resident", frames, pages, reads, once)
	}
	if tried == 0 {
		t.Fatalf("%d block(s): no budget below the model evicts", nb)
	}
}

// tagOpenHonoursAPageBudget is TestOpenHonoursAPageBudget on a token
// classifier.
func tagOpenHonoursAPageBudget(t *testing.T, path string) {
	full := openTagModel(t, path)
	defer full.Close()
	tight := openTagModel(t, path)
	defer tight.Close()
	if in := tight.PageFaults(); in != 0 {
		t.Errorf("%d page-ins during open", in)
	}
	var allPages uint64
	for i := 0; i < tight.Container.NPages(); i++ {
		allPages += tight.Container.PageBytes(i)
	}
	a, err := NewTagger(full)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := NewTagger(tight, WithPageBudget(sched.Bytes(1)))
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	if got := b.st.fr.Budget(); got == 0 || got >= allPages {
		t.Fatalf("budget is %d bytes against %d of pages: it did not bind", got, allPages)
	}
	sameVectors(t, "under a one-page budget", tagEach(t, full, a), tagEach(t, tight, b))
	_, reads, _ := tight.PageStats(b.st.fr)
	t.Logf("budget %d of %d page bytes: %d page reads", b.st.fr.Budget(), allPages, reads)
}

// tagLeaseFaultsItsBlocksIn is TestForwardBatchFaultsItsBlocksIn on a token
// classifier: two sessions on one served instance of one frame, each text
// tagged on a lease (TaggerFor), every readout the resident tagger's.
func tagLeaseFaultsItsBlocksIn(t *testing.T, path string) {
	full := openTagModel(t, path)
	ref, err := NewTagger(full)
	if err != nil {
		t.Fatal(err)
	}
	want := tagEach(t, full, ref)
	ref.Close()
	full.Close()

	m := openTagModel(t, path)
	defer m.Close()
	if !budgetEvicts(m, 1) {
		t.Fatalf("%d block(s): one frame holds the model", m.Cfg.NLayer)
	}
	in, err := NewInstance(m, TagMaxTokens(m), WithPageBudget(sched.Bytes(1)))
	if err != nil {
		t.Fatal(err)
	}
	pool := NewPool()
	defer pool.Close()
	if err := pool.Serve(in, 0); err != nil {
		in.Close()
		t.Fatal(err)
	}
	const nsess = 2
	var sess [nsess]*Session
	var tgs [nsess]*Tagger
	for k := range sess {
		if tgs[k], err = TaggerFor(m); err != nil {
			t.Fatal(err)
		}
		if sess[k], err = pool.NewSession(tgs[k].MaxTokens()); err != nil {
			t.Fatal(err)
		}
		defer sess[k].Close()
	}
	ids := tagIDsOf(t, m)
	got := make([][]float32, len(ids))
	for i := range ids {
		k := i % nsess
		if err := sess[k].Run(t.Context(), PhasePrefill, func(in *Instance) error {
			tgs[k].Use(in)
			got[i] = tagReadoutOf(t, tgs[k], ids[i])
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
	_, reads, _ := m.PageStats(in.fr)
	if reads <= int64(m.Container.NPages()) {
		t.Fatalf("%d page reads for %d block pages: nothing was evicted", reads, m.Container.NPages())
	}
	sameVectors(t, "on leases of a one-frame instance", want, got)
}

// tagAllocs is TestDecodeDoesNotAllocate on a token classifier: warm
// TagIDs calls make zero engine allocations, on the host (g nil) and with
// every block on g.
func tagAllocs(t *testing.T, m *model.Model, g *gpu.GPU) {
	tg, err := NewTagger(m, WithKVF16(false), WithPageBudget(sched.Bytes(1<<40)))
	if err != nil {
		t.Fatal(err)
	}
	defer tg.Close()
	if g != nil {
		if err := tg.SetDeviceLayers(g, -1); err != nil {
			t.Fatal(err)
		}
		if tg.DeviceBlocks() != m.Cfg.NLayer {
			t.Fatalf("the card took %d of %d blocks: %v %s", tg.DeviceBlocks(), m.Cfg.NLayer, tg.DeviceDeclines(), g.Err())
		}
	}
	ids := tagIDsOf(t, m)
	out := make([]TokenTag, tg.MaxTokens())
	one := func() {
		for _, x := range ids {
			if err := tg.TagIDs(x, out); err != nil {
				t.Fatal(err)
			}
		}
	}
	one()
	one()
	var s0 int
	if g != nil {
		s0 = g.Stats().Submits
	}
	if w := countAllocs(one); w.engine != 0 {
		t.Errorf("%d engine allocations over %d warm taggings:\n%s", w.engine, len(ids), w.where)
	}
	lids, loffs, err := m.Vocab.EncodeOffsets(strings.Repeat(strings.Join(embedPrincipleTexts(), " ")+" ", 4), false, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	o := tagOptsOf(nil)
	o.window = 32
	if len(lids) <= 2*o.window {
		t.Fatalf("%d tokens: the text needs more than two windows of %d", len(lids), o.window)
	}
	dst := make([]Span, 0, len(lids))
	long := func() {
		if dst, err = tg.spans(dst[:0], lids, loffs, &o); err != nil {
			t.Fatal(err)
		}
	}
	long()
	long()
	if w := countAllocs(long); w.engine != 0 {
		t.Errorf("%d engine allocations over a warm tagging of %d tokens in windows of %d:\n%s", w.engine, len(lids), o.window, w.where)
	}
	if g != nil {
		if s := g.Stats().Submits - s0; s < len(ids) {
			t.Fatalf("%d submission(s) for %d texts: the blocks did not run on the card", s, len(ids))
		}
	}
}

func tagDoesNotAllocate(t *testing.T, path string, specs []string) {
	m := openTagModel(t, path)
	defer m.Close()
	t.Run("host", func(t *testing.T) { tagAllocs(t, m, nil) })
	for _, spec := range specs {
		t.Run(spec, func(t *testing.T) {
			g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff)}, testTierOpts(t)...)...)
			if err != nil || g == nil {
				noDevice(t, spec, err)
			}
			defer g.Close()
			tagAllocs(t, m, g)
		})
	}
}

// taggerEncoder is a token classifier's readout for the relocation gates:
// each principle text's whole readout.
func taggerEncoder(t *testing.T, m *model.Model) *encoderRun {
	t.Helper()
	tg, err := TaggerFor(m)
	if err != nil {
		t.Fatal(err)
	}
	ids := tagIDsOf(t, m)
	return &encoderRun{m: m, n: len(ids), tol: tagTol,
		run: func(t *testing.T, in *Instance, i int) []float32 {
			tg.Use(in)
			return tagReadoutOf(t, tg, ids[i])
		},
		long: func(t *testing.T, in *Instance, n int) {
			tg.Use(in)
			x := make([]int32, n)
			for k := range x {
				x[k] = int32(1 + (4*k+1)%(m.Cfg.NVocab-1))
			}
			tagReadoutOf(t, tg, x)
		}}
}

// longTagText is a text of more than k windows of tg's tokens: a run of
// plain prose with the gold's first text inside it.
func longTagText(t *testing.T, tg *Tagger, gold *tagGold, k int) (string, []int32, []tok.Offset) {
	t.Helper()
	filler := "the weather was mild and the river ran slowly past the old mill while the town slept. "
	for reps := 8; ; reps *= 2 {
		text := strings.Repeat(filler, reps) + gold.Texts[0].Text + " " + strings.Repeat(filler, reps)
		ids, offs, err := tg.m.Vocab.EncodeOffsets(text, false, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if len(ids) > k*tg.MaxTokens() {
			return text, ids, offs
		}
	}
}

// TestTagReadsALongTextInBoundedRows tags a text of several windows, its
// prose a run of plain tokens longer than the instance's rows, and holds
// each span to the windows' labels read alone, grouped as the simple
// strategy groups them, its score the mean of its tokens' read alone.
func TestTagReadsALongTextInBoundedRows(t *testing.T) {
	for _, g := range tagGolds(t) {
		gold := readTagGold(t, g)
		t.Run(strings.TrimSuffix(filepath.Base(g), ".json"), func(t *testing.T) {
			m := openTagModel(t, hfContainer(t, gold.Dir))
			defer m.Close()
			tg, err := NewTagger(m, WithKVF16(false))
			if err != nil {
				t.Fatal(err)
			}
			defer tg.Close()
			text, ids, offs := longTagText(t, tg, gold, 3)
			n := len(ids)
			pre, post := tg.specials()
			room := tg.MaxTokens() - len(pre) - len(post)
			step := room - room/4
			want := make([]TokenTag, n)
			far := slices.Repeat([]int{-1}, n)
			buf := make([]TokenTag, tg.MaxTokens())
			for a := 0; ; a += step {
				b := min(a+room, n)
				if err := tg.TagIDs(slices.Concat(pre, ids[a:b], post), buf); err != nil {
					t.Fatal(err)
				}
				for j := a; j < b; j++ {
					if d := min(j-a, b-1-j); d > far[j] {
						far[j], want[j] = d, buf[len(pre)+j-a]
					}
				}
				if b == n {
					break
				}
			}
			labels := m.Cfg.Labels
			var spans []Span
			longest := 0
			for _, gr := range groupTags(want, labels, AggSimple) {
				longest = max(longest, gr[1]-gr[0])
				ent := entityOf(labels[want[gr[0]].Label])
				if ent == "O" {
					continue
				}
				sum := 0.0
				for _, w := range want[gr[0]:gr[1]] {
					sum += float64(w.Score)
				}
				spans = append(spans, Span{Start: int(offs[gr[0]].Start), End: int(offs[gr[1]-1].End), Label: ent,
					Score: float32(sum / float64(gr[1]-gr[0]))})
			}
			got, err := tg.Tag(text)
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != len(spans) {
				t.Fatalf("%d spans, the windows' %d", len(got), len(spans))
			}
			for i, s := range got {
				w := spans[i]
				if s.Start != w.Start || s.End != w.End || s.Label != w.Label || math.Abs(float64(s.Score-w.Score)) > 1e-5 {
					t.Errorf("span %d: %+v, the windows' %+v", i, s, w)
				}
			}
			t.Logf("%d tokens, %d rows an instance, %d spans, longest run %d tokens", n, tg.MaxTokens(), len(got), longest)
		})
	}
}
