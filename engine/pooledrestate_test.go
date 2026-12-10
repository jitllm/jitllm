package engine

import (
	"errors"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestAPooledSelectionAtStepIsRestated holds a container whose pooled
// selection an older writer stated (jlm.RankPooledAtStep: every selecting
// block's graph pooling its keys from the history at each step) to the
// upgrade: model.Open refuses it naming the upgrade, not a conversion; the
// upgrade's restatement (convert.StateStored, which `jitllm upgrade` runs)
// states its pooled keys as a history of their own; and the restated
// container answers as the one this build converts, logit for logit, at
// every position of synth-qwen4exp's golden prompt. The older container is
// made from this build's by undoing the statement (unstatePooled). The
// violation: the restated keys turned at each block's last position must
// move the logits.
func TestAPooledSelectionAtStepIsRestated(t *testing.T) {
	m, g, opts := openQ4E(t, "synth-qwen4exp")
	m.Close()
	src, _ := existingModel(testmodels.Path("synth-qwen4exp.gguf"))
	fresh := jlmOf(t, src)
	old := filepath.Join(t.TempDir(), "older.jlm")
	if err := copyContainer(fresh, old); err != nil {
		t.Fatal(err)
	}
	if _, err := jlm.Restate(old, func(_ *jlm.File, c *jlm.Config) (bool, error) { return unstatePooled(c) }); err != nil {
		t.Fatal(err)
	}
	_, err := model.Open(old)
	var ue *model.UpgradeRequiredError
	if !errors.As(err, &ue) || ue.Reconvert {
		t.Fatalf("an older writer's pooled selection opens with %v, not a refusal naming the upgrade", err)
	}
	t.Logf("refused: %v", err)
	stated, err := jlm.Restate(old, convert.StateStored)
	if err != nil || !stated {
		t.Fatalf("the upgrade's restatement: stated %v, %v", stated, err)
	}
	if again, err := jlm.Restate(old, convert.StateStored); err != nil || again {
		t.Fatalf("a restated container restated again: %v, %v", again, err)
	}
	logits := func(path string, edit func(*graph.Graph)) [][]float32 {
		mm, err := model.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer mm.Close()
		if edit != nil {
			rewriteEveryBlock(mm, t, func(g *graph.Graph) *graph.Graph {
				out := *g
				out.Ops = slices.Clone(g.Ops)
				edit(&out)
				return &out
			})
		}
		st := testInstance(t, mm, len(g.IDs)+1, opts...)
		defer st.Close()
		var all [][]float32
		for _, id := range g.IDs {
			lg, err := st.Forward(id)
			if err != nil {
				t.Fatal(err)
			}
			all = append(all, slices.Clone(lg))
		}
		return all
	}
	diff := func(a, b [][]float32) float64 {
		worst := 0.0
		for p := range a {
			for i := range a[p] {
				worst = max(worst, math.Abs(float64(a[p][i]-b[p][i])))
			}
		}
		return worst
	}
	want := logits(fresh, nil)
	if d := diff(logits(old, nil), want); d != 0 {
		t.Errorf("the restated container's logits differ from the converted one's by %v at worst", d)
	}
	late := logits(old, func(g *graph.Graph) {
		for i := range g.Ops {
			if o := &g.Ops[i]; o.Kind == graph.OpRopeTable && o.Attr.Span > 1 {
				o.Attr.Span = 1
			}
		}
	})
	d := diff(late, want)
	t.Logf("restated keys turned at each block's last position: %v at worst", d)
	if !(d > 1e-3) {
		t.Errorf("turned at each block's last position the logits move %v: the gate cannot see the restatement", d)
	}
}

// unstatePooled states c as an older writer did: in each block graph, the
// ops appending the pooled keys as a history of their own go, and the
// selection pools them itself, its norm's scale its weight, the rotary's
// attributes its own; the selection RankPooledAtStep.
func unstatePooled(c *jlm.Config) (bool, error) {
	if c.Selection == nil || c.Selection.Rank != jlm.RankPooled {
		return false, errors.New("the container states no pooled selection")
	}
	var role jlm.Role
	var eps float64
	for i, stored := range c.Blocks.Graphs {
		li := slices.Index(c.Blocks.Of, uint16(i))
		g, err := graph.DecodeUnverified([]byte(stored), li)
		if err != nil {
			return false, err
		}
		s := slices.IndexFunc(g.Ops, func(o graph.Op) bool { return o.Kind == graph.OpSelect && o.Attr.Pooled })
		if s < 0 {
			continue
		}
		sel := g.Ops[s]
		lo := slices.IndexFunc(g.Ops, func(o graph.Op) bool { return o.Kind == graph.OpHistoryRows && o.Attr.Span == sel.Attr.Span })
		hi := slices.IndexFunc(g.Ops, func(o graph.Op) bool {
			return o.Kind == graph.OpKVAppend && len(o.Writes) == 1 && o.Writes[0].Hist == sel.Reads[1].Hist
		})
		if lo < 0 || hi < lo || hi > s {
			return false, errors.New("a pooled selection whose keys' ops are not before it")
		}
		a := sel.Attr
		for _, o := range g.Ops[lo:hi] {
			switch o.Kind {
			case graph.OpNorm:
				role, eps, a.Eps = o.Weight[0].Role, o.Attr.Eps, o.Attr.Eps
			case graph.OpRope:
				a.NRot, a.Base, a.Layout, a.Freqs, a.Mscale = o.Attr.NRot, o.Attr.Base, o.Attr.Layout, o.Attr.Freqs, o.Attr.Mscale
			}
		}
		sel.Attr, sel.Reads, sel.Weight = a, sel.Reads[:1], []graph.Binding{{Role: role, K: a.HeadDim}}
		g.Ops[s] = sel
		n := hi + 1 - lo
		g.Ops = slices.Delete(g.Ops, lo, hi+1)
		if r := &g.Routed; *r != (graph.Region{}) && r.Lo > lo {
			r.Lo, r.Hi = r.Lo-n, r.Hi-n
		}
		b, err := graph.Encode(g)
		if err != nil {
			return false, err
		}
		c.Blocks.Graphs[i] = string(b)
	}
	sel := *c.Selection
	sel.Rank, sel.PoolNorm, sel.Eps = jlm.RankPooledAtStep, role, float32(eps)
	c.Selection = &sel
	return true, nil
}
