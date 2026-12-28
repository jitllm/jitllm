package engine

import (
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestRoutedCutSplitsEveryMixture cuts each mixture fixture's blocks at the
// routed experts their front end states (graph.Cut): both halves verify, the
// second binds every expert bank the block binds and the first none, and
// together they bind every weight the block binds.
func TestRoutedCutSplitsEveryMixture(t *testing.T) {
	total := 0
	for _, fx := range moeFixtures() {
		t.Run(fx.name, func(t *testing.T) {
			m, _, _ := openMoE(t, fx.name)
			defer m.Close()
			roles := func(g *graph.Graph) map[jlm.Role]bool {
				rs := map[jlm.Role]bool{}
				for _, o := range g.Ops {
					for _, w := range o.Weight {
						rs[w.Role] = true
					}
				}
				return rs
			}
			cut := 0
			for li := range m.Cfg.NLayer {
				if !m.Cfg.MoEAt(li) {
					continue
				}
				g := m.Composing().BlockGraph(li)
				if g.Routed == (graph.Region{}) {
					t.Fatalf("block %d states no routed experts", li)
				}
				pre, rest, err := graph.Cut(g, g.Routed)
				if err != nil {
					t.Fatalf("block %d: %v", li, err)
				}
				f, _ := m.Inventory(int32(li))
				if err := graph.Verify(pre, f); err != nil {
					t.Fatalf("block %d's first half: %v", li, err)
				}
				if err := graph.Verify(rest, f); err != nil {
					t.Fatalf("block %d's second half: %v", li, err)
				}
				whole, a, b := roles(g), roles(pre), roles(rest)
				banks := 0
				for r := range whole {
					switch {
					case !a[r] && !b[r]:
						t.Errorf("block %d: neither half binds %v", li, r)
					case jlm.ExpertBank(r) && a[r]:
						t.Errorf("block %d: the first half binds the bank %v", li, r)
					case jlm.ExpertBank(r):
						banks++
					}
				}
				if banks == 0 {
					t.Errorf("block %d: the second half binds no bank", li)
				}
				cut++
			}
			total += cut
			t.Logf("%d blocks cut (a family's dense fixture has none)", cut)
		})
	}
	if total == 0 {
		testmodels.Missing(t, "no block was cut")
	}
}

// TestSplitMissedStatesOnePick: each mixture fixture's routed experts, as
// graph.SplitMissed makes them -- one pick the router already made, over
// the card's expert -- verify, hold none of the router, read the selection
// as a word of the row and write the pick's output, and the block as a card
// runs it taking those outputs (graph.SplitAddPicks) verifies. A family
// whose experts it refuses names why; the fixtures that take it are counted,
// and none taking it fails.
func TestSplitMissedStatesOnePick(t *testing.T) {
	took := 0
	for _, fx := range moeFixtures() {
		t.Run(fx.name, func(t *testing.T) {
			m, _, _ := openMoE(t, fx.name)
			defer m.Close()
			for li := range m.Cfg.NLayer {
				if !m.Cfg.MoEAt(li) {
					continue
				}
				g := m.Composing().BlockGraph(li)
				part, w, sk, err := graph.SplitMissed(g)
				if err != nil {
					t.Logf("block %d: %v", li, err)
					return
				}
				f, _ := m.Inventory(int32(li))
				if err := graph.Verify(part, f); err != nil {
					t.Fatalf("block %d's one pick: %v", li, err)
				}
				if got := part.Values[part.In[0]].Width; got != w+1 {
					t.Fatalf("block %d reads a row of %d, not %d+1", li, got, w)
				}
				if o := part.Values[part.Out[0]].Width; o != sk {
					t.Fatalf("block %d writes %d, not %d", li, o, sk)
				}
				card, err := graph.SplitAddPicks(g)
				if err != nil {
					t.Fatalf("block %d: %v", li, err)
				}
				if err := graph.Verify(card, f); err != nil {
					t.Fatalf("block %d as the card runs it: %v", li, err)
				}
				if _, k, n := graph.SplitInput(card); k != m.Cfg.NExpertUsed || n != k*sk {
					t.Fatalf("block %d takes a mask of %d and picks of %d, not %d and %d", li, k, n, m.Cfg.NExpertUsed, m.Cfg.NExpertUsed*sk)
				}
				for _, o := range part.Ops {
					if o.Kind == graph.OpTopK || o.Kind == graph.OpRank {
						t.Fatalf("block %d's one pick holds a %v", li, o.Kind)
					}
				}
				if sel := graph.ExpertSelection(part); sel < 0 || part.Values[sel].Width != 1 {
					t.Fatalf("block %d's one pick selects %d wide", li, part.Values[sel].Width)
				}
				took++
			}
		})
	}
	if took == 0 {
		// No card is read here, only the composed graph, so a mixture
		// fixture is the whole prerequisite (as "no block was cut" above).
		testmodels.Missing(t, "no mixture block states one pick")
	}
	t.Logf("%d blocks state one pick", took)
}
