package convert

import (
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/tok/jinja"
)

// TestAForeignHistoryIsReadByTheModelsBlockNumber holds that a block reading
// another block's history names it by its place in the model's one block
// space, not by its place in its own inventory.
//
// A graph carries no block of its own: graph.Encode stores no Graph.Block, and
// StateRef.From is the absolute block From-1, copied through unchanged. So a
// run based past the token blocks whose second block reads its first block's
// history would, stated locally and left alone, read the TOKEN blocks' block
// 0 -- a history of the same shape, a graph that verifies, and the wrong rows.
// Nothing downstream can see it: graph.Verify checks a state's version, not
// whose history it is.
func TestAForeignHistoryIsReadByTheModelsBlockNumber(t *testing.T) {
	// A run of two blocks, the second reading the first's history. Its blocks
	// are 32 and 33 of the model's block space and 0 and 1 of their own.
	const base, local = 32, 1
	recipe := &mjGraph{Block: []mjBlockOp{
		{Op: "in", Out: "x", Width: "embd"},
		{Op: "kv_from", At: "0", Out: "past"},
		{Op: "matvec", In: mjNames{"x"}, W: mjNames{"attn_q"}, Rows: "heads * head_dim", Out: "q"},
		{Op: "attend", In: mjNames{"q"}, Hist: mjNames{"past"}, Out: "att"},
		{Op: "matvec", In: mjNames{"att"}, W: mjNames{"attn_output"}, Rows: "embd", Out: "o"},
		{Op: "out", In: mjNames{"o"}},
	}}
	names, err := readTensorNames()
	if err != nil {
		t.Fatal(err)
	}
	if err := recipe.check(names); err != nil {
		t.Fatalf("the run's statement: %v", err)
	}

	c := &jlm.Config{NLayer: 2, NEmbd: 8, NHead: 2, NKVHead: 2, HeadDim: 4, NFFN: 16, RMSEps: 1e-6}
	s := newSource(&jlm.Source{Config: c})
	for b := range int32(2) {
		for _, r := range []struct {
			role jlm.Role
			k, n uint64
		}{{jlm.RoleAttnQ, 8, 8}, {jlm.RoleAttnOut, 8, 8}} {
			s.Tensors = append(s.Tensors, jlm.Tensor{Role: r.role, Block: b, Index: -1, Type: jlm.TypeF32,
				NDim: 2, Dims: [4]uint64{r.k, r.n}})
		}
	}
	used, err := usedGraphs(recipe)
	if err != nil {
		t.Fatal(err)
	}
	g, _, err := blockGraphOf(c, s, local, base+local, jlm.OwnerTokens, recipe, used, jinja.NewDict(), names, nil)
	if err != nil {
		t.Fatalf("the run's second block: %v", err)
	}

	var refs []graph.StateRef
	for i := range g.Ops {
		for _, r := range g.Ops[i].Reads {
			if r.From != 0 {
				refs = append(refs, r)
			}
		}
	}
	if len(refs) != 1 {
		t.Fatalf("VIOLATION: the block reads %d foreign histories, wants the one its statement names", len(refs))
	}
	// From is the absolute block plus one; its statement named block 0 of its
	// own run, which is block base of the model's.
	if got, want := refs[0].From-1, base+0; got != want {
		t.Errorf("VIOLATION: it reads block %d's history; its statement names block 0 of a run based at %d, "+
			"which is block %d of the model", got, base, want)
	}
	if g.Block != base+local {
		t.Errorf("VIOLATION: the graph is block %d, and its place in the model is %d", g.Block, base+local)
	}
}
