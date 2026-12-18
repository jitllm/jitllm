package convert

import (
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestThePictureBlockIsStatedAsABlock builds a picture block's graph from the
// statement, through the same path a token block's graph is built through, and
// holds that it binds what the source carries. A picture block is a block: its
// graph is ops over its own weights, and the only thing that was special about
// it was that it had no way to be stated.
func TestThePictureBlockIsStatedAsABlock(t *testing.T) {
	dir := testmodels.Path("synth-hf-qwen35")
	if _, err := dirFiles(dir).read("config.json"); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
	}
	s := hfSourceLazy(t, dir)
	if s.Vision == nil {
		t.Fatal("VIOLATION: the source states no picture side, so this gate proved nothing")
	}
	hc, err := readHFConfig(dirFiles(dir))
	if err != nil {
		t.Fatal(err)
	}
	ha, err := hfArchFor(dirFiles(dir), hc, "")
	if err != nil {
		t.Fatal(err)
	}
	var run *hfBlockRun
	for i := range ha.blockRuns {
		if ha.blockRuns[i].graph != nil {
			run = &ha.blockRuns[i]
		}
	}
	if run == nil {
		t.Fatal("VIOLATION: no run of blocks states a graph, so this gate proved nothing")
	}

	names, err := readTensorNames()
	if err != nil {
		t.Fatal(err)
	}
	rc := runConfig(s.Vision)
	if rc.NEmbd == 0 || rc.NLayer == 0 {
		t.Fatalf("VIOLATION: the run's blocks are %d of width %d", rc.NLayer, rc.NEmbd)
	}
	src, err := hfKeys(mustRead(t, dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	used, err := usedGraphs(run.graph)
	if err != nil {
		t.Fatal(err)
	}
	g, unbound, err := blockGraphOf(rc, s, 0, int(s.Config.NLayer), jlm.OwnerOther, run.graph, used, src, names, nil)
	if err != nil {
		t.Fatalf("the picture block's stated graph: %v", err)
	}
	if len(g.Ops) == 0 {
		t.Fatal("VIOLATION: the picture block's graph holds no ops")
	}
	if len(unbound) != 0 {
		t.Errorf("VIOLATION: the block stores %v, which its graph does not bind", unbound)
	}
	// The two coordinates are not the same number: the graph's identity is its
	// place in the model's one block space, and a reference to another block's
	// history is read by that number. A graph built at its local place would
	// name a token block's history where it meant its own run's.
	if base := int(s.Config.NLayer); g.Block != base {
		t.Errorf("VIOLATION: the picture block's graph is block %d; its place in the model's block space is %d",
			g.Block, base)
	}
	kinds := map[string]int{}
	for i := range g.Ops {
		kinds[g.Ops[i].Kind.String()]++
	}
	t.Logf("the picture block states %d ops over %d values: %v", len(g.Ops), len(g.Values), kinds)
}

func mustRead(t *testing.T, dir, name string) []byte {
	t.Helper()
	b, err := dirFiles(dir).read(name)
	if err != nil {
		t.Fatal(err)
	}
	return b
}
