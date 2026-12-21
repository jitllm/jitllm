package convert

import (
	"testing"
)

// TestThePlanNamesWhatItDoesNotCarry plans a checkpoint whose statement names
// a subtree it does not carry, and holds the plan to naming that subtree and
// counting its tensors. A plan that reports one integer says something was
// left behind and never what, which is unreadable against the checkpoint in
// front of the person running it.
func TestThePlanNamesWhatItDoesNotCarry(t *testing.T) {
	dir := synthWithTower(t)
	mj := statementWith(t, "llama.json", map[string]any{"ignore_prefix": []any{"model.visual."}})
	p, err := PlanSafetensors(dir, WithModelJSON(mj))
	if err != nil {
		t.Fatalf("planning: %v", err)
	}
	var got int
	for _, ig := range p.Ignored {
		if ig.Named == "model.visual." {
			got = ig.Count
		}
	}
	if want := len(towerTree()); got != want {
		t.Errorf("VIOLATION: the plan leaves %d tensor(s) under model.visual. behind and reports %v",
			want, p.Ignored)
	}
	// The statement names the rotary buffers one by one, and the checkpoint
	// carries none: an entry no tensor matches is not reported.
	for _, ig := range p.Ignored {
		if ig.Count == 0 {
			t.Errorf("VIOLATION: the plan reports %q, which no source tensor matches", ig.Named)
		}
	}
}
