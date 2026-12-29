package gpu

import "testing"

// TestThePeakSeesASpendPastTheBudget: a spend past the budget, an explicit
// charge's or a window's scratch, stays the peak Budgets reports after it
// is given back.
func TestThePeakSeesASpendPastTheBudget(t *testing.T) {
	g := &devTier{devShared: &devShared{Config: &Config{}, limit: 100}, devSess: &devSess{}, Stats: &Stats{}}
	g.charge(60)
	g.charge(50)
	g.refund(50)
	if g.used != 60 || g.peak != 110 {
		t.Fatalf("a charge past the budget given back: used %d, peak %d; want 60 and 110", g.used, g.peak)
	}
	g.settleScratch(70)
	g.settleScratch(-70)
	if g.peak != 130 {
		t.Fatalf("a window's scratch past the budget: peak %d, want 130", g.peak)
	}
}
