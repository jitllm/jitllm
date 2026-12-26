package server

import (
	"testing"
	"time"
)

// TestAPromotionIsJudgedOnGeneratesThatRanOnIt is the false revert's case: a
// promotion of a model's blocks decodes faster than the CPU did, and a
// generate was in flight across it -- its first tokens on the CPU, then its
// wait while the placement composed, then the rest on the card. Judged on
// every generate its window saw, the promotion reads slower than the CPU and
// is undone; judged on the generates that ran start to finish on it, it reads
// as it decodes. A card slower than the CPU still reads slower.
//
// VIOLATION SIGNATURE. finished counting every generate into the steady rate:
// "the generate the promotion ran through counted in its window", and with
// that check gone the promotion reads at 33.0 ms a token, slower than the
// CPU's 25 past revertMargin.
func TestAPromotionIsJudgedOnGeneratesThatRanOnIt(t *testing.T) {
	lm := &LoadedModel{}
	begin := func(n int, decode time.Duration) func() {
		epoch := lm.placed.Load()
		return func() { lm.finished(n, 0, decode, epoch) }
	}
	const cpu, card = 25 * time.Millisecond, 20 * time.Millisecond
	m0 := markOf(lm)
	begin(2*trialTokens, 2*trialTokens*cpu)()
	before, ok := m0.perToken(markOf(lm))
	if !ok || before != float64(cpu) {
		t.Fatalf("the CPU's rate before the promotion: %v (read %v), want %v", time.Duration(before), ok, cpu)
	}

	inFlight := begin(256, 128*cpu+6*time.Second+128*card)
	lm.moving()
	lm.moving()
	tr := &memTrial{before: before, at: markOf(lm), started: true}
	inFlight()
	if markOf(lm) != tr.at {
		t.Fatalf("the generate the promotion ran through counted in its window: %+v, want %+v", markOf(lm), tr.at)
	}
	for range 2 {
		begin(trialTokens/2, trialTokens/2*card)()
	}
	after, slower, ok := tr.verdict(markOf(lm))
	switch {
	case !ok:
		t.Fatalf("%d tokens ran on the promotion and it was not read", trialTokens)
	case slower || after != float64(card):
		t.Fatalf("the promotion reads %v a token, slower %v; it decodes at %v, the CPU at %v", time.Duration(after), slower, card, cpu)
	}

	tr = &memTrial{before: before, at: markOf(lm), started: true}
	begin(trialTokens/2, trialTokens/2*30*time.Millisecond)()
	if _, _, ok := tr.verdict(markOf(lm)); ok {
		t.Fatalf("%d tokens read as a rate: the window is %d", trialTokens/2, trialTokens)
	}
	begin(trialTokens/2, trialTokens/2*30*time.Millisecond)()
	if after, slower, ok := tr.verdict(markOf(lm)); !ok || !slower {
		t.Fatalf("a card at 30 ms a token against the CPU's %v reads %v, slower %v (read %v)", cpu, time.Duration(after), slower, ok)
	}
}

// TestTheRateBeforeAPromotionOutlastsThePolicysCalls is the case the card
// gate found, both ways. Generates running free history and send the watch
// an event each, so the policy may be called between every two of them, and
// a rate begun again at each call never spans trialTokens; or the policy is
// not called at all between a placement and the promotion, and a rate begun
// at its next call spans nothing. Either way no promotion is measured. The
// window spans the calls, at the rate the model decodes; a placement call
// begins it again where it left the counters, and it reads once trialTokens
// ran on the new placement, called or not in between.
//
// VIOLATION SIGNATURE. note starting the window at every call: "no rate
// before the promotion over 960 tokens in 40 calls"; note starting it at the
// call after a placement call: "the new placement's rate over 264 tokens and
// one call".
func TestTheRateBeforeAPromotionOutlastsThePolicysCalls(t *testing.T) {
	lm := &LoadedModel{}
	gen := func(n int, perTok time.Duration) {
		epoch := lm.placed.Load()
		lm.finished(n, 0, time.Duration(n)*perTok, epoch)
	}
	var w rateWindow
	w.note(lm)
	for range 40 {
		gen(24, 25*time.Millisecond)
		w.note(lm)
	}
	if r, ok := w.rate(markOf(lm)); !ok || r != float64(25*time.Millisecond) {
		t.Fatalf("no rate before the promotion over %d tokens in 40 calls: %v (read %v), want 25ms", 40*24, time.Duration(r), ok)
	}
	lm.moving()
	gen(24, 5*time.Millisecond)
	w.note(lm)
	if r, ok := w.rate(markOf(lm)); ok {
		t.Fatalf("a rate read across a placement call: %v", time.Duration(r))
	}
	for range trialTokens / 24 {
		gen(24, 5*time.Millisecond)
	}
	w.note(lm)
	if r, ok := w.rate(markOf(lm)); !ok || r != float64(5*time.Millisecond) {
		t.Fatalf("the new placement's rate over %d tokens and one call: %v (read %v), want 5ms", (trialTokens/24+1)*24, time.Duration(r), ok)
	}
}
