package server

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/internal/testdevices"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// twoCardOrch is the orchestrator's contention fixture over TWO cards: model
// "a" lists both of them, model "b" the first alone, and each card holds one
// of the two models and not both. The CPU arm of a's load is what
// cardsOnly turns off: a model whose devices name cards and nothing else.
type twoCardOrch struct {
	*orchFixture
	cards []string
}

func newTwoCardOrch(t *testing.T, cardsOnly bool) *twoCardOrch {
	cards := testdevices.Take(t, 2, "cuda:0,cuda:1")
	e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
	t.Cleanup(e.Close)
	// 1200 MiB of each card: a (638 MB) fits on one of them, b (848 MB) fits
	// on a card a is not on and not beside it.
	devs := []string{cards[0] + "=1200M", cards[1] + "=1200M"}
	if !cardsOnly {
		devs = append(devs, device.CPU)
	}
	f := &orchFixture{e: e, c: serveEngine(t, e), ctx: context.Background(), t: t}
	for _, m := range []struct {
		id, file string
		devs     []string
	}{
		{"a", "Qwen3-0.6B-Q8_0.jlm", devs},
		{"b", "Llama-3.2-1B-Instruct-Q4_K_M.jlm", []string{cards[0] + "=1200M", device.CPU}},
	} {
		if _, err := e.LoadModel(LoadOptions{Path: modelPath(t, m.file), ModelID: m.id, DeviceIDs: m.devs}); err != nil {
			t.Fatalf("loading %s onto %v: %v", m.id, m.devs, err)
		}
	}
	return &twoCardOrch{orchFixture: f, cards: cards}
}

// at is where each of session id's blocks is, by device id, device.CPU for the
// blocks on the host.
func (f *orchFixture) at(id string) []string {
	f.t.Helper()
	pl, err := f.c.placement.GetPlacement(f.ctx, req(&v1.GetPlacementRequest{SessionId: id}))
	if err != nil {
		f.t.Fatal(err)
	}
	blocks := pl.Msg.GetPlacement().GetBlocks()
	out := make([]string, 0, len(blocks))
	for _, b := range blocks {
		if b.GetLocation() == v1.BlockLocation_BLOCK_LOCATION_DEVICE {
			out = append(out, b.GetDeviceId())
			continue
		}
		out = append(out, device.CPU)
	}
	return out
}

// onCard counts the blocks of session id that the device named holds.
func (f *orchFixture) onCard(id, card string) int {
	f.t.Helper()
	var n int
	for _, at := range f.at(id) {
		if at == card {
			n++
		}
	}
	return n
}

// movedTo reports that the orchestrator logged a move of model's blocks to
// the device named, to make room.
func (f *orchFixture) movedTo(model, to string) bool {
	for _, m := range f.e.OrchMoves() {
		if m.Model == model && m.To == to && (m.Why == whyMakeRoom || m.Why == whyHistory) {
			return true
		}
	}
	return false
}

// budgets is what each card of the model's tier has charged, by name.
func (f *orchFixture) budgets(model string) string {
	f.t.Helper()
	g := f.e.mustModel(f.t, model).gpuTier()
	if g == nil {
		return "no tier"
	}
	var out []string
	for _, b := range g.Budgets() {
		out = append(out, fmt.Sprintf("%s used %d of %d (pool %s used %d of %d)",
			b.Name, b.Used, b.Limit, b.Pool, b.PoolUsed, b.PoolLimit))
	}
	return strings.Join(out, "; ")
}

// TestTheDemotionDestinationIsAnotherCard: one demotion, asked for directly.
// The victim's blocks go to another card of its own devices -- the one the
// model room is made for does not hold -- with their history, and the move
// names that card. The cards-only arm is a victim whose load lists no CPU
// device at all.
//
// VIOLATION SIGNATURE. With demote's only destination device.CPU the blocks land
// on the host; with demotionVictim's !cpuListed filter the cards-only arm
// finds no victim at all.
func TestTheDemotionDestinationIsAnotherCard(t *testing.T) {
	for _, arm := range []struct {
		name      string
		cardsOnly bool
	}{{"cpu-listed", false}, {"cards-only", true}} {
		t.Run(arm.name, func(t *testing.T) {
			f := newTwoCardOrch(t, arm.cardsOnly)
			f.open("a", "a")
			f.turn("a", story)
			if n := f.onCard("a", f.cards[0]); n == 0 {
				t.Fatalf("a holds none of its blocks on %s after its turn: %v", f.cards[0], f.at("a"))
			}
			t.Logf("before: a %v\n  a %s\n  b %s", f.at("a"), f.budgets("a"), f.budgets("b"))
			lmb := f.e.mustModel(t, "b")
			v := f.e.demotionVictim(lmb, false, nil)
			if v == nil {
				t.Fatalf("a's session is not a victim of a promotion of b's: a is at %v", f.at("a"))
			}
			if v.id != "a" {
				t.Fatalf("the victim of a promotion of b's is %q, not a's session", v.id)
			}
			if !f.e.demote(v, lmb, "b") {
				t.Fatalf("the demotion moved nothing: a is at %v", f.at("a"))
			}
			t.Logf("after: a %v\n  a %s\n  b %s", f.at("a"), f.budgets("a"), f.budgets("b"))
			if n := f.onCard("a", f.cards[1]); n == 0 {
				t.Fatalf("a's blocks did not land on %s: a is at %v (moves %+v)", f.cards[1], f.at("a"), f.e.OrchMoves())
			}
			if n := f.onCard("a", f.cards[0]); n != 0 {
				t.Fatalf("a still holds %d blocks on %s, the card it was demoted off: %v", n, f.cards[0], f.at("a"))
			}
			if !f.movedTo("a", f.cards[1]) {
				t.Fatalf("the move to %s was made and not recorded as one: %+v", f.cards[1], f.e.OrchMoves())
			}
			if _, err := f.e.DetachModel("a"); err != nil {
				t.Fatal(err)
			}
			t.Logf("detached: a %v\n  a %s\n  b %s", f.at("a"), f.budgets("a"), f.budgets("b"))
		})
	}
}

// cardControl is a model's replies to prompts from a session that holds every
// block on one card from its first token to its last, the orchestrator off:
// what a conversation moved between two cards must still answer.
func cardControl(t *testing.T, card, file string, prompts []string) [][]int32 {
	t.Helper()
	e := New(admitConfig(Config{Version: "test", NoMemCache: true, NoOrchestrate: true}))
	defer e.Close()
	f := &orchFixture{e: e, c: serveEngine(t, e), ctx: context.Background(), t: t}
	if _, err := e.LoadModel(LoadOptions{Path: modelPath(t, file), ModelID: "ctl", DeviceIDs: []string{card}}); err != nil {
		t.Fatalf("loading the control onto %s: %v", card, err)
	}
	f.open("ctl", "ctl")
	var out [][]int32
	for _, p := range prompts {
		out = append(out, f.turn("ctl", p))
	}
	if n, all := f.dev("ctl"), int(e.mustModel(t, "ctl").m.Cfg.NLayer); n != all {
		t.Fatalf("the card control ran %d of %d blocks on the card", n, all)
	}
	return out
}

// TestADemotedModelGoesToAnotherCard: two cards, model a on both and model b
// on the first. a fills the first card; b then asks for it and the card
// declines, so a is demoted -- and its blocks go to the OTHER CARD it was
// loaded on, not to the host: a keeps running on a card while b takes the
// card a left, and a's next reply is the unmoved control's.
//
// The cards-only arm is the same with a's load naming the two cards and no
// CPU device: such a model is a demotion victim too, because a card is a
// destination.
//
// What a's blocks are ON is the assertion, not what it decodes at: a
// throughput floor beside these would make the gate thermally flaky and
// belongs in dev/bench (RULE 4). "Every block of a on a card" is the
// checkable form of "its rate is the card's".
//
// VIOLATION SIGNATURE (today's code, both arms). demote's only destination is
// device.CPU: a's blocks land on the host and the move is logged to "cpu", so
// "a's blocks did not land on <card 1>" fires. In the cards-only arm
// demotionVictim's !cpuListed filter leaves a's session out of the victims
// altogether, so nothing moves at all and b takes nothing of the card.
func TestADemotedModelGoesToAnotherCard(t *testing.T) {
	prompts := []string{story, " and then"}
	cards := testdevices.Take(t, 2, "cuda:0,cuda:1")
	ctl := cardControl(t, cards[0], "Qwen3-0.6B-Q8_0.jlm", prompts)
	for _, arm := range []struct {
		name      string
		cardsOnly bool
	}{{"cpu-listed", false}, {"cards-only", true}} {
		t.Run(arm.name, func(t *testing.T) {
			f := newTwoCardOrch(t, arm.cardsOnly)
			f.open("a", "a")
			f.open("b", "b")
			// a talks first and takes the card b wants.
			if got := f.turn("a", prompts[0]); len(got) == 0 || len(ctl[0]) == 0 || got[0] != ctl[0][0] {
				t.Fatalf("a's first reply %v parts from the control's %v before anything moved", got, ctl[0])
			}
			held := f.onCard("a", f.cards[0])
			if held == 0 {
				t.Fatalf("a holds none of its blocks on %s after its turn: %v", f.cards[0], f.at("a"))
			}
			if spread := f.onCard("a", f.cards[1]); spread != 0 {
				t.Fatalf("a spread %d blocks onto %s before any contention (%v): this gate needs the second card free",
					spread, f.cards[1], f.at("a"))
			}
			// b asks for the card a filled.
			f.turn("b", prompts[0])
			if got := f.onCard("a", f.cards[1]); got == 0 {
				t.Fatalf("a's blocks did not land on %s: a is at %v (moves %+v)", f.cards[1], f.at("a"), f.e.OrchMoves())
			}
			if got := f.onCard("a", f.cards[0]); got != 0 {
				t.Fatalf("a still holds %d blocks on %s, which it was demoted off: %v", got, f.cards[0], f.at("a"))
			}
			if !f.movedTo("a", f.cards[1]) {
				t.Fatalf("the move to %s was made and not recorded as one: %+v", f.cards[1], f.e.OrchMoves())
			}
			if got := f.onCard("b", f.cards[0]); got == 0 {
				t.Fatalf("b took none of %s after a left it: b is at %v (moves %+v)", f.cards[0], f.at("b"), f.e.OrchMoves())
			}
			// A demotion to a card is still a demotion: counting it by where
			// the blocks landed would read this one as a promotion.
			if _, dem, _, _ := f.e.OrchCounts(); dem == 0 {
				t.Fatalf("the demotion onto %s was counted as a promotion: %+v", f.cards[1], f.e.OrchMoves())
			}
			// The conversation carried on across the two cards.
			if got := f.turn("a", prompts[1]); len(got) == 0 || len(ctl[1]) == 0 || got[0] != ctl[1][0] {
				t.Fatalf("a's reply after the move, %v, parts from the control's %v", got, ctl[1])
			}
			t.Logf("a %d blocks on %s, b %d on %s", f.onCard("a", f.cards[1]), f.cards[1], f.onCard("b", f.cards[0]), f.cards[0])
		})
	}
}
