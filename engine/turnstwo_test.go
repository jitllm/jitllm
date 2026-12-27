package engine

import (
	"strconv"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// turnPairModels are the two models the two-card gate shares a pair of cards
// between. They are the same size to within a percent, so one per-card budget
// holds either model across the two cards and neither on one; and they are
// big enough that the weights, not a card's fixed costs, decide that -- the
// one-card gate's pair is a third of a gigabyte apart and its smaller model
// fits whatever budget the larger one needs across two cards.
func turnPairModels() []string {
	return []string{"Qwen3-4B-Q4_K_M.gguf", "gemma-3-4b-it-Q4_K_M.gguf"}
}

// blocksPerCard keeps, of the readings it is given, the one in which in holds
// the MOST blocks on the cards: blocks per device, the host among them. That
// reading is the placement the instance's own turn made.
//
// Taking every reading instead would say nothing: between its turns an
// instance is on the host, so a sum over a run counts the host as a card and
// the last reading says only where the run ended. Nor is "whole on the cards"
// the mark -- a model whose projection buys its room with the last block
// keeps that block on the host for as long as it runs.
func blocksPerCard(in *Instance, best map[string]int) {
	now := map[string]int{}
	in.With(func(in *Instance) {
		for li, at := range in.Locations() {
			if li < in.lo || at == "" {
				continue
			}
			now[at]++
		}
	})
	onCards := func(m map[string]int) int {
		n := 0
		for at, c := range m {
			if at != device.CPU {
				n += c
			}
		}
		return n
	}
	if len(now) == 0 || onCards(now) <= onCards(best) {
		return
	}
	clear(best)
	for at, n := range now {
		best[at] = n
	}
}

// TestTwoModelsTakeTurnsOnTwoCards is token-level sharing's PLURAL gate: two
// models take turns on a tier of two cards, each card budgeted below what
// either model charges whole, so a model takes its turn only by holding
// blocks on both cards. Quantum 1 and the one-card gate's round robin (an
// hour between a session's deadlines and a longer lead), so the other model's
// waiter is always the earlier and the turn passes every token.
//
// Each model decodes what it decodes alone on the same two cards under the
// same budget, no block is declined, the turns move the other model's
// instance off the cards with its session's history, and each model's
// instance is COUNTED holding blocks on both cards while it runs: without
// that count "the turns used the second card" and "the second card was never
// touched" are the same green line.
//
// The violation is turns that name ONE of the two cards, which is what this
// subject was: the card they name has room for part of the model, the other
// card is not theirs to place on, and every block past the first card's room
// is declined onto the host.
func TestTwoModelsTakeTurnsOnTwoCards(t *testing.T) {
	devs := testdevices.Take(t, 2, "cuda:0,cuda:1")
	var ms []*model.Model
	for _, name := range turnPairModels() {
		p, ok := existingModel(testmodels.Path(name))
		if !ok {
			testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS) -- this gate proved nothing", name)
		}
		m, err := model.Open(jlmOf(t, p))
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		ms = append(ms, m)
	}
	prompts := [][]int32{
		ms[0].Vocab.Encode("The capital of France is a city that", true),
		ms[1].Vocab.Encode("Once upon a time, in a small village by the sea", true),
	}
	const gen = 8
	roundRobin := []TurnOption{WithTurnDeadlines(0, time.Hour), WithTurnLead(1000 * time.Hour), WithTurnMinimum(0)}
	open := func(per uint64) *gpu.GPU {
		t.Helper()
		spec := devs[0] + "," + devs[1]
		if per > 0 {
			b := "=" + strconv.FormatUint(per, 10)
			spec = devs[0] + b + "," + devs[1] + b
		}
		g, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil || g == nil {
			noDevice(t, spec, err)
		}
		distinctCards(t, g)
		return g
	}
	// What ONE card charges for each model with every block placed, the cards
	// uncapped: the router takes the fewest devices that hold the model, so
	// every block lands on the first and its pool is the whole model's charge.
	// The tier's own total is not that number -- it carries each device's
	// fixed costs, and a budget sized from it left both models on one card.
	whole := make([]uint64, len(ms))
	func() {
		g := open(0)
		defer g.Close()
		for i, m := range ms {
			before := g.Pools()[0].Used()
			turnDecode(t, g, devs, []*model.Model{m}, prompts[i:i+1], gen, nil, func(step int, _ []*Instance) {
				if step == 0 {
					whole[i] = g.Pools()[0].Used() - before
					if pl := g.Placed(); len(pl) < 2 || pl[1] != 0 {
						t.Fatalf("PRECONDITION: the uncapped pair placed %s's blocks %v, not on the first card alone: "+
							"its pool is not the model's whole charge -- this gate proved nothing", turnPairModels()[i], pl)
					}
				}
			})
		}
	}()
	// Two thirds of the larger model a card: the pair holds either model whole
	// beside the other's kept code (a card keeps a model's code once its
	// blocks leave), and one card holds neither.
	per := max(whole[0], whole[1]) * 2 / 3
	t.Logf("one card charges %v bytes for each model whole: %d bytes a card", whole, per)
	if per >= min(whole[0], whole[1]) {
		t.Fatalf("PRECONDITION: a card of %d bytes holds a model that charges %v whole: "+
			"no budget makes both models take both cards -- this gate proved nothing", per, whole)
	}
	// Each model alone on the pair under that budget, on a tier of its own so
	// the other's kept code is not in its way: its tokens, and the cards it
	// holds blocks on.
	alone := make([][]int32, len(ms))
	onHost := make([]int, len(ms))
	for i, m := range ms {
		g := open(per)
		held := map[string]int{}
		out, _ := turnDecode(t, g, devs, []*model.Model{m}, prompts[i:i+1], gen, nil, func(_ int, insts []*Instance) {
			blocksPerCard(insts[0], held)
		})
		alone[i] = out[0]
		onHost[i] = held[device.CPU]
		g.Close()
		if held[devs[0]] == 0 || held[devs[1]] == 0 {
			t.Fatalf("PRECONDITION: %s alone under %d bytes a card ran %v, not on both cards: "+
				"the budget does not make a model take the pair -- this gate proved nothing",
				turnPairModels()[i], per, held)
		}
		t.Logf("%s alone under %d bytes a card runs %v", turnPairModels()[i], per, held)
	}
	for _, arm := range []struct {
		name  string
		turns []string
		split bool
	}{
		{"both cards", devs, true},
		{"one card", devs[:1], false},
	} {
		t.Run(arm.name, func(t *testing.T) {
			g := open(per)
			defer g.Close()
			tn := NewTurns(arm.turns, 1, roundRobin...)
			held := []map[string]int{{}, {}}
			got, order := turnDecode(t, g, devs, ms, prompts, gen, tn, func(step int, insts []*Instance) {
				// From the first step on: at step 0 the blocks are still
				// where the ATTACH put them -- the first model attached to a
				// fresh tier is whole across both cards whatever the turns
				// can do -- so a count that takes it is a count of the
				// attach, not of a turn.
				if step == 0 {
					return
				}
				for i, in := range insts {
					blocksPerCard(in, held[i])
				}
			})
			st := tn.Stats()
			lead, switches := turnRuns(order, gen)
			t.Logf("turns on %v (%d bytes a card): %+v; tokens by model %v: %d ahead at most, %d switch(es); blocks held %v",
				arm.turns, per, st, order, lead, switches, held)
			if lead > turnLeadBound {
				t.Errorf("a model ran %d tokens ahead of the other: the models did not interleave per token", lead)
			}
			if st.Turns < switches {
				t.Errorf("%d turns counted for %d switches between the models' tokens", st.Turns, switches)
			}
			if !arm.split {
				// The violation: turns over one card of the pair cannot place
				// what that card does not hold, and the second card is not
				// theirs to place on, so every turn declines the rest onto
				// the host -- which is what this subject did for a load
				// naming both cards.
				if st.Declined == 0 {
					t.Errorf("turns naming %v of the pair declined no block under %d bytes a card: "+
						"the gate cannot tell a device set from one device", arm.turns, per)
				}
				return
			}
			for i := range ms {
				if !equalIDs(got[i], alone[i]) {
					t.Errorf("%s decoded %v taking turns on the pair, %v alone on it",
						turnPairModels()[i], got[i], alone[i])
				}
				if held[i][devs[0]] == 0 || held[i][devs[1]] == 0 {
					t.Errorf("%s ran %v at its best turn: a turn did not place it across the pair",
						turnPairModels()[i], held[i])
				}
				// The pair takes all but a block or two of the model. Under a
				// budget this tight the other model's kept code can cost it one
				// and its projection buys its room with another, which is what
				// the model alone on the pair runs on the host too (onHost,
				// measured in this pass); it is nothing like the third of the
				// model the turns' single card leaves there.
				if n := held[i][device.CPU]; n > onHost[i]+2 {
					t.Errorf("%s ran %v at its best turn, %d of its %d blocks on the host, against "+
						"the %d it runs there alone on the pair",
						turnPairModels()[i], held[i], n, len(ms[i].Layers), onHost[i])
				}
			}
			if st.Declined > 0 {
				t.Errorf("the cards declined %d block(s) with every other instance off them", st.Declined)
			}
			if st.Stranded > 0 {
				t.Errorf("%d session(s) kept history where their instance no longer ran the block", st.Stranded)
			}
			if st.Evicted < switches || st.KVBytes == 0 {
				t.Errorf("the pair holds one model and %d turn(s) moved one off it, %d history bytes: "+
					"the turns did not move the models", st.Evicted, st.KVBytes)
			}
		})
	}
}
