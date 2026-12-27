package server

import (
	"context"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/internal/testdevices"
)

// cardsOf is how many of the model's blocks each device holds, by device name
// (the CPU among them), merged into into.
func cardsOf(t *testing.T, e *Engine, id string, into map[string]int) {
	t.Helper()
	s, err := e.Session(id)
	if err != nil {
		t.Fatal(err)
	}
	s.in().With(func(in *engine.Instance) {
		for _, at := range in.Locations() {
			if at != "" {
				into[at]++
			}
		}
	})
}

// TestATwoCardLoadTakesTurns is token-level sharing's gate on the SERVER path
// for a load that names more than one card: two models on a pair of cards,
// each card budgeted below what either model charges whole, so each model
// takes its turn across both cards. The server shares the pair a token at a
// time (Config.TurnLeases 1); the second model's first token is already due
// (TurnTTFT a nanosecond), so the first is preempted between tokens, the pair
// moved to its model with its history, and each reply is its model's alone on
// the pair under the same budget, token for token.
//
// It holds four things the one-card gate cannot: the load is not declined --
// TurnStats answers for the pair -- the turns passed it both ways, no block
// was declined, and each model's blocks were COUNTED on both cards while it
// ran. Without that count "the turns used the second card" and "the second
// card was never touched" are the same green line.
//
// The violation is one card of the pair named alone (the one-card arm): the
// turns' card holds part of a model, the other card is not theirs, and the
// blocks past the first card's room are declined onto the host.
func TestATwoCardLoadTakesTurns(t *testing.T) {
	devs := testdevices.Take(t, 2, "cuda:0,cuda:1")
	files := []string{"Qwen3-4B-Q4_K_M.jlm", "gemma-3-4b-it-Q4_K_M.jlm"}
	const n = 16
	gen := func(e *Engine, id string, started chan<- struct{}) []int32 {
		t.Helper()
		var out []int32
		err := e.Generate(context.Background(), GenerateOptions{SessionID: id, Prompt: Prompt{Kind: PromptText, Text: story}, MaxTokens: n},
			func(ev Event) error {
				if ev.Kind == EventToken {
					out = append(out, ev.Token.ID)
					if len(out) == 1 && started != nil {
						close(started)
					}
				}
				return nil
			})
		if err != nil {
			t.Error(err)
		}
		return out
	}
	// alone is each model's reply on devIDs with no other model loaded, what
	// the FIRST card spent on it and the blocks it held per device. The
	// tier's own total is not a card's: it carries each device's fixed costs,
	// and a per-card budget sized from it holds both models on one card.
	alone := func(devIDs []string) (replies [][]int32, spent []uint64, held []map[string]int) {
		t.Helper()
		for i, f := range files {
			e := New(admitConfig(Config{Version: "test", NoMemCache: true, NoOrchestrate: true}))
			id := string(rune('a' + i))
			lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, f), ModelID: id, DeviceIDs: devIDs})
			if err != nil {
				t.Fatal(err)
			}
			if _, err := e.CreateSession(SessionOptions{ModelID: id, SessionID: id, MaxSeq: 160}); err != nil {
				t.Fatal(err)
			}
			replies = append(replies, gen(e, id, nil))
			h := map[string]int{}
			cardsOf(t, e, id, h)
			held = append(held, h)
			var used uint64
			if g := lm.gpuTier(); g != nil && len(g.Pools()) > 0 {
				used = g.Pools()[0].Used()
			}
			spent = append(spent, used)
			e.Close()
		}
		return replies, spent, held
	}
	// What ONE card spends on each model with every block placed. The pair's
	// own total is not that number: the tier spreads a model it can place
	// over both cards, so each pool holds part of the model and both carry
	// that card's fixed costs -- a budget sized from the pair read 1.8 GB for
	// one model and 3.9 GB for the other of the same size. The CPU is listed
	// throughout: it is where a turn moves the other model's blocks.
	_, whole, oneHeld := alone([]string{devs[0], device.CPU})
	for i := range files {
		if oneHeld[i][device.CPU] > 0 || oneHeld[i][devs[0]] == 0 {
			t.Fatalf("PRECONDITION: %s on %s alone ran %v, not every block on the card: that card's pool "+
				"is not the model's whole charge -- this gate proved nothing", files[i], devs[0], oneHeld[i])
		}
	}
	// Two thirds of the larger model a card: the pair holds either model whole
	// beside the other's kept code, and one card holds neither.
	per := max(whole[0], whole[1]) * 2 / 3
	t.Logf("one card spends %v on each model whole (%v): %d bytes a card", whole, oneHeld, per)
	if per >= min(whole[0], whole[1]) {
		t.Fatalf("PRECONDITION: a card of %d bytes holds a model that spends %v whole: "+
			"no budget makes both models take both cards -- this gate proved nothing", per, whole)
	}
	budget := func(cards []string) []string {
		out := make([]string, 0, len(cards)+1)
		for _, c := range cards {
			out = append(out, c+"="+strconv.FormatUint(per, 10))
		}
		return append(out, device.CPU)
	}
	devIDs := budget(devs)
	ref, spent, refHeld := alone(devIDs)
	t.Logf("under %d bytes a card each model alone spends %v and holds %v", per, spent, refHeld)
	for i := range files {
		if refHeld[i][devs[0]] == 0 || refHeld[i][devs[1]] == 0 {
			t.Fatalf("PRECONDITION: %s alone under %d bytes a card held blocks %v, not on both cards: "+
				"the budget does not make a model take the pair -- this gate proved nothing", files[i], per, refHeld[i])
		}
	}
	shared := func(cards []string) ([][]int32, []map[string]int, engine.TurnStats) {
		t.Helper()
		e := New(admitConfig(Config{Version: "test", NoMemCache: true, TurnLeases: 1,
			TurnTTFT: time.Nanosecond, TurnTBT: time.Hour}))
		defer e.Close()
		for i, f := range files {
			id := string(rune('a' + i))
			if _, err := e.LoadModel(LoadOptions{Path: modelPath(t, f), ModelID: id, DeviceIDs: budget(cards)}); err != nil {
				t.Fatal(err)
			}
			if _, err := e.CreateSession(SessionOptions{ModelID: id, SessionID: id, MaxSeq: 160}); err != nil {
				t.Fatal(err)
			}
		}
		got := make([][]int32, len(files))
		held := []map[string]int{{}, {}}
		started := make(chan struct{})
		done := make(chan struct{})
		go func() {
			defer close(done)
			got[0] = gen(e, "a", started)
		}()
		select {
		case <-started:
		case <-done:
		}
		got[1] = gen(e, "b", nil)
		<-done
		// The blocks each model holds are counted off a settled placement,
		// not a racing one: the first model ran last and holds the cards its
		// turn placed it on, and the second is brought back by a turn of its
		// own with nothing else generating.
		cardsOf(t, e, "a", held[0])
		if _, err := e.CreateSession(SessionOptions{ModelID: "b", SessionID: "b2", MaxSeq: 160}); err != nil {
			t.Fatal(err)
		}
		gen(e, "b2", nil)
		cardsOf(t, e, "b2", held[1])
		st, ok := e.TurnStats(devs[0])
		if !ok {
			t.Fatalf("%v takes no turns: the load named %v and TurnLeases 1 -- the server path "+
				"does not reach the turns code for a load naming %d card(s)", devs, cards, len(cards))
		}
		return got, held, st
	}
	got, held, st := shared(devs)
	t.Logf("turns over %v: %+v; blocks held %v", devs, st, held)
	for i := range files {
		if !slices.Equal(got[i], ref[i]) {
			t.Errorf("%s replied %v taking turns on the pair, %v alone on it", files[i], got[i], ref[i])
		}
		if held[i][devs[0]] == 0 || held[i][devs[1]] == 0 {
			t.Errorf("%s held blocks %v while it ran: a turn placed it on %d of the 2 cards",
				files[i], held[i], len(held[i]))
		}
	}
	if st.Preempts == 0 || st.Turns < 2 || st.Evicted == 0 {
		t.Errorf("the turns preempted %d lease(s), passed %d time(s) and moved %d instance(s) off the pair: "+
			"no generate gave the cards up between tokens", st.Preempts, st.Turns, st.Evicted)
	}
	if st.Declined > 0 {
		t.Errorf("the pair declined %d block(s) with every other instance off it", st.Declined)
	}
	if st.Stranded > 0 {
		t.Errorf("%d session(s) kept history where their instance no longer ran the block", st.Stranded)
	}
	// The violation: the turns named one card of the pair.
	_, oneHeld, one := shared(devs[:1])
	t.Logf("turns over %v alone: %+v; blocks held %v", devs[:1], one, oneHeld)
	if one.Declined == 0 {
		t.Errorf("turns naming %v of the pair declined no block under %d bytes a card: "+
			"the gate cannot tell a device set from one device", devs[:1], per)
	}
}
