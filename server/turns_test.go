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

// TestModelsTakeTurnsOnTheCard: two models loaded on a card that holds one,
// the server sharing it a token at a time (Config.TurnLeases 1). The first
// model's generate decodes as a row of its step loop; the second's is asked
// once the first has a token, and its first token's deadline is already past
// (TurnTTFT a nanosecond), so the first is preempted between tokens, moved off
// the card with its history, and resumes when the second is done. Each reply
// is its model's alone on the card under the same budget, token for token;
// the turns preempted a lease, passed the card both ways and declined no
// block, and the first model ran every block on the card after its turn.
// The violation: whole-phase leases (TurnLeases -1) preempt nothing, and the
// replies are the same.
//
// "Holds one" is measured, not a constant: a card keeps a model's code once
// its blocks leave (codekeep.go), so the budget is between what one model
// charges with every block placed beside the other's kept code and what both
// charge with every block placed. Below that, the model taking its turn
// runs some blocks on the CPU and its reply is the card's against the CPU's,
// a tie apart from its reply alone (RULE 11c). What both charge is not the
// sum of each alone: a form a placement asks room for (a row walk, a prompt
// part) is formed where the room holds it and declined where it does not, so
// the second model loaded beside the first charges less whole than alone. It
// is measured as the card places them: both loaded under the least budget
// the turns need, the second's missing blocks priced at its blocks' charge.
// The load under the budget between the two is then held to the second
// model's not being whole, or the turns would have nothing to move.
func TestModelsTakeTurnsOnTheCard(t *testing.T) {
	devs := testdevices.Take(t, 1, "cuda:0")
	files := []string{"Qwen3-0.6B-Q8_0.jlm", "Llama-3.2-1B-Instruct-Q4_K_M.jlm"}
	const n = 24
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
	// Each model alone on the card under ids: its reply, what the card's
	// budget spends on it with every block placed, and what it keeps of it
	// once the blocks have moved to the CPU, each less its rows' walks: a
	// card short of room forms them in the room the blocks leave, and gives
	// it back before a block pages (Stats.OptionalBytes).
	nLayer := make([]int, len(files))
	alone := func(ids []string) (replies [][]int32, whole, kept []uint64) {
		t.Helper()
		e := New(admitConfig(Config{Version: "test", NoMemCache: true, NoOrchestrate: true}))
		defer e.Close()
		for i, f := range files {
			id := string(rune('a' + i))
			lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, f), ModelID: id, DeviceIDs: ids})
			if err != nil {
				t.Fatal(err)
			}
			if _, err := e.CreateSession(SessionOptions{ModelID: id, SessionID: id, MaxSeq: 160}); err != nil {
				t.Fatal(err)
			}
			replies = append(replies, gen(e, id, nil))
			s, err := e.Session(id)
			if err != nil {
				t.Fatal(err)
			}
			in, g := s.in(), lm.gpuTier()
			if nLayer[i] = lm.m.Cfg.NLayer; g == nil || in.GPULayers() != nLayer[i] {
				t.Fatalf("PRECONDITION: %s alone on %v placed %d of %d blocks on the card", f, ids, in.GPULayers(), nLayer[i])
			}
			st := g.Stats()
			whole = append(whole, st.BudgetUsed-st.OptionalBytes)
			var moveErr error
			if err := in.Place(func(in *engine.Instance) { _, moveErr = in.MoveBlocks(0, nLayer[i], device.CPU) }); err != nil || moveErr != nil {
				t.Fatalf("moving %s's blocks to the CPU: %v %v", f, err, moveErr)
			}
			st = g.Stats()
			kept = append(kept, st.BudgetUsed-st.OptionalBytes)
			if _, err := e.UnloadModel(id, true); err != nil {
				t.Fatal(err)
			}
		}
		return replies, whole, kept
	}
	_, whole, kept := alone([]string{devs[0], device.CPU})
	need := max(whole[0]+kept[1], whole[1]+kept[0])
	t.Logf("the card spends %v on each model whole and keeps %v once its blocks leave", whole, kept)
	// The CPU is listed: it is where a turn moves the other model's blocks.
	budget := func(n uint64) []string { return []string{devs[0] + "=" + strconv.FormatUint(n, 10), device.CPU} }
	// load opens both models under devIDs as the turns do, and what the card
	// spends on each and how many of the second's blocks it holds.
	load := func(e *Engine, devIDs []string) (spent [2]uint64, held int) {
		t.Helper()
		var lms []*LoadedModel
		for i, f := range files {
			id := string(rune('a' + i))
			lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, f), ModelID: id, DeviceIDs: devIDs})
			if err != nil {
				t.Fatal(err)
			}
			if _, err := e.CreateSession(SessionOptions{ModelID: id, SessionID: id, MaxSeq: 160}); err != nil {
				t.Fatal(err)
			}
			lms = append(lms, lm)
		}
		for i, lm := range lms {
			if g := lm.gpuTier(); g != nil {
				spent[i] = g.Stats().BudgetUsed
			}
		}
		return spent, instBlocks(lms[1])
	}
	turnConfig := func(leases int) Config {
		return Config{Version: "test", NoMemCache: true, TurnLeases: leases, TurnTTFT: time.Nanosecond, TurnTBT: time.Hour}
	}
	spent, held := func() ([2]uint64, int) {
		probe := New(admitConfig(turnConfig(1)))
		defer probe.Close()
		return load(probe, budget(need))
	}()
	if held == nLayer[1] {
		t.Fatalf("PRECONDITION: under the %d bytes one model whole beside the other's kept code needs, the card holds both whole (%v): no budget holds one and not both", need, spent)
	}
	both := spent[0] + spent[1] + uint64(nLayer[1]-held)*((whole[1]-kept[1])/uint64(nLayer[1]))
	t.Logf("under %d bytes the card spends %v and holds %d of %s's %d blocks: both whole spend %d", need, spent, held, files[1], nLayer[1], both)
	if need >= both {
		t.Fatalf("PRECONDITION: one model whole beside the other's kept code needs %d bytes, both whole %d: no budget holds one and not both", need, both)
	}
	devIDs := budget((need + both) / 2)
	ref, whole2, _ := alone(devIDs)
	t.Logf("budget %s: each alone spends %v", devIDs[0], whole2)
	shared := func(leases int) ([][]int32, engine.TurnStats) {
		t.Helper()
		e := New(admitConfig(turnConfig(leases)))
		defer e.Close()
		if spent, held := load(e, devIDs); held == nLayer[1] {
			t.Fatalf("PRECONDITION: the card holds both models whole under %s (%v): the turns have nothing to move", devIDs[0], spent)
		}
		got := make([][]int32, len(files))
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
		if s, err := e.Session("a"); err != nil {
			t.Fatal(err)
		} else if on := s.in().GPULayers(); leases > 0 && on != nLayer[0] {
			t.Errorf("%s ran %d of %d blocks on the card after its turn", files[0], on, nLayer[0])
		}
		st, ok := e.TurnStats(devs[0])
		if !ok {
			t.Fatalf("%s takes no turns: the load named one card and TurnLeases %d", devs[0], leases)
		}
		return got, st
	}
	got, st := shared(1)
	t.Logf("token leases: %+v", st)
	for i := range files {
		if !slices.Equal(got[i], ref[i]) {
			t.Errorf("%s replied %v taking turns, %v alone on the card", files[i], got[i], ref[i])
		}
	}
	if st.Preempts == 0 || st.Turns < 2 || st.Evicted == 0 {
		t.Errorf("the turns preempted %d lease(s), passed %d time(s) and moved %d instance(s) off the card: "+
			"no generate gave the card up between tokens", st.Preempts, st.Turns, st.Evicted)
	}
	if st.Stranded > 0 {
		t.Errorf("%d session(s) kept history where their instance no longer ran the block", st.Stranded)
	}
	if st.Declined > 0 {
		t.Errorf("the card declined %d block(s) with every other instance off it", st.Declined)
	}
	wholeGot, ws := shared(-1)
	t.Logf("whole-phase leases: %+v", ws)
	if ws.Preempts != 0 {
		t.Errorf("whole-phase leases preempted %d lease(s)", ws.Preempts)
	}
	for i := range files {
		if !slices.Equal(wholeGot[i], ref[i]) {
			t.Errorf("%s replied %v under whole-phase turns, %v alone on the card", files[i], wholeGot[i], ref[i])
		}
	}
}
