package server

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/internal/testdevices"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// TestLongPromptHasHistoryRoom: a model loaded onto one device as jitllmd
// loads it (four sessions and rows, a context of 4608) answers a prompt of
// 2051 tokens and then a second one beside it: the device finds a page of
// history for every position of both, by its pool, the room it reserved or
// a block paged out, rather than refusing for want of one.
//
// JITLLM_SERVER_ROOM_LEN overrides the prompt's length.
func TestLongPromptHasHistoryRoom(t *testing.T) {
	devs := testdevices.Take(t, 1, "cuda:0")
	n := 2051
	if v := os.Getenv("JITLLM_SERVER_ROOM_LEN"); v != "" {
		if _, err := fmt.Sscanf(v, "%d", &n); err != nil {
			t.Fatalf("JITLLM_SERVER_ROOM_LEN=%q: %v", v, err)
		}
	}
	eachBatchModel(t, func(t *testing.T, name string) {
		e := New(admitConfig(Config{Version: "test", NoMemCache: true, DefaultMaxSeq: 4608, JointSteps: JointAlways,
			MaxBatchRows: 4, NoOrchestrate: true}))
		t.Cleanup(e.Close)
		lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, name), ModelID: "dev", DeviceIDs: devs, Sessions: 4})
		if err != nil {
			t.Fatal(err)
		}
		c := serveEngine(t, e)
		cfg := lm.m.Cfg
		n := min(n, int(cfg.NCtx)-9)
		vocab := uint32(min(cfg.NVocab-1, 20000))
		prompt := func(seed uint32) []int32 {
			p := make([]int32, n)
			x := seed*2654435761 + 1
			for j := range p {
				x ^= x << 13
				x ^= x >> 17
				x ^= x << 5
				p[j] = 1 + int32(x%vocab)
			}
			return p
		}
		report := func(what string) {
			s := lm.gpuTier().Stats()
			t.Logf("%s: budget used %d MiB, scratch %d MiB, composed instances %d MiB, KV held %d MiB of a pool of %d MiB, reserved prompt %d rows and step %d, KV grows %d, evictions %d",
				what, s.BudgetUsed>>20, s.ScratchBytes>>20, s.ComposedBytes>>20, s.KVBytes>>20, s.KVPoolBytes>>20, s.ReservedPrompt, s.ReservedStep,
				s.KVGrows, s.KVEvictions)
		}
		report("loaded")
		one := func(seed uint32) completion {
			return complete(c, &v1.GenerateRequest{ModelId: "dev", Prompt: ids(prompt(seed)...), MaxTokens: 8, IgnoreEos: true})
		}
		if o := one(1); o.err != nil {
			report("refused")
			t.Fatalf("a prompt of %d tokens: %v", n, o.err)
		}
		report("one prompt")
		out := make([]completion, 2)
		done := make(chan int)
		for i := range out {
			go func() {
				out[i] = one(uint32(2 + i))
				done <- i
			}()
		}
		<-done
		<-done
		for i, o := range out {
			if o.err != nil {
				report("refused")
				t.Fatalf("two prompts of %d tokens at once, request %d: %v", n, i, o.err)
			}
		}
		report("two prompts")
	})
}

// historyRoomRun is a talking model a, whole on one card, beside an idle
// model b that holds the rest of it.
type historyRoomRun struct {
	e                *Engine
	c                clients
	a, b             *LoadedModel
	relocs, evicts   int
	history, aBlocks int
}

// historyRoomBudget is the card's budget the gate loads a and b under,
// measured as each runs alone on the card: what a spends whole once it has
// given both its answers, and what b spends with two of its blocks on the
// card, moved back once every block had left (a card keeps no buffers for
// blocks it does not hold, codekeep.go), each less its rows' walks, which
// give their room back before any block moves (Stats.OptionalBytes), and
// less its pools' free pages, the amortisation a growth makes where the card
// has room and does not where it is short (Stats.KVFreeBytes). b fills
// what a leaves at the load, so a's history outgrows the room left; b
// demoted, the history has its room; and once a is done, b has room for a
// block beside a's whole history.
func historyRoomBudget(t *testing.T, dev string) uint64 {
	t.Helper()
	e := New(admitConfig(Config{Version: "test", NoMemCache: true, NoOrchestrate: true}))
	defer e.Close()
	a, err := e.LoadModel(LoadOptions{Path: modelPath(t, "Qwen3-0.6B-Q8_0.jlm"), ModelID: "a", DeviceIDs: []string{dev, device.CPU}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.CreateSession(SessionOptions{ModelID: "a", SessionID: "a", MaxSeq: 4096}); err != nil {
		t.Fatal(err)
	}
	c := serveEngine(t, e)
	for _, p := range []string{talkPrompt(), " and then"} {
		if o := complete(c, &v1.GenerateRequest{SessionId: "a", Prompt: text(p), MaxTokens: historyTokens, IgnoreEos: true}); o.err != nil {
			t.Fatal(o.err)
		}
	}
	if n := instBlocks(a); n != int(a.m.Cfg.NLayer) {
		t.Fatalf("PRECONDITION: a alone on %s ran %d of %d blocks on the card", dev, n, a.m.Cfg.NLayer)
	}
	as := a.gpuTier().Stats()
	if _, err := e.UnloadModel("a", true); err != nil {
		t.Fatal(err)
	}
	b, err := e.LoadModel(LoadOptions{Path: modelPath(t, "Llama-3.2-1B-Instruct-Q4_K_M.jlm"), ModelID: "b", DeviceIDs: []string{dev, device.CPU}})
	if err != nil {
		t.Fatal(err)
	}
	nb := int(b.m.Cfg.NLayer)
	if n := instBlocks(b); n != nb {
		t.Fatalf("PRECONDITION: b alone on %s placed %d of %d blocks on the card", dev, n, nb)
	}
	var moveErr error
	if err := b.inst.Place(func(in *engine.Instance) { _, moveErr = in.MoveBlocks(0, nb, device.CPU) }); err != nil || moveErr != nil {
		t.Fatalf("moving b's blocks to the CPU: %v %v", err, moveErr)
	}
	if err := b.inst.Place(func(in *engine.Instance) { _, moveErr = in.MoveBlocks(0, 2, dev) }); err != nil || moveErr != nil {
		t.Fatalf("moving two of b's blocks back to %s: %v %v", dev, err, moveErr)
	}
	bs := b.gpuTier().Stats()
	n := as.BudgetUsed - as.OptionalBytes - as.KVFreeBytes + bs.BudgetUsed - bs.OptionalBytes - bs.KVFreeBytes
	t.Logf("a whole with its answers spends %d (%d its walks, %d its pools' free pages); b with two blocks %d (%d, %d): budget %d",
		as.BudgetUsed, as.OptionalBytes, as.KVFreeBytes, bs.BudgetUsed, bs.OptionalBytes, bs.KVFreeBytes, n)
	return n
}

// newHistoryRoom loads a whole on one card's pool of budget bytes and b
// beside it, b with a session that has not talked when session is set and
// with none otherwise.
func newHistoryRoom(t *testing.T, cfg Config, session bool, budget uint64) *historyRoomRun {
	devs := testdevices.Take(t, 1, "cuda:0")
	cfg.Version, cfg.NoMemCache = "test", true
	e := New(admitConfig(cfg))
	t.Cleanup(e.Close)
	spec := devs[0] + "=" + strconv.FormatUint(budget, 10)
	r := &historyRoomRun{e: e}
	var err error
	if r.a, err = e.LoadModel(LoadOptions{Path: modelPath(t, "Qwen3-0.6B-Q8_0.jlm"), ModelID: "a", DeviceIDs: []string{spec, device.CPU}}); err != nil {
		t.Fatal(err)
	}
	if r.b, err = e.LoadModel(LoadOptions{Path: modelPath(t, "Llama-3.2-1B-Instruct-Q4_K_M.jlm"), ModelID: "b", DeviceIDs: []string{spec, device.CPU}}); err != nil {
		t.Fatal(err)
	}
	if session {
		if _, err := e.CreateSession(SessionOptions{ModelID: "b", SessionID: "b", MaxSeq: 160}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := e.CreateSession(SessionOptions{ModelID: "a", SessionID: "a", MaxSeq: 4096}); err != nil {
		t.Fatal(err)
	}
	as, bs := r.a.gpuTier().Stats(), r.b.gpuTier().Stats()
	t.Logf("loaded: a %d blocks, spends %d (walks %d); b %d blocks, spends %d (walks %d)",
		instBlocks(r.a), as.BudgetUsed, as.OptionalBytes, instBlocks(r.b), bs.BudgetUsed, bs.OptionalBytes)
	if n, all := instBlocks(r.a), int(r.a.m.Cfg.NLayer); n != all || instBlocks(r.b) == 0 {
		t.Fatalf("a holds %d of %d blocks and b %d at the load: the card does not hold a whole and b beside it, so the gate sees nothing", n, all, instBlocks(r.b))
	}
	r.c = serveEngine(t, e)
	return r
}

// historyTokens is the length of each of a's answers: its history's growth
// past the pages a takes at its load is several of b's blocks, so the room
// left beside b's last one never holds it.
const historyTokens = 1536

func talkPrompt() string {
	return strings.Repeat(story+" there was a little girl who lived in a village near the forest. ", 12)
}

// talk is a's long answer, and what it left: a's blocks on the card, the
// blocks it sent to the CPU (engine.Instance.Relocations), the history pages
// its card sent to host memory, and the moves made for its history.
func (r *historyRoomRun) talk(t *testing.T, tokens int) {
	t.Helper()
	if o := complete(r.c, &v1.GenerateRequest{SessionId: "a", Prompt: text(talkPrompt()), MaxTokens: int32(tokens), IgnoreEos: true}); o.err != nil {
		t.Fatal(o.err)
	}
	r.a.inst.With(func(in *engine.Instance) { r.relocs = in.Relocations() })
	r.evicts = r.a.gpuTier().Stats().KVEvictions
	r.aBlocks = instBlocks(r.a)
	r.history = 0
	for _, m := range r.e.OrchMoves() {
		if m.Why == whyHistory && m.For == "a" && m.Model == "b" && m.To == device.CPU {
			r.history++
		}
	}
	as, bs := r.a.gpuTier().Stats(), r.b.gpuTier().Stats()
	t.Logf("a %d of %d blocks on the card, %d sent to the CPU, %d history pages to host memory; b %d blocks; %d moves for a's history; "+
		"a spends %d (walks %d, history %d), b %d (walks %d, history %d)",
		r.aBlocks, r.a.m.Cfg.NLayer, r.relocs, r.evicts, instBlocks(r.b), r.history,
		as.BudgetUsed, as.OptionalBytes, as.KVBytes, bs.BudgetUsed, bs.OptionalBytes, bs.KVBytes)
}

// TestAHistoryMakesRoomOnItsCard: a talking model holds its card whole, an
// idle model holds the rest, and the talking model's history outgrows the
// room left. The idle model -- one never talked to, or one whose session is
// idle -- is demoted for the history, and the talking model answers with
// every block on the card, none sent to the CPU and no history page sent to
// host memory. The idle model does not come back while the talking model
// generates: its turn then runs on the CPU, and its turn after the talking
// model is done brings it back.
//
// VIOLATION SIGNATURE. With Config.NoHistoryRoom (the off arm, the code
// before historyRoom) the history has no room: blocks go to the CPU and back
// or history pages to host memory, and b keeps its blocks. Without the
// hysteresis (givingWay), b's turn during a's answer takes back the room the
// history was given ("b holds N blocks during a's answer").
func TestAHistoryMakesRoomOnItsCard(t *testing.T) {
	const tokens = historyTokens
	budget := historyRoomBudget(t, testdevices.Take(t, 1, "cuda:0")[0])
	for _, session := range []bool{false, true} {
		t.Run(map[bool]string{false: "idle model", true: "idle session"}[session], func(t *testing.T) {
			t.Run("on", func(t *testing.T) {
				r := newHistoryRoom(t, Config{}, session, budget)
				r.talk(t, tokens)
				if r.aBlocks != int(r.a.m.Cfg.NLayer) || r.relocs != 0 || r.evicts != 0 {
					t.Fatalf("a's history did not grow on the card: a %d of %d blocks there, %d sent to the CPU, %d history pages to host memory (moves %+v)",
						r.aBlocks, r.a.m.Cfg.NLayer, r.relocs, r.evicts, r.e.OrchMoves())
				}
				if r.history == 0 || instBlocks(r.b) != 0 {
					t.Fatalf("b holds %d blocks and %d moves were made for a's history: the history never asked for room", instBlocks(r.b), r.history)
				}
				if !session {
					return
				}
				// b talks while a answers again: b runs on the CPU and a keeps
				// the card.
				done := make(chan completion, 1)
				go func() {
					done <- complete(r.c, &v1.GenerateRequest{SessionId: "a", Prompt: text(" and then"), MaxTokens: tokens, IgnoreEos: true})
				}()
				sa, err := r.e.Session("a")
				if err != nil {
					t.Fatal(err)
				}
				for !sa.running.Load() {
					time.Sleep(time.Millisecond)
				}
				if o := complete(r.c, &v1.GenerateRequest{SessionId: "b", Prompt: text(story), MaxTokens: 4}); o.err != nil {
					t.Fatal(o.err)
				}
				during, running := instBlocks(r.b), sa.running.Load()
				if o := <-done; o.err != nil {
					t.Fatal(o.err)
				}
				if !running {
					t.Fatalf("a's answer ended before b's turn did: the gate saw no turn during it")
				}
				if during != 0 {
					t.Fatalf("b holds %d blocks during a's answer: it took back the room a's history was given", during)
				}
				if o := complete(r.c, &v1.GenerateRequest{SessionId: "b", Prompt: text(" and then"), MaxTokens: 4}); o.err != nil {
					t.Fatal(o.err)
				}
				if instBlocks(r.b) == 0 {
					t.Fatalf("b holds no block after its turn with a done: a model that gave way never comes back (moves %+v)", r.e.OrchMoves())
				}
			})
			t.Run("off", func(t *testing.T) {
				r := newHistoryRoom(t, Config{NoHistoryRoom: true}, session, budget)
				r.talk(t, tokens)
				if r.history != 0 {
					t.Fatalf("%d moves were made for a's history with NoHistoryRoom set", r.history)
				}
				if r.relocs == 0 && r.evicts == 0 {
					t.Fatalf("a's history found room on the card with no model moved: the card is not short, so the on arm proves nothing")
				}
			})
		})
	}
}
