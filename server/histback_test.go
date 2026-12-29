package server

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
)

// TestTheWatchBringsBackWhatHistorySentHome: a model whose load stated its
// card's budget (`=MAX`) holds some blocks there. The budget is what a load
// under JITLLM_HISTBACK_MIB (512) places -- its blocks, its projection and
// what they hold -- plus JITLLM_HISTBACK_MARGIN_MIB (4), less than the pages
// a block's seats ask beside its weights: on every backend the card is as
// tight as its load, and a block home comes back only into room the load
// kept for its seats.
// JITLLM_HISTBACK_SESSIONS (16) concurrent requests of 512 prompt tokens
// write more history than fits beside them, and the step sends blocks or
// the output projection home to make it room; the burst runs again until it
// has sent both, eight bursts at most. Once the requests end, the watch
// brings everything back within two minutes with no request running: the
// card holds as many blocks as it held at the load, and the projection where
// the load placed it. The gate fails if nothing left the card, and fails
// even when what left came back if the bursts never sent both, naming the
// one they did not.
//
// No reading of a card shows that room, and a stated budget is never grown.
// The requests' sessions are kept for the next request (spareSession), each
// with a seat in every card layer's history pool and the pages its request
// wrote. The give-back is the news (noteGiveBack); once no request of the
// model runs, the policy closes the spares (closeSpares) and takes the
// blocks back (DefaultMemoryPolicy.reclaimOwed, engine.Instance.Reclaim).
//
// VIOLATION SIGNATURE. With no watch (JITLLM_HISTBACK_NOWATCH=1, the server
// before the watch), without the give-back's note, with the spares kept, or
// with Reclaim waiting for a device's room report as a step does, the
// blocks stay on the CPU: "N of M blocks back". So do they with the projection admitted into the room its blocks were admitted with for their sessions' pages (gpu.Config.HeadTakesSeats, JITLLM_HISTBACK_HEADSEATS=1), the load holds a block no reclaim rebuilds.
func TestTheWatchBringsBackWhatHistorySentHome(t *testing.T) {
	for _, def := range []string{"cuda:0", "vulkan:0"} {
		api, _, _ := strings.Cut(def, ":")
		t.Run(api, func(t *testing.T) { historyBack(t, testdevices.Like(t, def)) })
	}
}

func historyBack(t *testing.T, spec string) {
	mib := envInt("JITLLM_HISTBACK_MIB", 512)
	margin := envInt("JITLLM_HISTBACK_MARGIN_MIB", 4)
	n := envInt("JITLLM_HISTBACK_SESSIONS", 16)
	var tc func(*gpu.Config)
	if os.Getenv("JITLLM_HISTBACK_HEADSEATS") != "" {
		tc = seatBefore
	}
	opts := LoadOptions{Path: modelPath(t, "Qwen3-0.6B-Q8_0.jlm"), ModelID: "m", Sessions: n + 1, tierConfig: tc}
	placed := loadPlaces(t, opts, spec+"="+strconv.Itoa(mib<<20))
	card := spec + "=" + strconv.FormatUint(placed+uint64(margin)<<20, 10)
	t.Logf("a load under %d MiB placed %d bytes: the budget is %s, %d MiB past it", mib, placed, card, margin)
	e := New(admitConfig(Config{Version: "test", NoMemCache: true, NoMemoryWatch: os.Getenv("JITLLM_HISTBACK_NOWATCH") != ""}))
	defer e.Close()
	opts.DeviceIDs = []string{card, nn.CPU}
	lm, err := e.LoadModel(opts)
	if err != nil {
		t.Fatal(err)
	}
	nl, was := lm.m.Cfg.NLayer, instBlocks(lm)
	if was == 0 {
		t.Fatalf("no block on the card under %s: the gate needs blocks history can send home", card)
	}
	headOn := func() (on bool) {
		lm.inst.With(func(in *engine.Instance) { on = in.HeadOnDevice() })
		return
	}
	headWas := headOn()
	// back says the card holds what the load placed: as many blocks, and the
	// projection where the load placed it.
	back := func() bool { return instBlocks(lm) >= was && (!headWas || headOn()) }
	// held is what the card's budget holds, part by part.
	held := func() string {
		g := lm.gpuTier()
		if g == nil {
			return "no card tier"
		}
		st := g.Stats()
		e.mu.RLock()
		live, spare := len(lm.sessions), len(lm.spare)
		e.mu.RUnlock()
		return fmt.Sprintf("the budget holds %d MiB: history %d MiB of a %d MiB pool (%d spare), scratch %d, composed %d (arenas %d), head %d, row logits %d MiB; reserved rows %d prompt, %d step; %d sessions, %d spare; declined %d (%q), no room %d, session declines %d, last error %q",
			st.BudgetUsed>>20, st.KVBytes>>20, st.KVPoolBytes>>20, st.KVFreeBytes>>20, st.ScratchBytes>>20, st.ComposedBytes>>20, st.ComposedArena>>20, st.HeadBytes>>20, st.RowLogitsBytes>>20, st.ReservedPrompt, st.ReservedStep,
			live, spare, st.Declined, st.DeclineWhy, st.NoRoom, st.SessionDeclines, st.LastErr)
	}
	t.Logf("at the load %s", held())
	moves := func() (off, back int) {
		lm.inst.With(func(in *engine.Instance) { off, back = in.Relocations(), in.Reclaims()+in.Reoffers() })
		return
	}

	words := strings.Repeat("The history of the printing press began in the workshops of the fifteenth century. ", 512)
	ids := lm.m.Vocab.Encode(words, true)[:512]
	burst := func(k int) error {
		var wg sync.WaitGroup
		errs := make([]error, n)
		for i := range n {
			wg.Add(1)
			go func() {
				defer wg.Done()
				p := slices.Clone(ids)
				p[1], p[2] = int32(1000+i), int32(2000+k)
				errs[i] = e.Generate(context.Background(), GenerateOptions{ModelID: "m", Prompt: Prompt{Kind: PromptIDs, IDs: p},
					MaxTokens: 64, IgnoreEOS: true, Sampling: &engine.Sampler{}}, func(Event) error { return nil })
			}()
		}
		wg.Wait()
		for i, err := range errs {
			if err != nil {
				return fmt.Errorf("burst %d, request %d of %d: %w", k+1, i+1, n, err)
			}
		}
		return nil
	}
	// Where a burst's last steps bring back what it sent home themselves (a
	// step reclaims on its card's room news), another burst is run, until the
	// requests have left blocks home and, where the load placed it, the
	// projection: which one a burst's history takes turns on a few MiB, and
	// the gate brings back both. The policy waits (memMu) until the burst's
	// count is read, so the count is the requests' and not the watch's.
	blocksLeft, headLeft := false, !headWas
	const bursts = 8
	for k := 0; k < bursts && !(blocksLeft && headLeft); k++ {
		e.memMu.Lock()
		err := burst(k)
		after, head := instBlocks(lm), headOn()
		blocksLeft = blocksLeft || after < was
		headLeft = headLeft || !head
		e.memMu.Unlock()
		if err != nil {
			t.Fatal(err)
		}
		off, in := moves()
		t.Logf("%s: %d of %d blocks on the card at the load, the projection there %v; %d and %v after burst %d of %d requests (%d moved off, %d brought back); %s",
			card, was, nl, headWas, after, head, k+1, n, off, in, held())
	}
	if !blocksLeft && !(headLeft && headWas) {
		t.Fatalf("%d bursts of %d requests left nothing home: the gate has nothing to bring back", bursts, n)
	}

	start := time.Now()
	for time.Since(start) < 2*time.Minute && !back() {
		time.Sleep(time.Second)
	}
	now, headNow := instBlocks(lm), headOn()
	off, brought := moves()
	c, counts := e.Memory()
	if w := e.mem.Load(); w != nil {
		if p, ok := w.policy.(*DefaultMemoryPolicy); ok {
			t.Logf("the policy took back %d blocks (reclaimOwed)", p.Reclaimed.Load())
		}
	}
	t.Logf("%v after the requests: %d of %d blocks back, the projection on the card %v of %v (%d moved off, %d brought back); the watch read %d times, heard %d notes and called the policy %d times settled, %d internal, %d again; the card %+v",
		time.Since(start).Round(time.Second), now, was, headNow, headWas, off, brought, counts.Reads, counts.Notes, counts.Settled, counts.Internal, counts.Again, c.Cards)
	// The next request's TTFT and decode rate on what the policy left: the
	// blocks back, and a session it opens where the spares were closed.
	for k := range 3 {
		p := slices.Clone(ids)
		p[1], p[2] = int32(3000+k), int32(3000+k)
		reqStart := time.Now()
		var first, last time.Time
		got := 0
		if err := e.Generate(context.Background(), GenerateOptions{ModelID: "m", Prompt: Prompt{Kind: PromptIDs, IDs: p},
			MaxTokens: 64, IgnoreEOS: true, Sampling: &engine.Sampler{}}, func(ev Event) error {
			if ev.Kind == EventToken && ev.Token.ID >= 0 {
				if got == 0 {
					first = time.Now()
				}
				last = time.Now()
				got++
			}
			return nil
		}); err != nil {
			t.Fatalf("the next request %d: %v", k+1, err)
		}
		t.Logf("the next request %d: TTFT %.1f ms, decode %.1f tok/s, %d of %d blocks on the card after it",
			k+1, first.Sub(reqStart).Seconds()*1e3, float64(got-1)/last.Sub(first).Seconds(), instBlocks(lm), nl)
	}
	if now < was || headWas && !headNow {
		owes, busy := lm.owes(), e.generating(lm)
		var scratch, step, hist uint64
		lm.inst.With(func(in *engine.Instance) {
			scratch, step, hist = in.ScratchBytes(), in.StepScratchBytes(), in.HistoryBytes()
		})
		before := held()
		got := 0
		lm.placeAll(lm.inst, func(in *engine.Instance, _ bool) { got += in.Reclaim() })
		t.Logf("before a Reclaim %s", before)
		t.Logf("after it %s", held())
		if g := lm.gpuTier(); g != nil {
			var asked []string
			lm.inst.With(func(in *engine.Instance) {
				for li := range nl {
					if b, ok := g.RoomAsked(li); ok {
						if _, on := in.DeviceOf(li); on {
							continue
						}
						asked = append(asked, fmt.Sprintf("%d:%.2f", li, float64(b)/(1<<20)))
					}
				}
			})
			t.Logf("the blocks home asked (MiB): %s; the card's budget %d of %d bytes used", strings.Join(asked, " "), g.Stats().BudgetUsed, c.Cards[0].Granted)
		}
		t.Fatalf("2m0s after the requests ended, %d of %d blocks back on the card, the projection there %v (at the load %v); the device owes %d, a request running %v; host scratch %d MiB, host step scratch %d MiB, history %d MiB; a Reclaim now takes back %d, the projection then there %v; %s",
			now, was, headNow, headWas, owes, busy, scratch>>20, step>>20, hist>>20, got, headOn(), held())
	}
	if !blocksLeft || !headLeft {
		t.Fatalf("everything came back, but %d bursts of %d requests left blocks home %v and the projection home %v (on the card at the load %v): the gate brought back only one of the two", bursts, n, blocksLeft, headLeft && headWas, headWas)
	}
}

// loadPlaces is the bytes a load of opts places under the card budget card:
// its blocks, its projection and everything they hold there.
func loadPlaces(t *testing.T, opts LoadOptions, card string) uint64 {
	t.Helper()
	e := New(admitConfig(Config{Version: "test", NoMemCache: true, NoMemoryWatch: true}))
	defer e.Close()
	opts.DeviceIDs = []string{card, nn.CPU}
	lm, err := e.LoadModel(opts)
	if err != nil {
		t.Fatal(err)
	}
	g := lm.gpuTier()
	if g == nil {
		t.Fatalf("no card tier under %s", card)
	}
	return g.Stats().BudgetUsed
}
