package server

import (
	"context"
	"fmt"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
)

// otherProgram opens the card spec names a second time, outside every
// tier: what another program holding memory on it looks like to the server.
func otherProgram(t *testing.T, spec string) backend.Device {
	t.Helper()
	api, sel, _ := strings.Cut(spec, ":")
	var d backend.Device
	var err error
	switch api {
	case "cuda":
		n, aerr := strconv.Atoi(sel)
		if aerr != nil {
			t.Fatalf("%s: want cuda:N", spec)
		}
		d, err = backend.OpenCUDAWith(n, backend.Opts{Admit: testdevices.Admit()})
	case "vulkan":
		d, err = backend.OpenVulkanWith(sel, backend.Opts{Admit: testdevices.Admit()})
	default:
		t.Skipf("%s: the other program opens CUDA or Vulkan devices by ordinal", spec)
	}
	if err != nil || d == nil {
		t.Skipf("%s: no device to hold memory on: %v", spec, err)
	}
	return d
}

// holding is memory the other program holds, in 256 MiB buffers.
type holding struct {
	d     backend.Device
	bufs  []backend.Buf
	sizes []uint64
}

// take allocates one buffer of n bytes, false when the card refuses it.
func (h *holding) take(n uint64) bool {
	b, err := h.d.Alloc(int(n))
	if err != nil {
		return false
	}
	h.bufs, h.sizes = append(h.bufs, b), append(h.sizes, n)
	return true
}

// release frees the last n bytes' worth of buffers.
func (h *holding) release(n uint64) {
	for n > 0 && len(h.bufs) > 0 {
		i := len(h.bufs) - 1
		h.bufs[i].Free()
		n = sat(n, h.sizes[i])
		h.bufs, h.sizes = h.bufs[:i], h.sizes[:i]
	}
}

func (h *holding) free() uint64 {
	f, _, err := h.d.Mem()
	if err != nil {
		return 0
	}
	return f
}

// eagerLedger is what a cycle of moves could leave behind: the card's
// counts (gpu.Stats, each part of its ledger), what the card's pool holds,
// the model's frames off the heap and the Go heap live after a collection.
type eagerLedger struct {
	card                 []eagerCount
	pool, kvFree, mapped uint64
	heap                 uint64
}

type eagerCount struct {
	name string
	v    uint64
}

func eagerLedgerOf(lm *LoadedModel) eagerLedger {
	runtime.GC()
	runtime.GC()
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	l := eagerLedger{mapped: lm.m.MappedBytes(lm.frames()), heap: ms.HeapAlloc}
	if g := lm.gpuTier(); g != nil {
		s := g.DevStats()[0]
		l.card = []eagerCount{{"backend allocated", s.Allocated}, {"card ledger", s.BudgetUsed - min(s.RoundingBytes, s.BudgetUsed)},
			{"history", s.KVBytes}, {"history pool", s.KVPoolBytes}, {"recurrent state", s.RecBytes}, {"projection", s.HeadBytes},
			{"scratch", s.ScratchBytes}, {"composed instances", s.ComposedBytes}, {"shared banks", s.SharedBankBytes}}
		l.pool, l.kvFree = g.Budgets()[0].PoolUsed, s.KVFreeBytes
	}
	return l
}

func (l eagerLedger) String() string {
	var out []string
	for _, c := range l.card {
		out = append(out, fmt.Sprintf("%s %d", c.name, c.v))
	}
	return fmt.Sprintf("%s; pool %d, free history pages %d, frames %d, heap %d", strings.Join(out, ", "), l.pool, l.kvFree, l.mapped, l.heap)
}

// grew is every count past base's, as the relocation gate reads them
// (engine.TestRelocationLeavesNothingBehind): the history pool keeps the
// pages a closed session gave back as free room for the next, so what the
// card allocated and charged may grow by its free pages and by nothing else.
func (l eagerLedger) grew(base eagerLedger) string {
	var out []string
	pool := sat(l.kvFree, base.kvFree)
	for i, c := range l.card {
		slack := uint64(0)
		if c.name != "history" {
			slack = pool
		}
		if b := base.card[i].v; c.v > b+slack {
			out = append(out, fmt.Sprintf("%s %d, was %d", c.name, c.v, b))
		}
	}
	if l.pool > base.pool+pool {
		out = append(out, fmt.Sprintf("pool used %d, was %d", l.pool, base.pool))
	}
	if l.mapped > base.mapped {
		out = append(out, fmt.Sprintf("frames mapped %d, was %d", l.mapped, base.mapped))
	}
	if l.heap > base.heap+4<<20 {
		out = append(out, fmt.Sprintf("Go live heap %d, was %d", l.heap, base.heap))
	}
	return strings.Join(out, "; ")
}

// eagerFreed is what the other program gives back: the model, the floor,
// the headroom and the history the policy budgets beside the blocks.
const eagerFreed = 2560 << 20

// TestTheMemoryWatchFollowsAFreedCard is the embedder's case on a real card,
// CUDA and Vulkan, its load the embedder's ("auto" where a card is
// selected): a model loaded while another program holds all but a little of
// the card runs its blocks on the CPU. The program frees 2.5 GiB and keeps it
// free; within the window (a test clock) every block is on the card. The
// program allocates it again, a buffer at a time, each refusal a read of the
// watch: the growth is given back and the blocks come home, until every
// buffer is held. The first promotion is measured on the generates that ran
// on it, and kept. A generate runs all the while, every one of them greedy and
// the same tokens. Two cycles; the second leaves no part of the card's
// ledger, its backend's allocations, the pool, the frames or the live heap
// past where the first did, read between generates.
//
// VIOLATION SIGNATURE. NoMemoryWatch ("violation-no-watch") leaves the blocks
// on the CPU with the card free: the embedder's report. Judging a promotion
// on every generate from its landing, over 64 tokens, undoes it on CUDA:
// "the promotion was undone as slower". On Vulkan, a scratch's prompt arena
// kept past its last instance, and the rotary tables refilled on a card
// emptied by a declined placement, each leave the second cycle's ledger past
// the first: "composed instances 26953088, was 0" and "composed instances
// 304, was 0".
func TestTheMemoryWatchFollowsAFreedCard(t *testing.T) {
	for _, def := range []string{"cuda:0", "vulkan:0"} {
		api, _, _ := strings.Cut(def, ":")
		for _, mode := range []string{"watched", "violation-no-watch"} {
			t.Run(api+"/"+mode, func(t *testing.T) { followFreedCard(t, testdevices.Like(t, def), mode == "watched") })
		}
	}
}

func followFreedCard(t *testing.T, spec string, watched bool) {
	other := otherProgram(t, spec)
	defer other.Close()
	h := &holding{d: other}
	defer h.release(1 << 62)
	const leave = 400 << 20
	for h.free() > leave+256<<20 {
		if !h.take(256 << 20) {
			break
		}
	}
	if f := h.free(); f > leave {
		h.take(f - leave)
	}
	ticks := make(chan time.Time)
	e := New(admitConfig(Config{Version: "test", NoMemCache: true, MemoryTicks: ticks, NoMemoryWatch: !watched}))
	defer e.Close()
	devs := []string{spec, nn.CPU}
	if testdevices.Selected() {
		devs = []string{"auto"}
	}
	lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, "Qwen3-0.6B-Q8_0.jlm"), ModelID: "m", DeviceIDs: devs})
	if err != nil {
		t.Fatalf("loading onto %v with %d MiB of the card free: %v", devs, h.free()>>20, err)
	}
	nl := lm.m.Cfg.NLayer
	n0 := instBlocks(lm)
	if lm.gpuTier() == nil {
		t.Fatalf("%d MiB of the card free at the load and no tier opened (%s): the gate needs the embedder's case, a tier with its blocks declined", leave>>20, why(lm))
	}
	if n0 > nl/4 {
		t.Fatalf("%d of %d blocks on a card with %d MiB free at the load: the gate needs them on the CPU", n0, nl, leave>>20)
	}
	now := time.Unix(1_000_000, 0)
	tick := func() {
		if !watched {
			return
		}
		now = now.Add(time.Second)
		tickAt(e, ticks, now)
	}
	ids := lm.m.Vocab.Encode("The history of the printing press began", true)
	gen := func() ([]int32, error) {
		var out []int32
		err := e.Generate(context.Background(), GenerateOptions{ModelID: "m", Prompt: Prompt{Kind: PromptIDs, IDs: ids},
			MaxTokens: 24, Sampling: &engine.Sampler{}}, func(ev Event) error {
			if ev.Kind == EventToken && ev.Token.ID >= 0 {
				out = append(out, ev.Token.ID)
			}
			return nil
		})
		return out, err
	}
	ref, err := gen()
	if err != nil || len(ref) != 24 {
		t.Fatalf("the reference generate: %v, %d tokens", err, len(ref))
	}
	t.Logf("%s: loaded with %d MiB free, %d of %d blocks on the card; cpu listed %v; %s", spec, leave>>20, n0, nl, lm.cpuListed, eagerBudget(lm))

	// A generate all the while: each one's tokens and error, and how many
	// finished in each phase. A generate the placement held still for
	// answers as every other generate on that placement did, token for
	// token, and the placement of the load -- every block on the CPU --
	// as the reference; one a move ran through agrees with the reference
	// up to the tie a card's reduction order may break the other way
	// (agreeingReplies).
	placement := func() (locs, moves string) {
		lm.inst.With(func(in *engine.Instance) {
			locs = fmt.Sprint(in.Locations())
			moves = fmt.Sprint(in.Relocations(), in.Reclaims())
		})
		return locs, fmt.Sprint(moves, len(e.OrchMoves()))
	}
	home, _ := placement()
	card := ""
	refs := map[string][]int32{home: ref}
	held := map[string]int{}
	var mu, genMu sync.Mutex
	var bad []string
	done, phase, moving := 0, 0, 0
	perPhase := map[int]int{}
	stop := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case <-stop:
				return
			default:
			}
			genMu.Lock()
			at, m0 := placement()
			got, err := gen()
			to, m1 := placement()
			genMu.Unlock()
			mu.Lock()
			still := at == to && m0 == m1
			switch {
			case err != nil:
				bad = append(bad, err.Error())
			case still && refs[at] != nil && !slices.Equal(got, refs[at]):
				bad = append(bad, fmt.Sprintf("phase %d, the placement held: %v, want %v, its earlier answer", phase, got, refs[at]))
			case !agreeingReplies(true, got, ref):
				bad = append(bad, fmt.Sprintf("phase %d: %v, want %v", phase, got, ref))
			}
			if still {
				held[at]++
				if refs[at] == nil {
					refs[at] = got
				}
			} else {
				moving++
			}
			done++
			perPhase[phase]++
			mu.Unlock()
		}
	}()
	next := func() {
		mu.Lock()
		phase++
		mu.Unlock()
	}
	finish := func() {
		close(stop)
		wg.Wait()
		mu.Lock()
		defer mu.Unlock()
		for p := 0; p <= phase; p++ {
			if perPhase[p] == 0 {
				t.Errorf("phase %d: no generate finished: generation stopped", p)
			}
		}
		if len(bad) > 0 {
			t.Fatalf("%d of %d generates parted from the reference; the first: %s", len(bad), done, bad[0])
		}
		t.Logf("%d generates by phase %v: %d through a move, agreeing; the rest on %d placements held still, each answering alike every time (%v)",
			done, perPhase, moving, len(held), held)
		if card != "" {
			if held[card] < 2 || held[home] < 2 {
				t.Fatalf("%d generates held every block on the card and %d every block on the CPU: the gate compared no placement with itself", held[card], held[home])
			}
			t.Logf("every block on the card answers the reference's tokens %v", slices.Equal(refs[card], ref))
		}
	}
	waitGens := func(n int) {
		mu.Lock()
		at := done
		mu.Unlock()
		waitFor(t, "generates in the phase", func() bool { mu.Lock(); defer mu.Unlock(); return done >= at+n })
	}
	for range 3 {
		tick()
	}
	// Enough tokens on the CPU that the first promotion has a rate to be
	// measured against.
	waitGens(trialTokens/len(ref) + 2)
	t.Logf("before the release: placement epoch %d, steady %+v of %d tokens decoded", lm.placed.Load(), markOf(lm), lm.tokensGenerated.Load())

	var base eagerLedger
	for cycle := 0; cycle < 2; cycle++ {
		next()
		h.release(eagerFreed)
		for range 32 {
			tick()
		}
		if !watched {
			time.Sleep(time.Second)
			waitGens(2)
			n := instBlocks(lm)
			finish()
			if n != n0 {
				t.Fatalf("no watch: %d blocks on the card with %d MiB free, %d at the load", n, h.free()>>20, n0)
			}
			t.Logf("no watch: %d MiB of the card free and %d of %d blocks on it -- the embedder's report", h.free()>>20, n, nl)
			return
		}
		up := e.mem.Load().policy.(*DefaultMemoryPolicy)
		for end := time.Now().Add(30 * time.Second); instBlocks(lm) != nl; time.Sleep(20 * time.Millisecond) {
			if time.Now().After(end) {
				c, cnt := e.Memory()
				var why string
				lm.inst.With(func(in *engine.Instance) {
					why = fmt.Sprintf("at %v, relocations %d, reclaims %d, re-offers %d", in.Locations(), in.Relocations(), in.Reclaims(), in.Reoffers())
				})
				t.Fatalf("cycle %d: %d of %d blocks on the card with %d MiB free; watch %+v, last %+v; policy promoted %d; moves %+v; %s; %s; the tier: %s",
					cycle, instBlocks(lm), nl, h.free()>>20, cnt, c, up.Promotions.Load(), e.OrchMoves(), eagerBudget(lm), why, lm.gpuTier().Err())
			}
		}
		card, _ = placement()
		waitGens(3)
		if cycle == 0 {
			up.mu.Lock()
			measured := up.trials[lm] != nil
			up.mu.Unlock()
			if !measured {
				up.mu.Lock()
				w := up.marks[lm]
				up.mu.Unlock()
				t.Fatalf("cycle 0: the promotion is not being measured; %d judged: the gate needs a trial; the rate window %+v, placement epoch %d, steady %+v of %d tokens decoded",
					up.Judged.Load(), w, lm.placed.Load(), markOf(lm), lm.tokensGenerated.Load())
			}
			for end := time.Now().Add(90 * time.Second); up.Judged.Load() == 0; {
				if time.Now().After(end) {
					t.Fatalf("cycle 0: the promotion was not judged in 90 s; %d tokens decoded", lm.tokensGenerated.Load())
				}
				tick()
				tick()
				waitGens(1)
			}
			if r := up.Reverts.Load(); r != 0 || instBlocks(lm) != nl {
				t.Fatalf("cycle 0: every block on the card and the promotion was undone as slower (%d reverts, %d of %d blocks on the card): %+v",
					r, instBlocks(lm), nl, e.OrchMoves())
			}
			t.Logf("cycle 0: the promotion measured and kept")
		}
		t.Logf("cycle %d: room held for the window, %d of %d blocks on the card (%d promotions); %s",
			cycle, instBlocks(lm), nl, up.Promotions.Load(), eagerBudget(lm))

		next()
		tries := 0
		for want := uint64(eagerFreed); want >= 256<<20; {
			if tries++; tries > 200 {
				_, cnt := e.Memory()
				t.Fatalf("cycle %d: the other program could not take its memory back: %d MiB free, %s; %d of %d blocks on the card, the projection on it %v, %d demoted; watch %+v; moves %+v; the card: %s",
					cycle, h.free()>>20, eagerBudget(lm), instBlocks(lm), nl, headOn(lm), up.Demotions.Load(), cnt, e.OrchMoves(), eagerLedgerOf(lm))
			}
			if h.take(256 << 20) {
				want -= 256 << 20
			}
			tick()
		}
		for range 3 {
			tick()
		}
		waitGens(3)
		n := instBlocks(lm)
		_, cnt := e.Memory()
		t.Logf("cycle %d: the memory taken again, %d of %d blocks on the card (%d demoted); %d MiB free; watch %+v",
			cycle, n, nl, up.Demotions.Load(), h.free()>>20, cnt)
		if n > n0 {
			t.Fatalf("cycle %d: the other program holds its memory again and %d blocks are on the card, %d at the load", cycle, n, n0)
		}
		// Read between generates: a prompt in flight holds its scratch.
		genMu.Lock()
		l := eagerLedgerOf(lm)
		genMu.Unlock()
		t.Logf("cycle %d: %v", cycle, l)
		if cycle == 0 {
			base = l
			continue
		}
		if d := l.grew(base); d != "" {
			t.Errorf("cycle %d left memory behind: %s", cycle, d)
		}
	}
	finish()
}

// eagerBudget is the model's budget on its card, in words.
func eagerBudget(lm *LoadedModel) string {
	g := lm.gpuTier()
	if g == nil {
		return "no tier"
	}
	b := g.Budgets()[0]
	return fmt.Sprintf("budget %d MiB, used %d, pool %d of %d", b.Limit>>20, b.Used>>20, b.PoolUsed>>20, b.PoolLimit>>20)
}
