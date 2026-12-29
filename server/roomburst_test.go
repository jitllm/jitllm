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

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
)

// TestABurstNeverFailsForHistoryRoom: a card too small for a burst's history
// makes the room or runs the history elsewhere, and no request ends with an
// error for room. Qwen3-0.6B, JITLLM_ROOMBURST_SESSIONS (16) concurrent
// requests of 512 prompt tokens and 64 greedy tokens, three bursts, on a
// card whose budget is what a load under JITLLM_ROOMBURST_MIB places plus
// 4 MiB: 512 with the CPU listed beside the card, 1024 with the card listed
// alone, where the model opens paged. Each request must end with its 64
// tokens. The bursts' history must outgrow the card: the step loop puts off
// an admission for room (kvWaits), parks a row for room (roomParks) or
// moves a block off the card (Relocations), or the gate met nothing.
//
// VIOLATION SIGNATURE. A bind that returns the device's refusal of a
// session's history to the request: "request N of M: model: the device
// holding block B has no room for this session's history of it".
func TestABurstNeverFailsForHistoryRoom(t *testing.T) {
	for _, def := range []string{"cuda:0", "vulkan:0"} {
		api, _, _ := strings.Cut(def, ":")
		t.Run(api, func(t *testing.T) {
			spec := testdevices.Like(t, def)
			t.Run("beside-the-cpu", func(t *testing.T) { roomBurst(t, spec, true) })
			t.Run("the-card-alone", func(t *testing.T) { roomBurst(t, spec, false) })
		})
	}
}

func roomBurst(t *testing.T, spec string, cpu bool) {
	mib := 512
	if !cpu {
		mib = 1024
	}
	if v, err := strconv.Atoi(os.Getenv("JITLLM_ROOMBURST_MIB")); err == nil && v > 0 {
		mib = v
	}
	n := 16
	if v, err := strconv.Atoi(os.Getenv("JITLLM_ROOMBURST_SESSIONS")); err == nil && v > 0 {
		n = v
	}
	devs := func(card string) []string {
		if cpu {
			return []string{card, nn.CPU}
		}
		return []string{card}
	}
	opts := LoadOptions{Path: modelPath(t, "Qwen3-0.6B-Q8_0.jlm"), ModelID: "m", Sessions: n + 1}
	var placed uint64
	{
		e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
		opts.DeviceIDs = devs(spec + "=" + strconv.Itoa(mib<<20))
		lm, err := e.LoadModel(opts)
		if err != nil {
			e.Close()
			t.Fatalf("a load under %d MiB on %v: %v", mib, opts.DeviceIDs, err)
		}
		if g := lm.gpuTier(); g != nil {
			placed = g.Stats().BudgetUsed
		}
		e.Close()
	}
	if placed == 0 {
		t.Fatalf("a load under %d MiB on %v placed nothing on the card", mib, opts.DeviceIDs)
	}
	card := spec + "=" + strconv.FormatUint(placed+4<<20, 10)
	e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
	defer e.Close()
	opts.DeviceIDs = devs(card)
	lm, err := e.LoadModel(opts)
	if err != nil {
		t.Fatal(err)
	}
	moved := func() (off int) {
		lm.inst.With(func(in *engine.Instance) { off = in.Relocations() })
		return
	}
	st := &lm.loop.stats
	waits0, parks0, off0 := st.kvWaits.Load(), st.roomParks.Load(), moved()
	words := strings.Repeat("The history of the printing press began in the workshops of the fifteenth century. ", 512)
	ids := lm.m.Vocab.Encode(words, true)[:512]
	for k := range 3 {
		var wg sync.WaitGroup
		errs, got := make([]error, n), make([]int, n)
		for i := range n {
			wg.Add(1)
			go func() {
				defer wg.Done()
				p := slices.Clone(ids)
				p[1], p[2] = int32(1000+i), int32(2000+k)
				errs[i] = e.Generate(context.Background(), GenerateOptions{ModelID: "m", Prompt: Prompt{Kind: PromptIDs, IDs: p},
					MaxTokens: 64, IgnoreEOS: true, Sampling: &engine.Sampler{}}, func(ev Event) error {
					if ev.Kind == EventToken && ev.Token.ID >= 0 {
						got[i]++
					}
					return nil
				})
			}()
		}
		wg.Wait()
		var bad []string
		for i, err := range errs {
			switch {
			case err != nil:
				bad = append(bad, fmt.Sprintf("request %d of %d: %v", i+1, n, err))
			case got[i] != 64:
				bad = append(bad, fmt.Sprintf("request %d of %d: %d tokens of 64", i+1, n, got[i]))
			}
		}
		if len(bad) > 0 {
			t.Fatalf("%s on %v, burst %d: %d of %d requests failed:\n%s", card, opts.DeviceIDs, k+1, len(bad), n, strings.Join(bad, "\n"))
		}
	}
	waits, parks, off := st.kvWaits.Load()-waits0, st.roomParks.Load()-parks0, moved()-off0
	if waits == 0 && parks == 0 && off == 0 {
		t.Fatalf("%s on %v: three bursts of %d requests fit beside the model, no admission put off, no row parked, no block moved: the gate met nothing", card, opts.DeviceIDs, n)
	}
	t.Logf("%s on %v: three bursts of %d requests, each with its 64 tokens; %d admissions put off for room, %d rows parked for room, %d blocks moved off the card", card, opts.DeviceIDs, n, waits, parks, off)
}
