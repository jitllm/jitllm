package server

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
)

// TestRowWalksFormWhereTheirLogitsDoNot: a card whose budget holds every
// block and the head but not the rows' walks over the per-row logits' rows
// forms them narrower, and concurrent sampled requests draw their rows on
// the card through them, until the history they grow takes that room back. Before, the walks were formed at those rows alone
// and withheld (gpu.Stats.RowWalksWithheld): on a V100 through Vulkan,
// Qwen3-0.6B's walks over 110 rows needed 243,860,480 bytes, and every cap
// from 768 to 1280 MiB withheld them, every row's logits coming back.
//
// Both arms are loaded at caps rising from 768 MiB by 64 on the card
// JITLLM_TEST_DEVICES selects (default cuda:0), listed with the CPU. The arm
// before the change (gpu.Config.KeepsRowWalkWidth) must hold every block and
// the head and withhold the walks at every cap until the arm after holds all
// three: the control that the case arose. Against a device that withholds
// what does not fit at the logits' rows, no cap to 2048 MiB is that case, or
// one is where the arm before forms them too.
func TestRowWalksFormWhereTheirLogitsDoNot(t *testing.T) {
	spec := testdevices.Take(t, 1, "cuda:0")[0]
	path := modelPath(t, "Qwen3-0.6B-Q8_0.jlm")
	type loaded struct {
		e              *Engine
		lm             *LoadedModel
		blocks, layers int
		head           bool
	}
	load := func(mib int, tc func(*gpu.Config)) loaded {
		e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
		devs := []string{fmt.Sprintf("%s=%dM", spec, mib), nn.CPU}
		lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: devs, Sessions: 5, tierConfig: tc})
		if err != nil {
			e.Close()
			t.Fatalf("loading onto %v: %v", devs, err)
		}
		l := loaded{e: e, lm: lm, layers: lm.m.Cfg.NLayer}
		lm.inst.With(func(in *engine.Instance) { l.blocks, l.head = in.GPULayers(), in.HeadOnDevice() })
		if lm.gpuTier() == nil {
			e.Close()
			t.Fatalf("%d MiB: no card tier", mib)
		}
		return l
	}
	keep := func(c *gpu.Config) { c.KeepsRowWalkWidth = true }
	show := func(arm string, mib int, l loaded, st gpu.Stats) {
		t.Logf("%s, %d MiB: %d of %d blocks, head %v, walks withheld %d, formed at %d rows; %d MiB spent, %d MiB of history pool (%d free), slack %d MiB; last %q",
			arm, mib, l.blocks, l.layers, l.head, st.RowWalksWithheld, st.RowWalkFormed, st.BudgetUsed>>20, st.KVPoolBytes>>20, st.KVFreeBytes>>20, st.Slack>>20, st.LastErr)
	}
	var l loaded
	at := 0
	for mib := 768; mib <= 2048; mib += 64 {
		b := load(mib, keep)
		st := b.lm.gpuTier().Stats()
		b.e.Close()
		show("before", mib, b, st)
		if b.blocks != b.layers || !b.head {
			continue
		}
		if st.RowWalksWithheld == 0 {
			t.Fatalf("before, %d MiB: every block, the head and the walks at %d rows on the card, and no cap below formed the walks narrower", mib, st.RowWalkFormed)
		}
		l = load(mib, nil)
		st = l.lm.gpuTier().Stats()
		show("now", mib, l, st)
		if st.RowWalksWithheld == 0 && st.RowWalkFormed > 0 && l.blocks == l.layers && l.head {
			at = mib
			break
		}
		l.e.Close()
	}
	if at == 0 {
		t.Fatal("no cap to 2048 MiB held every block and the head and withheld the walks before: the case did not arise")
	}
	defer l.e.Close()
	g := l.lm.gpuTier()
	st := g.Stats()
	prompts := []string{"The capital of France is", "Once upon a time, in a", "The best way to learn a language is",
		"Rain fell on the roof all night, and"}
	var wg sync.WaitGroup
	errs := make([]error, len(prompts))
	toks := make([]int, len(prompts))
	for i, p := range prompts {
		wg.Go(func() {
			errs[i] = l.e.Generate(context.Background(), GenerateOptions{ModelID: "m", Prompt: Prompt{Kind: PromptText, Text: strings.Repeat(p+" ", 4)},
				MaxTokens: 24, IgnoreEOS: true, Sampling: &engine.Sampler{Temp: 0.8, TopK: 40, TopP: 0.95, Seed: 11 + int64(i)}}, func(ev Event) error {
				if ev.Token != nil {
					toks[i]++
				}
				return nil
			})
		})
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil || toks[i] != 24 {
			t.Fatalf("request %d: %d of 24 tokens: %v", i, toks[i], err)
		}
	}
	end := g.Stats()
	// The history the requests grow may take the walks' room back
	// (RowWalksWithheld counts those given back): the rows drawn before are
	// the case.
	t.Logf("now, %d MiB: %d rows drawn by the walks in %d chunks, %d given back to the requests' history", at, end.RowWalkDraws-st.RowWalkDraws, end.RowWalkChunks-st.RowWalkChunks, end.RowWalksWithheld)
	if end.RowWalkDraws == st.RowWalkDraws {
		t.Fatalf("now, %d MiB: no row drawn by the walks: the rows' draws came home", at)
	}
}
