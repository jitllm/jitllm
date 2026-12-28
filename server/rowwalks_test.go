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
// the card through them. Before, the walks were formed at those rows alone
// and withheld (gpu.Stats.RowWalksWithheld): on a V100 through Vulkan,
// Qwen3-0.6B's walks over 110 rows needed 243,860,480 bytes, and every cap
// from 768 to 1280 MiB withheld them, every row's logits coming back.
//
// The arm before the change (gpu.Config.KeepsRowWalkWidth) is loaded at caps
// rising from 768 MiB on the card JITLLM_TEST_DEVICES selects (default
// cuda:0), listed with the CPU, until it holds every block and the head and
// withholds the walks: the control that the case arose. The arm after is
// loaded at that cap. Against a device that withholds what does not fit at
// the logits' rows, it withholds them too.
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
	at := 0
	for mib := 768; mib <= 2048 && at == 0; mib += 128 {
		l := load(mib, keep)
		st := l.lm.gpuTier().Stats()
		l.e.Close()
		t.Logf("before, %d MiB: %d of %d blocks, head %v, walks withheld %d, formed at %d rows", mib, l.blocks, l.layers, l.head, st.RowWalksWithheld, st.RowWalkRows)
		if l.blocks != l.layers || !l.head {
			continue
		}
		if st.RowWalksWithheld == 0 {
			t.Fatalf("before, %d MiB: every block, the head and the walks at %d rows on the card below any cap withholding them: the case did not arise", mib, st.RowWalkRows)
		}
		at = mib
	}
	if at == 0 {
		t.Fatal("before: no cap to 2048 MiB held every block and the head: the case did not arise")
	}
	l := load(at, nil)
	defer l.e.Close()
	g := l.lm.gpuTier()
	st := g.Stats()
	t.Logf("now, %d MiB: %d of %d blocks, head %v, walks withheld %d, formed at %d rows", at, l.blocks, l.layers, l.head, st.RowWalksWithheld, st.RowWalkRows)
	if l.blocks != l.layers || !l.head || st.RowWalksWithheld != 0 || st.RowWalkRows == 0 {
		t.Fatalf("now, %d MiB: %d of %d blocks, head %v, walks withheld %d, formed at %d rows: want every block, the head and the walks",
			at, l.blocks, l.layers, l.head, st.RowWalksWithheld, st.RowWalkRows)
	}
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
	t.Logf("now, %d MiB: %d rows drawn by the walks in %d chunks, %d withheld", at, end.RowWalkDraws-st.RowWalkDraws, end.RowWalkChunks-st.RowWalkChunks, end.RowWalksWithheld)
	if end.RowWalkDraws == st.RowWalkDraws || end.RowWalksWithheld != 0 {
		t.Fatalf("now, %d MiB: %d rows drawn by the walks, %d withheld: the rows' draws came home", at, end.RowWalkDraws-st.RowWalkDraws, end.RowWalksWithheld)
	}
}
