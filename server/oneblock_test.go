package server

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
)

// TestABlockLeavingNoPromptRoomIsDeclined is the gate on the device's decline
// of a block it would hold with no prompt chunk's scratch beside it
// (JITLLM_TEST_DEVICES, default cuda:0). The card is free, the placement puts
// the last block on it and the rest and the head on the CPU, and the tier
// finds no room for a prompt width (gpu.Config.NoPromptWidth), as a card
// with no room for one does: the case on any card and either backend. The
// tier before the decline (gpu.Config.KeepsRowlessBlock) is the control: it
// must place the block there with every prompt a row a call
// (gpu.GPU.ChunkRows 1), or the arm never selected the case. The shipping
// tier must place none at chunk rows 1 for the instance that prefills,
// decline it by name, and run a prompt on the CPU; the model's generation
// instance (makeGenInstance) must hold the block on the card, the card must
// step the generation, and its 8 greedy tokens must be the CPU's. With the
// card listed alone there is no CPU to decline to, and the load must be
// refused by name.
//
// VIOLATION SIGNATURES. Without the decline the shipping tier places the
// blocks at chunk rows 1: "takes every prompt a row a call". With the tier
// declining the block to the generation instance too (NoPrompts unread), no
// generation instance is made: "no generation instance holds it".
func TestABlockLeavingNoPromptRoomIsDeclined(t *testing.T) {
	spec := testdevices.Take(t, 1, "cuda:0")[0]
	path := modelPath(t, "Qwen3-0.6B-Q8_0.jlm")
	listed := []string{spec, nn.CPU}
	noWidth := func(keeps bool) func(*gpu.Config) {
		return func(c *gpu.Config) { c.NoPromptWidth, c.KeepsRowlessBlock = true, keeps }
	}
	ids := []int32(nil)
	type placed struct {
		blocks, gen, layers, rows, steps int
		why                              string
		toks                             []int32
	}
	served := func(g *gpu.GPU) int {
		n := 0
		for _, k := range g.Stats().Steps.Served {
			n += k
		}
		return n
	}
	load := func(devs []string, place string, tc func(*gpu.Config)) (placed, error) {
		e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
		defer e.Close()
		lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: devs, Placement: place, tierConfig: tc})
		if err != nil {
			return placed{}, err
		}
		p := placed{layers: lm.m.Cfg.NLayer}
		lm.inst.With(func(in *engine.Instance) { p.blocks = in.GPULayers() })
		if lm.gen != nil {
			lm.gen.With(func(in *engine.Instance) { p.gen = in.GPULayers() })
		}
		g := lm.gpuTier()
		if g != nil {
			p.rows, p.why, p.steps = g.ChunkRows(), g.Stats().LastErr, served(g)
		}
		if ids == nil {
			ids = lm.m.Vocab.Encode(strings.Repeat("The history of the printing press began in the workshops of the fifteenth century. ", 64), true)[:64]
		}
		err = e.Generate(context.Background(), GenerateOptions{ModelID: "m", Prompt: Prompt{Kind: PromptIDs, IDs: slices.Clone(ids)},
			MaxTokens: 8, IgnoreEOS: true, Sampling: &engine.Sampler{}}, func(ev Event) error {
			if ev.Kind == EventToken && ev.Token.ID >= 0 {
				p.toks = append(p.toks, ev.Token.ID)
			}
			return nil
		})
		if g != nil {
			p.steps = served(g) - p.steps
		}
		return p, err
	}
	host, err := load([]string{nn.CPU}, "", nil)
	if err != nil {
		t.Fatalf("the CPU alone: %v", err)
	}

	// One block on the card and the rest, head included, on the CPU: the
	// embedder's placement.
	one := "27=" + spec + ",*=cpu,head=cpu"
	k, err := load(listed, one, noWidth(true))
	if err != nil {
		t.Fatalf("the tier before the decline, %v: %v", listed, err)
	}
	if k.blocks == 0 || k.rows != 1 {
		t.Fatalf("the tier before the decline placed %d of %d blocks on %s at chunk rows %d with no prompt width reserved: the arm never selected the case (%s)", k.blocks, k.layers, spec, k.rows, k.why)
	}
	t.Logf("before the decline: %d of %d blocks on %s, every prompt a row a call", k.blocks, k.layers, spec)

	p, err := load(listed, one, noWidth(false))
	switch {
	case err != nil:
		t.Errorf("the shipping tier, %v: %v", listed, err)
	case p.blocks > 0 && p.rows == 1:
		t.Errorf("%d of %d blocks on %s, and the device takes every prompt a row a call: %s", p.blocks, p.layers, spec, p.why)
	case !strings.Contains(p.why, "leaves no prompt chunk's scratch room beside it"):
		t.Errorf("%d of %d blocks on %s at chunk rows %d, and the device names no decline for a prompt chunk's room: %q", p.blocks, p.layers, spec, p.rows, p.why)
	case p.gen != k.blocks:
		t.Errorf("the instance that prefills holds %d of %d blocks on %s, and the generation instance %d where the tier before the decline held %d: no generation instance holds it", p.blocks, p.layers, spec, p.gen, k.blocks)
	case p.steps == 0:
		t.Errorf("the generation instance holds %d block(s) on %s, and the card stepped nothing in the generate", p.gen, spec)
	case !slices.Equal(p.toks, host.toks):
		t.Errorf("the generate's tokens %v, the CPU's %v", p.toks, host.toks)
	default:
		t.Logf("the shipping tier: %d of %d blocks on %s for the prompt, chunk rows %d, %d for generation, %d steps served on the card, tokens %v the CPU's: %s", p.blocks, p.layers, spec, p.rows, p.gen, p.steps, p.toks, p.why)
	}

	c, err := load([]string{spec}, "", noWidth(false))
	var de *DeviceError
	switch {
	case err != nil && (errors.As(err, &de) || strings.Contains(err.Error(), "the CPU is not one of the devices listed")):
		t.Logf("%s listed alone: refused by name: %v", spec, err)
	case err != nil:
		t.Errorf("%s listed alone: %v", spec, err)
	case c.rows == 1:
		t.Errorf("%s listed alone: %d of %d blocks on the card, and the device takes every prompt a row a call: %s", spec, c.blocks, c.layers, c.why)
	default:
		t.Logf("%s listed alone: %d of %d blocks on the card, chunk rows %d, a prompt ran", spec, c.blocks, c.layers, c.rows)
	}
}

// TestAFullCardRunsNoBlockARowACall meets the same decline as an embedder
// meets it: another program holds all but L bytes of the card, a model
// loads, and its tier reads its budget from what is left
// (JITLLM_TEST_DEVICES, default cuda:0).
//
// With the CPU listed, L sweeps 128-640 MiB in 8 MiB steps. The shipping tier
// must never place a block whose prompts run a row a call (gpu.GPU.ChunkRows
// 1). The tier before the decline (gpu.Config.KeepsRowlessBlock) runs beside
// it at each L, its placement logged wherever it or its reason changes, and
// the levels where it met the case are counted. On a V100 the case lies in
// a window of a few MiB that one card has (392-400 MiB free, CUDA) and
// another lacks, and on Vulkan main's check of a block's composed part
// declines the block first at every L; TestABlockLeavingNoPromptRoomIsDeclined
// is what meets it on every card. Below 128 MiB a CUDA context created on a
// V100 faulted the copy engine (Xid 31) and every call after it failed.
//
// With the card listed alone the block has no CPU to go to. L sweeps up from
// 256 MiB in 16 MiB steps until the card has opened the model paged four
// times, to 2 GiB at most. A load is refused by name (the card's own
// refusal, a DeviceError, or the engine's of blocks no listed card takes),
// or it places every block on the card with its prompts in chunks and a
// prompt runs; one paged open at least, or the arm proves only the refusal.
// The tier before the decline runs at each L beside it, for the record.
//
// VIOLATION SIGNATURE. Without the decline the shipping tier places a block
// at chunk rows 1 where the control meets the case: "takes every prompt a
// row a call".
func TestAFullCardRunsNoBlockARowACall(t *testing.T) {
	spec := testdevices.Take(t, 1, "cuda:0")[0]
	h := &holding{d: otherProgram(t, spec)}
	defer h.d.Close()
	defer h.release(1 << 62)
	path := modelPath(t, "Qwen3-0.6B-Q8_0.jlm")
	listed := []string{spec, nn.CPU}
	if testdevices.Selected() {
		listed = []string{"auto"}
	}
	keep := func(c *gpu.Config) { c.KeepsRowlessBlock = true }
	ship := func(*gpu.Config) {}
	var ids []int32
	type placed struct {
		blocks, layers, rows, slots, pageIns int
		free                                 uint64
		err                                  error
		why                                  string
	}
	load := func(leave uint64, devs []string, tc func(*gpu.Config), prompt bool) placed {
		h.release(1 << 62)
		h.leave(leave)
		p := placed{free: h.free()}
		e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
		defer e.Close()
		lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: devs, tierConfig: tc})
		if err != nil {
			p.err = err
			return p
		}
		p.layers = lm.m.Cfg.NLayer
		lm.inst.With(func(in *engine.Instance) { p.blocks = in.GPULayers() })
		g := lm.gpuTier()
		if g != nil {
			st := g.Stats()
			p.rows, p.slots, p.why = g.ChunkRows(), st.Slots, st.LastErr
		}
		if prompt {
			if ids == nil {
				ids = lm.m.Vocab.Encode(strings.Repeat("The history of the printing press began in the workshops of the fifteenth century. ", 64), true)[:64]
			}
			p.err = e.Generate(context.Background(), GenerateOptions{ModelID: "m", Prompt: Prompt{Kind: PromptIDs, IDs: slices.Clone(ids)},
				MaxTokens: 1, IgnoreEOS: true, Sampling: &engine.Sampler{}}, func(Event) error { return nil })
			if g != nil {
				p.pageIns = g.Stats().PageIns
			}
		}
		return p
	}
	refusedByName := func(p placed) bool {
		var de *DeviceError
		return p.err != nil && p.layers == 0 && (errors.As(p.err, &de) || strings.Contains(p.err.Error(), "the CPU is not one of the devices listed"))
	}

	met, was := 0, ""
	for leave := uint64(128 << 20); leave <= 640<<20; leave += 8 << 20 {
		at := fmt.Sprintf("%d MiB free", leave>>20)
		k := load(leave, listed, keep, false)
		now := fmt.Sprintf("%d of %d blocks on the card at chunk rows %d", k.blocks, k.layers, k.rows)
		if k.err != nil {
			now = k.err.Error()
		} else if k.blocks > 0 && k.rows == 1 {
			met++
		}
		if key := now + strings.Map(noDigits, k.why); key != was {
			t.Logf("%s (%d MiB at the load), before the decline: %s: %s", at, k.free>>20, now, k.why)
			was = key
		}
		p := load(leave, listed, ship, false)
		switch {
		case refusedByName(p):
			t.Logf("%s, the CPU listed: refused by name: %v", at, p.err)
		case p.err != nil:
			t.Errorf("%s: the load with the CPU listed: %v", at, p.err)
		case p.blocks > 0 && p.rows == 1:
			t.Errorf("%s: %d of %d blocks on the card, and the device takes every prompt a row a call (%d MiB free at the load): %s", at, p.blocks, p.layers, p.free>>20, p.why)
		}
	}
	t.Logf("%s: the tier before the decline met the case at %d level(s) of the CPU-listed sweep (TestABlockLeavingNoPromptRoomIsDeclined meets it on every card)", spec, met)

	refused, paged := 0, 0
	for leave := uint64(256 << 20); leave <= 2048<<20 && paged < 4; leave += 16 << 20 {
		at := fmt.Sprintf("%d MiB free, the card listed alone", leave>>20)
		switch k := load(leave, []string{spec}, keep, true); {
		case k.err == nil:
			t.Logf("%s, before the decline: %d of %d blocks through %d slot(s), chunk rows %d, %d page-in(s) for a 64-token prompt", at, k.blocks, k.layers, k.slots, k.rows, k.pageIns)
		case !refusedByName(k):
			t.Logf("%s, before the decline: %v", at, k.err)
		}
		c := load(leave, []string{spec}, ship, true)
		switch {
		case refusedByName(c):
			if refused++; refused == 1 {
				t.Logf("%s: refused by name (and at every level up to the first open): %v", at, c.err)
			}
		case c.err != nil:
			t.Errorf("%s: %v", at, c.err)
		case c.blocks != c.layers || c.rows == 1:
			t.Errorf("%s: %d of %d blocks on the card at chunk rows %d: %s", at, c.blocks, c.layers, c.rows, c.why)
		default:
			if c.slots < c.layers {
				paged++
			}
			t.Logf("%s: %d of %d blocks through %d slot(s), chunk rows %d, %d page-in(s) for a 64-token prompt", at, c.blocks, c.layers, c.slots, c.rows, c.pageIns)
		}
	}
	if paged == 0 {
		t.Fatalf("with %s listed alone no free memory up to 2 GiB opened the model paged (%d level(s) refused by name): the arm never ran a paged prompt and proves only the refusal", spec, refused)
	}
}

func noDigits(r rune) rune {
	if r >= '0' && r <= '9' {
		return -1
	}
	return r
}
