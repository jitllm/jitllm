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

// TestAFullCardRunsNoBlockARowACall is the gate on the device's decline of a
// block the card holds with no prompt chunk's scratch beside it, met as an
// embedder meets it: another program holds all but L bytes of the card, a
// model loads, and its tier reads its budget from what is left
// (JITLLM_TEST_DEVICES, default cuda:0).
//
// With the CPU listed, L sweeps 32-640 MiB in 8 MiB steps, where a 0.6B
// model's block, its decode scratch and a prompt chunk's cross; the tier
// before the decline's placement is logged wherever it or its reason
// changes. The shipping
// tier must never place a block whose prompts run a row a call
// (gpu.GPU.ChunkRows 1). The tier before the decline
// (gpu.Config.KeepsRowlessBlock) must do so at one L at least, or the sweep
// never reached the case and proves nothing.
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
// at chunk rows 1: "takes every prompt a row a call".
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
	for leave := uint64(32 << 20); leave <= 640<<20; leave += 8 << 20 {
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
		case p.err != nil:
			t.Errorf("%s: the load with the CPU listed: %v", at, p.err)
		case p.blocks > 0 && p.rows == 1:
			t.Errorf("%s: %d of %d blocks on the card, and the device takes every prompt a row a call (%d MiB free at the load): %s", at, p.blocks, p.layers, p.free>>20, p.why)
		}
	}
	if met == 0 {
		t.Fatalf("on %s no free memory from 32 to 640 MiB left the tier before the decline a block with its prompts a row a call: the sweep never reached the case, and this gate proved nothing", spec)
	}
	t.Logf("%s: the tier before the decline met the case at %d level(s) of the CPU-listed sweep", spec, met)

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
