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
// model loads, and its tier reads its budget from what is left. L sweeps
// 256-640 MiB in 8 MiB steps, where a 0.6B model's block, its decode
// scratch and a prompt chunk's cross (JITLLM_TEST_DEVICES, default cuda:0).
//
// Three loads at each L. The shipping tier with the CPU listed must never
// place a block whose prompts run a row a call (gpu.GPU.ChunkRows 1). The
// tier before the decline (gpu.Config.KeepsRowlessBlock) must do so at one L
// at least, or the sweep never reached the case and proves nothing. With the
// card listed alone the block has no CPU to go to: the load is refused by
// name (the card's own refusal, a DeviceError, or the engine's of blocks no
// listed card takes), or it places every block on the card with its prompts
// in chunks and a prompt runs.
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
	var ids []int32
	type placed struct {
		blocks, layers, rows int
		free                 uint64
		err                  error
		why                  string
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
		if g := lm.gpuTier(); g != nil {
			p.rows, p.why = g.ChunkRows(), g.Stats().LastErr
		}
		if prompt {
			if ids == nil {
				ids = lm.m.Vocab.Encode(strings.Repeat("The history of the printing press began in the workshops of the fifteenth century. ", 64), true)[:64]
			}
			p.err = e.Generate(context.Background(), GenerateOptions{ModelID: "m", Prompt: Prompt{Kind: PromptIDs, IDs: slices.Clone(ids)},
				MaxTokens: 1, IgnoreEOS: true, Sampling: &engine.Sampler{}}, func(Event) error { return nil })
		}
		return p
	}
	met := 0
	for leave := uint64(256 << 20); leave <= 640<<20; leave += 8 << 20 {
		at := fmt.Sprintf("%d MiB free", leave>>20)
		if p := load(leave, listed, keep, false); p.err != nil {
			t.Logf("%s, before the decline: %v", at, p.err)
		} else if p.blocks > 0 && p.rows == 1 {
			met++
			t.Logf("%s, before the decline: %d of %d blocks on the card, every prompt a row a call (%d MiB free at the load)", at, p.blocks, p.layers, p.free>>20)
		}
		p := load(leave, listed, func(*gpu.Config) {}, false)
		switch {
		case p.err != nil:
			t.Errorf("%s: the load with the CPU listed: %v", at, p.err)
		case p.blocks > 0 && p.rows == 1:
			t.Errorf("%s: %d of %d blocks on the card, and the device takes every prompt a row a call (%d MiB free at the load): %s", at, p.blocks, p.layers, p.free>>20, p.why)
		}
		c := load(leave, []string{spec}, func(*gpu.Config) {}, true)
		var refused *DeviceError
		switch {
		case c.err != nil && c.layers == 0 && (errors.As(c.err, &refused) || strings.Contains(c.err.Error(), "the CPU is not one of the devices listed")):
			t.Logf("%s, the card listed alone: refused by name: %v", at, c.err)
		case c.err != nil:
			t.Errorf("%s, the card listed alone: %v", at, c.err)
		case c.blocks != c.layers || c.rows == 1:
			t.Errorf("%s, the card listed alone: %d of %d blocks on the card at chunk rows %d: %s", at, c.blocks, c.layers, c.rows, c.why)
		default:
			t.Logf("%s, the card listed alone: %d of %d blocks on the card, chunk rows %d, a prompt ran", at, c.blocks, c.layers, c.rows)
		}
	}
	if met == 0 {
		t.Fatalf("on %s no free memory from 256 to 640 MiB left the tier before the decline a block with its prompts a row a call: the sweep never reached the case, and this gate proved nothing", spec)
	}
	t.Logf("%s: the tier before the decline met the case at %d level(s) of the sweep", spec, met)
}
