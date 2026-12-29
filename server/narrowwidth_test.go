package server

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// TestANarrowerWidthPlacesWhatTheStepWidthDeclined: a card whose budget
// holds a block only beside a reserved width narrower than the step loop's
// (engine.MaxStepRows) places the block there, and a prompt wider than that
// width runs through the server, its tokens the CPU's. Before, the width
// stopped at the step loop's and every block was declined: on a V100 with
// 352 MiB free, through Vulkan, the model ran on the CPU alone.
//
// Each arm loads Qwen3-0.6B on the card JITLLM_TEST_DEVICES selects (default
// cuda:0), listed with the CPU, at a budget of its own (spec=NM) that meets
// the case on a free card. The arm before the change
// (gpu.Config.KeepsStepWidth) places no block: the control that the case
// arose. Against a device that narrows and an engine that asks the card for
// a step's rows past its width, the prompt is refused ("more than the
// reserved width").
func TestANarrowerWidthPlacesWhatTheStepWidthDeclined(t *testing.T) {
	spec := testdevices.Take(t, 1, "cuda:0")[0]
	path := modelPath(t, "Qwen3-0.6B-Q8_0.jlm")
	const gen = 8
	type ran struct {
		blocks, reserved, stepRows int
		toks                       []int32
		ids                        []int32
		m                          *LoadedModel
		e                          *Engine
	}
	run := func(devs []string, tc func(*gpu.Config)) ran {
		e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
		lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: devs, tierConfig: tc})
		if err != nil {
			e.Close()
			t.Fatalf("loading onto %v: %v", devs, err)
		}
		r := ran{m: lm, e: e}
		lm.inst.With(func(in *engine.Instance) { r.blocks, r.stepRows = in.GPULayers(), in.StepRows() })
		if g := lm.gpuTier(); g != nil {
			r.reserved = g.Stats().ReservedRows
		}
		words := strings.Repeat("The history of the printing press began in the workshops of the fifteenth century. ", 60)
		r.ids = lm.m.Vocab.Encode(words, true)[:700]
		err = e.Generate(context.Background(), GenerateOptions{ModelID: "m", Prompt: Prompt{Kind: PromptIDs, IDs: slices.Clone(r.ids)},
			MaxTokens: gen, IgnoreEOS: true, Sampling: &engine.Sampler{}}, func(ev Event) error {
			if ev.Token != nil {
				r.toks = append(r.toks, ev.Token.ID)
			}
			return nil
		})
		if err != nil {
			e.Close()
			t.Fatalf("on %v (%d blocks on the card, a %d-row width, steps of %d rows): a prompt of %d tokens: %v",
				devs, r.blocks, r.reserved, r.stepRows, len(r.ids), err)
		}
		return r
	}
	ref := run([]string{nn.CPU}, nil)
	defer ref.e.Close()
	if len(ref.toks) != gen {
		t.Fatalf("the CPU generated %d of %d tokens", len(ref.toks), gen)
	}
	for _, mib := range []int{192, 224} {
		devs := []string{fmt.Sprintf("%s=%dM", spec, mib), nn.CPU}
		before := run(devs, func(c *gpu.Config) { c.KeepsStepWidth = true })
		before.e.Close()
		got := run(devs, nil)
		t.Logf("%d MiB: before %d of 28 blocks at a %d-row width; now %d at %d, steps of %d rows; %v, the CPU %v",
			mib, before.blocks, before.reserved, got.blocks, got.reserved, got.stepRows, got.toks, ref.toks)
		if before.blocks != 0 {
			got.e.Close()
			t.Fatalf("%d MiB: the arm before the change placed %d block(s): the case did not arise", mib, before.blocks)
		}
		if got.blocks == 0 || got.reserved >= engine.MaxStepRows || got.stepRows != got.reserved {
			got.e.Close()
			t.Fatalf("%d MiB: %d block(s) on the card at a %d-row width, steps of %d rows: the width did not narrow for the block",
				mib, got.blocks, got.reserved, got.stepRows)
		}
		sameAsCPU(t, ref.m.m, fmt.Sprintf("%d MiB", mib), ref.ids, got.toks, ref.toks)
		got.e.Close()
	}
}

// sameAsCPU is sameAsAlone over prompt ids: got equals want up to the first
// place they part, and that place is a tie on the host.
func sameAsCPU(t *testing.T, m *model.Model, what string, ids, got, want []int32) {
	t.Helper()
	for j := range min(len(got), len(want)) {
		if got[j] == want[j] {
			continue
		}
		if gap := hostGap(t, m, ids, want[:j], want[j], got[j]); gap > tieMargin {
			t.Fatalf("%s: token %d is %d on the card and %d on the CPU, %.4f apart on the host\ncard %v\nCPU  %v",
				what, j, got[j], want[j], gap, got, want)
		}
		t.Logf("%s: token %d a tie on the host, not compared past it", what, j)
		return
	}
	if len(got) != len(want) {
		t.Fatalf("%s: %d tokens on the card and %d on the CPU", what, len(got), len(want))
	}
}
