package main

import (
	"slices"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// generationInstance is run's instance for the tokens where the card
// declined st a block for its prompts, no prompt chunk's scratch fitting
// beside it (gpu.Stats.PromptRoomDeclines): of st's placement, formed for
// generation alone (engine.ForGeneration), so the card holds that block for
// decode while st runs the prompt's rows of it on the CPU. leases serves it
// for generation, and the session's history of the block moves to it at the
// phase. nil where it places no more blocks on the card than st.
func generationInstance(m *model.Model, st *engine.Instance, dev nn.LayerDevice, gpuLayers int, maxmem uint64, leases *engine.Pool, opts []engine.Option) (*engine.Instance, error) {
	if g, ok := dev.(*gpu.GPU); !ok || g.Stats().PromptRoomDeclines == 0 {
		return nil, nil
	}
	in, err := engine.NewInstance(m, st.MaxSeq(), append(slices.Clip(opts), engine.ForGeneration())...)
	if err != nil {
		return nil, err
	}
	if maxmem > 0 {
		in.SetMemBudget(maxmem)
	}
	if err := in.SetDeviceLayers(dev, gpuLayers); err != nil {
		in.Close()
		return nil, err
	}
	if in.GPULayers() <= st.GPULayers() {
		in.Close()
		return nil, nil
	}
	if err := leases.Serve(in, 1, engine.PhaseGenerate); err != nil {
		in.Close()
		return nil, err
	}
	return in, nil
}
