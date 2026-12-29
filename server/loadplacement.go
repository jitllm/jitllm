package server

import (
	"fmt"
	"strings"

	"github.com/jitllm/jitllm/engine"
)

// LoadPlacement is where a loaded model's blocks run: how many of them a
// device took, and why the rest did not go to one. A model whose blocks all
// stay on the CPU device beside a card says so here, by reason, rather than
// only running slowly.
type LoadPlacement struct {
	Blocks       int
	DeviceBlocks int
	// Devices are the devices the model's tier opened, by id.
	Devices []string
	// NoDevice is why a load that let the server choose its devices opened
	// none (openTier).
	NoDevice string
	// Declines are the blocks the devices refused, by reason
	// (engine.Instance.DeviceDeclines).
	Declines []engine.DeviceDecline
}

// Placement is lm's placement as its instance holds it now.
func (lm *LoadedModel) Placement() LoadPlacement {
	why, _ := lm.whyNoDevice()
	p := LoadPlacement{Blocks: lm.m.Cfg.NLayer, NoDevice: why}
	lm.devMu.RLock()
	p.Devices = append([]string(nil), lm.hwIDs...)
	lm.devMu.RUnlock()
	lm.inst.With(func(in *engine.Instance) {
		p.DeviceBlocks = in.GPULayers()
		p.Declines = in.DeviceDeclines()
	})
	return p
}

// String is the placement in one line and a line a decline reason.
func (p LoadPlacement) String() string {
	switch {
	case p.NoDevice != "":
		return fmt.Sprintf("placed every block on the CPU: no device opened (%s)", p.NoDevice)
	case len(p.Devices) == 0:
		return "placed every block on the CPU, as the load asked"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "placed %d of %d blocks on %s", p.DeviceBlocks, p.Blocks, strings.Join(p.Devices, ","))
	if p.DeviceBlocks < p.Blocks {
		fmt.Fprintf(&b, ", %d on the CPU", p.Blocks-p.DeviceBlocks)
	}
	for _, d := range p.Declines {
		fmt.Fprintf(&b, "\n  %d block(s) declined: %s", d.Blocks, d.Why)
	}
	return b.String()
}
