package gpu

import (
	"encoding/json"
	"fmt"
	"os"

	"github.com/jitllm/jitllm/backend"
	hw "github.com/jitllm/jitllm/engine/probe"
	"github.com/jitllm/jitllm/engine/tune"
)

// unitSharedTuner and unitSharedRev key a card's measured workgroup memory a
// unit in the tune store.
const (
	unitSharedTuner = "gpu.unitshared"
	unitSharedRev   = 1
)

// measuredUnitShared is the bytes of workgroup memory one of d's units holds
// for the workgroups resident on it, where d's backend states its units but
// not that (Vulkan's vendor extensions): what the tune store holds of the
// card and its driver, else measured now (hw.UnitShared) and kept there.
// 0 where the backend states it or states no units, or the probe fails. A
// split's wave is counted with it (composer.Device.UnitShared).
func measuredUnitShared(kb knobs, d backend.Device) int {
	if units(d) == 0 || sharedPerUnit(d) > 0 {
		return 0
	}
	e := kb.store.Entries()
	k, keep := tune.CardKey(d, unitSharedTuner, unitSharedRev, "")
	keep = keep && e != nil
	var v measuredUnitSharedV
	if keep && kb.tune != TuneForce {
		if b, ok := e.Load(k); ok && json.Unmarshal(b, &v) == nil && v.Bytes > 0 {
			return v.Bytes
		}
	}
	if x, ok := e.(tune.Exclusive); ok && keep {
		if done, err := x.Exclusive(); err == nil {
			defer done()
		}
	}
	n, err := hw.UnitShared(d)
	if err != nil {
		if kb.verbose {
			fmt.Fprintf(os.Stderr, "jitllm: %s: the workgroup memory a unit holds was not measured: %v\n", d.Name(), err)
		}
		return 0
	}
	if kb.verbose {
		fmt.Fprintf(os.Stderr, "jitllm: %s: a unit holds %d bytes of workgroup memory, measured\n", d.Name(), n)
	}
	if keep {
		v.Bytes = n
		if b, err := json.Marshal(v); err == nil {
			if err := e.Save(k, b); err != nil && kb.verbose {
				fmt.Fprintf(os.Stderr, "jitllm: %s: keeping the workgroup memory a unit holds: %v\n", d.Name(), err)
			}
		}
	}
	return n
}

type measuredUnitSharedV struct {
	Bytes int `json:"bytes"`
}
