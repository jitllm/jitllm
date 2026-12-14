package gpu

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/internal/testdevices"
)

// TestTheTierMeasuresWhatAUnitHolds holds a card whose runtime states its
// units but not a unit's workgroup memory (Vulkan) to composing with that
// memory measured (composer.Device.UnitShared), so its splits count whole
// waves: with none the wave is 0 and the count a chunk a partition. The
// measurement is kept in the tune store, and a second tier on the store
// reads it.
func TestTheTierMeasuresWhatAUnitHolds(t *testing.T) {
	if infos, err := backend.VulkanDevicesWith(backend.Opts{Admit: testdevices.Admit()}); err != nil || len(infos) == 0 {
		t.Skipf("no Vulkan here: %v", err)
	}
	ran := 0
	for _, spec := range testdevices.Specs("vulkan:0") {
		if !strings.HasPrefix(spec, "vulkan") {
			continue
		}
		store := tune.New(tune.NewMemory())
		var first int
		for open := range 2 {
			g, err := OpenWith(WithAdmit(testdevices.Admit()), WithDevices(spec), WithDeviceTune(TuneOff), WithTuneStore(store))
			if err != nil || g == nil {
				t.Fatalf("%s: %v", spec, err)
			}
			d := g.devs[0]
			if units(d.dev) == 0 || sharedPerUnit(d.dev) > 0 {
				g.Close()
				t.Logf("%s states no units, or a unit's workgroup memory", spec)
				break
			}
			ran++
			got := d.composerDevice(32).UnitShared
			if got <= 0 {
				t.Errorf("%s: %d units, and the composer is told a unit holds %d bytes of workgroup memory", spec, units(d.dev), got)
			}
			k, ok := tune.CardKey(d.dev, unitSharedTuner, unitSharedRev, "")
			var v struct {
				Bytes int `json:"bytes"`
			}
			if b, held := store.Entries().Load(k); !ok || !held || json.Unmarshal(b, &v) != nil || v.Bytes != got {
				t.Errorf("%s: the store holds %d bytes a unit of the %d measured", spec, v.Bytes, got)
			}
			if open == 0 {
				first = got
			} else if got != first {
				t.Errorf("%s: a second tier on the store composes with %d bytes a unit, the first measured %d", spec, got, first)
			}
			t.Logf("%s: a unit holds %d bytes of workgroup memory", spec, got)
			g.Close()
		}
	}
	if ran == 0 {
		t.Skip("no Vulkan device listed")
	}
}
