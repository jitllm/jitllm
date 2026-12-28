package composer_test

import (
	"math"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestPromptFormsAreSizedByTheWorkgroupMemoryTheDeviceStates forms a
// 512-row prompt's attention (the flash pass) and a 512-row projection (the
// matrix pass, and the split of its row tiles) on a V100's statement, whose
// unit holds 96 KiB of workgroup memory, beside the bytes one workgroup may
// declare: the V100's 48 KiB for the attention, 24 KiB for the projection,
// whose matrix stage fits 48 KiB, and the Vulkan floor for its row tiles.
// Stating both figures, no code may declare past the workgroup's. The arm
// stating the unit's figure alone runs beside it and must declare past the
// workgroup's, or the figure is not load-bearing here.
func TestPromptFormsAreSizedByTheWorkgroupMemoryTheDeviceStates(t *testing.T) {
	unit := composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: ir.SubgroupLanes, Units: 80, Regs: 32,
		ThreadRegs: 255, Shared: 96 << 10, GroupShared: 96 << 10, Matrix: [3]int{16, 16, 16}, ScaleAdd: true, Fragment: ir.MMAVolta(),
		ExactDiv: true, HalfPairs: true, VectorLoads: true, Buffers: 32}
	step := composer.Step{Rows: 512, Page: 64, Keys: 4096, Seqs: 1, ActWindow: 32}
	attend := func(h, hk, dim int) func(composer.Device) ([]composer.Code, error) {
		return func(d composer.Device) ([]composer.Code, error) {
			b := graph.New()
			n := b.KVAppend(b.In("k", hk*dim), b.In("v", hk*dim), 0)
			b.Out(b.Attend(b.In("q", h*dim), n, graph.Attrs{NHead: h, NKVHead: hk, HeadDim: dim, Scale: 1 / math.Sqrt(float64(dim))}))
			_, codes, err := composer.Default().Form(composer.Request{Graph: b.G, Step: step, Device: d,
				History: composer.History{Keys: composer.Pool{ByDim: true}, Values: composer.Pool{Half: true}}})
			return codes, err
		}
	}
	project := func(ty jlm.Type) func(composer.Device) ([]composer.Code, error) {
		return func(d composer.Device) ([]composer.Code, error) {
			b := graph.New()
			b.Out(b.MatVec(b.In("x", 4096), jlm.RoleAttnQ, 4096))
			_, codes, err := composer.Default().Form(composer.Request{Graph: b.G, Step: step, Device: d,
				Formats: map[jlm.Role]jlm.Type{jlm.RoleAttnQ: ty}})
			return codes, err
		}
	}
	forms := []struct {
		name, pass string
		group      int
		form       func(composer.Device) ([]composer.Code, error)
	}{
		{"attention 32q8kv64d", composer.Flash{}.Name(), 48 << 10, attend(32, 8, 64)},
		{"attention 32q8kv128d", composer.Flash{}.Name(), 48 << 10, attend(32, 8, 128)},
		{"attention 16q8kv256d", composer.Flash{}.Name(), 48 << 10, attend(16, 8, 256)},
		{"matvec Q4_K", composer.Matrix{}.Name(), 24 << 10, project(jlm.TypeQ4S)},
		{"matvec F16", composer.Matrix{}.Name(), 24 << 10, project(jlm.TypeF16)},
		{"matvec Q4_K at the floor", composer.Split{}.Name(), vulkanFloorShared, project(jlm.TypeQ4S)},
	}
	over := map[string]int{}
	for _, f := range forms {
		passed := func(codes []composer.Code) int {
			most := 0
			for _, c := range codes {
				if slices.Contains(c.Passes, f.pass) {
					most = max(most, sharedDeclared(c))
				}
			}
			return most
		}
		loose, err := f.form(unit)
		if err != nil {
			t.Fatalf("%s: stating the unit's figure alone: %v", f.name, err)
		}
		n := passed(loose)
		t.Logf("%s: stating the unit's figure alone, the %s pass's widest workgroup declares %d bytes (a workgroup's figure: %d)", f.name, f.pass, n, f.group)
		if n > f.group {
			over[f.pass]++
		}
		stated := unit
		stated.GroupShared = f.group
		tight, err := f.form(stated)
		if err != nil {
			t.Fatalf("%s: stating %d bytes a workgroup: %v", f.name, f.group, err)
		}
		if passed(tight) == 0 {
			t.Errorf("%s: stating %d bytes a workgroup, no code ran the %s pass", f.name, f.group, f.pass)
		}
		for _, c := range tight {
			if n := sharedDeclared(c); n > f.group {
				t.Errorf("%s: %s declares %d bytes of workgroup memory, past the %d the device states", f.name, c.Name, n, f.group)
			}
		}
	}
	for _, pass := range []string{composer.Flash{}.Name(), composer.Matrix{}.Name(), composer.Split{}.Name()} {
		if over[pass] == 0 {
			t.Errorf("no %s form of a device stating the unit's figure alone declared past the workgroup's: the figure is not load-bearing there and this gate proved nothing", pass)
		}
	}
}
