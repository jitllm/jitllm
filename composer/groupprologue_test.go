package composer_test

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
)

// TestAPrologueIsSizedByTheWorkgroupMemoryTheDeviceStates forms a one-row
// matvec whose int8 row is 32 KiB: a device stating 48 KiB a workgroup
// quantizes it inside the matvec's workgroups (the prologue), and one stating
// the Vulkan floor still forms it, declaring nothing past the floor, rather
// than taking the prologue and having the lowering refuse the form.
func TestAPrologueIsSizedByTheWorkgroupMemoryTheDeviceStates(t *testing.T) {
	const K, rows = 32768, 256
	jt, _ := jlm.TypeOf(quant.MXFP4)
	form := func(group int) ([]composer.Code, error) {
		b := graph.New()
		x := b.In("x", K)
		y := b.Emit(graph.OpMatVec, []graph.ValueID{x}, []graph.Result{{Name: "y", Width: rows}},
			[]graph.Binding{{Role: jlm.RoleFFNDown, K: K, Rows: rows}}, graph.Attrs{}, nil, nil)
		b.Out(y[0])
		dev := composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, GroupShared: group,
			ExactDiv: true, HalfPairs: true, VectorLoads: true}
		_, codes, err := composer.Default().Form(composer.Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleFFNDown: jt},
			Step: composer.Step{Rows: 1, Page: 64, Keys: 1, ActWindow: 32}, Device: dev})
		return codes, err
	}
	prologue := func(codes []composer.Code) bool {
		return slices.ContainsFunc(codes, func(c composer.Code) bool { return slices.Contains(c.Passes, "prologue") })
	}
	wide, err := form(48 << 10)
	if err != nil {
		t.Fatalf("at 48 KiB a workgroup: %v", err)
	}
	if !prologue(wide) {
		t.Fatal("at 48 KiB a workgroup no matvec workgroup quantizes its row: the row is not load-bearing and this gate proved nothing")
	}
	floor, err := form(vulkanFloorShared)
	if err != nil {
		t.Fatalf("at %d bytes a workgroup the matvec does not form: %v", vulkanFloorShared, err)
	}
	for _, c := range floor {
		if n := sharedDeclared(c); n > vulkanFloorShared {
			t.Errorf("%s declares %d bytes of workgroup memory, past the %d the device states", c.Name, n, vulkanFloorShared)
		}
	}
}
