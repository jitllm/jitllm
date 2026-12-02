package composer

import (
	"reflect"
	"testing"
)

// TestMatrixLeanFollowsTheThreadsRegisters holds the matrix pass's lean
// forms to what keys them: a device stating fewer registers a thread than
// the forms were fitted under (an Apple GPU's 128) forms by them, one
// stating the full 255 (CUDA, NVIDIA's Vulkan) or none forms by the pass's
// own; each lean form holds its sums in 128 registers at its own depth where
// the pass's own does not. The lean forms were measured beside the pass's
// own: a change to those leaves them unfitted, and fails here until refitted.
func TestMatrixLeanFollowsTheThreadsRegisters(t *testing.T) {
	var m Matrix
	for _, p := range gpuProfile().Passes {
		if q, ok := p.(Matrix); ok {
			m = q
		}
	}
	if len(m.Lean) == 0 {
		t.Fatal("the GPU profile's matrix pass states no lean forms")
	}
	fitted := []MatrixTile{
		{Rows: 128, Cols: 64, Depth: 32, Warps: [2]int{2, 2}, Resident: 2},
		{Rows: 128, Cols: 128, Depth: 32, Warps: [2]int{4, 2}, Resident: 1},
		{Rows: 64, Cols: 64, Depth: 32, Warps: [2]int{2, 2}, Resident: 4},
		{Rows: 128, Cols: 32, Depth: 32, Warps: [2]int{4, 1}, Resident: 2},
		{Rows: 128, Cols: 128, Depth: 32, Warps: [2]int{2, 2}, Resident: 2},
		{Rows: 16, Cols: 128, Depth: 32, Warps: [2]int{1, 4}, Resident: 4},
	}
	if got := append([]MatrixTile{m.Tile()}, m.Tiles...); !reflect.DeepEqual(got, fitted) || m.Vector != [2]int{171, 30} {
		t.Fatalf("the matrix pass's forms are %v at vector %v; Lean was measured beside %v at {171 30}: refit it", got, m.Vector, fitted)
	}
	lean := Device{Kind: DeviceGPU, Units: 10, Slots: 10 * 1024, ThreadRegs: 128, Shared: 32 << 10, Matrix: [3]int{16, 16, 16}}
	for _, regs := range []int{0, maxThreadRegs} {
		d := lean
		d.ThreadRegs = regs
		if got := m.on(d); !reflect.DeepEqual(got, m) {
			t.Errorf("a device stating %d registers a thread forms by %v, not the pass's own", regs, got.Tile())
		}
	}
	got := m.on(lean)
	if got.Tile() != m.Lean[0] || !reflect.DeepEqual(got.Tiles, m.Lean[1:]) || got.Vector != m.LeanVector || got.Lean != nil {
		t.Fatalf("a device stating 128 registers a thread forms by %v and %v at %v, not its lean forms", got.Tile(), got.Tiles, got.Vector)
	}
	for _, tile := range m.Lean {
		if r := m.with(tile).regs(tile.Depth, lean); r > lean.ThreadRegs {
			t.Errorf("lean form %v holds %d registers a thread at its depth, past the %d it is for", tile, r, lean.ThreadRegs)
		}
	}
	if r := m.regs(m.Depth, lean); r <= lean.ThreadRegs {
		t.Errorf("the pass's own form holds %d registers a thread at its depth, within the %d the lean forms are for", r, lean.ThreadRegs)
	}
}
