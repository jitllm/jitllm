package composer

import (
	"reflect"
	"testing"
)

// TestMatrixLeanFollowsTheThreadsRegisters holds the matrix pass's lean
// forms to what keys them: a device whose thread holds every lean form's
// registers and not the pass's own (an Apple GPU's 128) forms by them; one
// holding the pass's own (CUDA's 255), one too few for a lean form (a CUDA
// card capped at 32) and one stating none form by the pass's own. The lean
// forms were measured beside the pass's own: a change to those leaves them
// unfitted, and fails here until refitted.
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
	if got := append([]MatrixTile{m.Tile()}, m.Tiles...); !reflect.DeepEqual(got, fitted) || m.LeanVector != (VectorCost{Read: 240, Row: 50}) {
		t.Fatalf("the matrix pass's forms are %v at a lean vector %+v; Lean was measured beside %v at {240 50}: refit it", got, m.LeanVector, fitted)
	}
	lean := Device{Kind: DeviceGPU, Units: 10, Slots: 10 * 1024, ThreadRegs: 128, Shared: 32 << 10, GroupShared: 32 << 10, Matrix: [3]int{16, 16, 16}}
	fit := 0
	for _, tile := range m.Lean {
		fit = max(fit, m.with(tile).regs(tile.Depth, lean))
	}
	own := m.regs(m.Depth, lean)
	if fit > lean.ThreadRegs || own <= lean.ThreadRegs {
		t.Fatalf("the lean forms hold %d registers a thread and the pass's own %d: an Apple GPU's %d does not key them", fit, own, lean.ThreadRegs)
	}
	for _, regs := range []int{0, 32, fit - 1, own, maxThreadRegs} {
		d := lean
		d.ThreadRegs = regs
		if got := m.on(d); !reflect.DeepEqual(got, m) {
			t.Errorf("a device stating %d registers a thread forms by %v, not the pass's own", regs, got.Tile())
		}
	}
	for _, regs := range []int{fit, lean.ThreadRegs, own - 1} {
		d := lean
		d.ThreadRegs = regs
		got := m.on(d)
		if got.Tile() != m.Lean[0] || !reflect.DeepEqual(got.Tiles, m.Lean[1:]) || got.Vector != m.LeanVector || got.Lean != nil {
			t.Errorf("a device stating %d registers a thread forms by %v and %v at %v, not its lean forms", regs, got.Tile(), got.Tiles, got.Vector)
		}
	}
}
