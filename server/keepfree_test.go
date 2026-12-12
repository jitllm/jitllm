package server

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
)

// TestDevicesReportTheirFloor: a device -keep-free names reports its floor
// and the budget it leaves, the planner's own (gpu.BudgetFrom); one it does
// not name reports neither.
func TestDevicesReportTheirFloor(t *testing.T) {
	keep, err := gpu.ParseKeepFree("cuda:0=4G,cpu=2G")
	if err != nil {
		t.Fatal(err)
	}
	e := New(Config{ModelDir: t.TempDir(), KeepFree: keep, Admit: testdevices.Admit(), Probe: func() ([]DeviceInfo, error) { return nil, nil }})
	t.Cleanup(e.Close)
	card := e.pbDevice(DeviceInfo{ID: "cuda:0", Backend: "cuda", FreeMemory: 20 << 30, TotalMemory: 32 << 30, Available: true})
	want, why := gpu.BudgetFrom(20<<30, 32<<30, 4<<30)
	if card.GetKeepFree().GetBytes() != 4<<30 || card.GetBudget().GetBytes() != want || card.GetBudgetWhy() != why {
		t.Fatalf("cuda:0 keeping 4 GiB: floor %v budget %v (%q), want %d (%q)", card.GetKeepFree(), card.GetBudget(), card.GetBudgetWhy(), want, why)
	}
	if !strings.Contains(why, "keeping 4.00 GiB free") {
		t.Fatalf("the budget's reason does not name the floor: %q", why)
	}
	if cpu := e.pbDevice(DeviceInfo{ID: CPUGateID, Backend: "cpu", Available: true}); cpu.GetKeepFree().GetBytes() != 2<<30 || cpu.GetBudget() == nil {
		t.Fatalf("the CPU keeping 2 GiB: floor %v budget %v", cpu.GetKeepFree(), cpu.GetBudget())
	}
	if other := e.pbDevice(DeviceInfo{ID: "cuda:1", Backend: "cuda", FreeMemory: 20 << 30, TotalMemory: 32 << 30}); other.GetKeepFree() != nil || other.GetBudget() != nil {
		t.Fatalf("cuda:1, no floor named: floor %v budget %v", other.GetKeepFree(), other.GetBudget())
	}
}
