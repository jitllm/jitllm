package server

import (
	"math"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/sched"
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
	want, why := gpu.BudgetFrom("cuda", 20<<30, 32<<30, 4<<30)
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

// TestDevicesReportTheShareAsked: a floor asked as a share of a device's
// memory reports the bytes it resolves to against the device's total -- not
// its free memory, the violation -- the budget those bytes leave, and the
// share beside them; the CPU's share is of the host's total.
func TestDevicesReportTheShareAsked(t *testing.T) {
	keep, err := gpu.ParseKeepFree("cuda:0=12.5%,cpu=5%")
	if err != nil {
		t.Fatal(err)
	}
	e := New(Config{ModelDir: t.TempDir(), KeepFree: keep, Admit: testdevices.Admit(), Probe: func() ([]DeviceInfo, error) { return nil, nil }})
	t.Cleanup(e.Close)
	card := e.pbDevice(DeviceInfo{ID: "cuda:0", Backend: "cuda", FreeMemory: 20 << 30, TotalMemory: 32 << 30, Available: true})
	want, why := gpu.BudgetFrom("cuda", 20<<30, 32<<30, 4<<30)
	if card.GetKeepFree().GetBytes() != 4<<30 || card.GetKeepFreePercent() != 12.5 || card.GetBudget().GetBytes() != want || card.GetBudgetWhy() != why {
		t.Fatalf("cuda:0 keeping 12.5%% of 32 GiB: floor %v (%v%%) budget %v (%q), want 4 GiB, %d (%q)",
			card.GetKeepFree(), card.GetKeepFreePercent(), card.GetBudget(), card.GetBudgetWhy(), want, why)
	}
	_, total := sched.HostFree()
	if total == 0 {
		t.Skip("this host reports no total memory")
	}
	cpu := e.pbDevice(DeviceInfo{ID: CPUGateID, Backend: "cpu", Available: true})
	if cpu.GetKeepFree().GetBytes() != sched.Percent(5).Of(total) || cpu.GetKeepFreePercent() != 5 {
		t.Fatalf("the CPU keeping 5%% of %d: floor %v (%v%%)", total, cpu.GetKeepFree(), cpu.GetKeepFreePercent())
	}
}

// TestAHostShareIsRefusedOutsideItsRange: a request's share of the host is
// above 0 and below 100, and resolves against the host's total.
func TestAHostShareIsRefusedOutsideItsRange(t *testing.T) {
	for _, p := range []float64{-1, 100, 250, math.NaN()} {
		if _, err := hostPercent("load: page_budget_percent", p); err == nil || !strings.Contains(err.Error(), "below 100") {
			t.Errorf("%v%%: %v", p, err)
		}
	}
	_, total := sched.HostFree()
	if total == 0 {
		t.Skip("this host reports no total memory")
	}
	if b, err := hostPercent("x", 25); err != nil || b != total/4 {
		t.Errorf("25%% of %d: %d, %v", total, b, err)
	}
}
