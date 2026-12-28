package engine

import (
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/backend/vulkan"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// noDevice is what a device arm does when its device would not open: skip,
// naming the device and the error -- unless an earlier open in this process
// saw the device, in which case the arm fails. A driver that stops loading
// partway through a test binary turns every later arm on it into "no device
// here", which reads as green (RULE 10); vulkan.ErrDevicesVanished is how the
// loader's silence becomes an error.
func noDevice(t *testing.T, what string, err error) {
	t.Helper()
	if errors.Is(err, vulkan.ErrDevicesVanished) {
		t.Fatalf("%s was there earlier in this process and is gone: %v", what, err)
	}
	if testdevices.Selected() && !anyListedOpens() {
		t.Fatalf("no %s here: %v; %s=%s lists devices and none opens: a broken card or driver, not a host without one",
			what, err, testdevices.Var, strings.Join(testdevices.Selection(), ","))
	}
	t.Skipf("no %s here: %v", what, err)
}

// nothingRan ends a gate whose per-model, per-device arms every one bailed
// before they could run, separating the prerequisite from the effect: a host
// with no card skips naming that, and a host that has one but no model is
// testmodels.Missing, which fails unless the run declared itself model-free
// (RULE 11: the model is a task). It is never the answer to an arm that RAN
// and measured nothing -- that is the gate's own failure to report, and
// routing it here would turn a regression into a skip.
func nothingRan(t *testing.T, what string) {
	t.Helper()
	if !anyListedOpens() {
		t.Skipf("%s: no device here", what)
	}
	testmodels.Missing(t, "%s", what)
}

// anyListedOpens reports whether a device the run's selection lists opens.
func anyListedOpens() bool {
	ds := backend.OpenWith(backend.Opts{Admit: testdevices.Admit()})
	for _, d := range ds {
		d.Close()
	}
	return len(ds) > 0
}

// statesItsUnits reports whether the device spec names states its
// multiprocessors. A workgroup split's spread narrows a launch until it holds
// a workgroup for a quarter of the device's units (composer's Split.Spread),
// so a device stating none -- a paravirtual card, a Vulkan driver carrying no
// core-count extension, a software rasterizer -- narrows nothing, and a gate
// asserting that a spread was SELECTED has nothing to assert there. It
// separates that from the effect: "the device could not select it" and "the
// spread made no difference" are the same count without this (RULE 10).
func statesItsUnits(t *testing.T, spec string) bool {
	t.Helper()
	var d backend.Device
	if strings.HasPrefix(spec, "metal") {
		for _, x := range backend.OpenWith(backend.Opts{Admit: testdevices.Admit()}) {
			if d == nil && x.API() == "msl" {
				d = x
				continue
			}
			x.Close()
		}
		if d == nil {
			noDevice(t, spec, nil)
		}
	} else {
		d = rawDevice(t, spec)
	}
	defer d.Close()
	m, ok := d.(backend.MultiprocessorDevice)
	return ok && m.Multiprocessors() > 0
}

// TestMain holds a Vulkan driver for the binary's life, which keeps the ICDs
// loaded while the gates open and close their own (vulkan.Driver), and fails
// the binary when the devices it first enumerated have shrunk by the end,
// which catches an arm that skipped on a vanished device through a path
// noDevice does not cover.
func TestMain(m *testing.M) {
	keep, _ := backend.NewVulkanDriver(backend.Opts{Admit: testdevices.Admit()})
	code := vanishedFails(keep, m.Run())
	keep.Close()
	os.Exit(code)
}

// vanishedFails is code, or a failure naming the Vulkan devices that went
// missing during the run.
func vanishedFails(keep *vulkan.Driver, code int) int {
	if first, now := keep.Vanished(); first > 0 {
		fmt.Fprintf(os.Stderr, "FAIL: the Vulkan loader enumerated %d device(s) when this binary started and "+
			"%d at its end -- every Vulkan arm after that skipped or ran elsewhere\n", first, now)
		return 1
	}
	return code
}
