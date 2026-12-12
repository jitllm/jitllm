package main

import (
	"bytes"
	"os"
	"os/exec"
	"strings"
	"testing"

	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// TestServeRefusesAFloorWithoutAFigure: `-keep-free cuda:0=` names a device
// and no memory, and serve exits saying so before it loads or listens.
func TestServeRefusesAFloorWithoutAFigure(t *testing.T) {
	if os.Getenv("JITLLMD_KEEPFREE_CHILD") == "1" {
		serve([]string{"-addr", "127.0.0.1:0", "-models", t.TempDir(), "-keep-free", os.Getenv("JITLLMD_KEEPFREE")})
		return
	}
	for _, tc := range []struct{ in, want string }{
		{"cuda:0=", "needs a figure"},
		{"2G,3G", "two figures"},
		{"100%", "leaves it nothing"},
		{"cpu=-3%", "not a share"},
	} {
		cmd := exec.Command(os.Args[0], "-test.run=^TestServeRefusesAFloorWithoutAFigure$")
		cmd.Env = append(os.Environ(), "JITLLMD_KEEPFREE_CHILD=1", "JITLLMD_KEEPFREE="+tc.in)
		var e bytes.Buffer
		cmd.Stderr = &e
		err := cmd.Run()
		if err == nil || !strings.Contains(e.String(), "-keep-free") || !strings.Contains(e.String(), tc.want) {
			t.Fatalf("serve -keep-free %q: %v, stderr %q", tc.in, err, e.String())
		}
	}
}

// TestDevicesPrintsTheShareAsked: `jitllmd devices` prints a floor's bytes
// and, where it was asked as a share, the share beside them.
func TestDevicesPrintsTheShareAsked(t *testing.T) {
	d := &v1.Device{Ref: &v1.DeviceRef{Id: "cuda:0"}, Name: "card",
		KeepFree: &v1.ByteSize{Bytes: 4 << 30, Human: "4.00 GiB"}, KeepFreePercent: 12.5, Budget: &v1.ByteSize{Bytes: 20 << 30}, BudgetWhy: "test"}
	var b bytes.Buffer
	printDevice(&b, d, false)
	if !strings.Contains(b.String(), "keeps 4.00 GiB free (-keep-free, 12.5% asked)") {
		t.Fatalf("the floor's line: %q", b.String())
	}
	d.KeepFreePercent = 0
	b.Reset()
	printDevice(&b, d, false)
	if !strings.Contains(b.String(), "free (-keep-free):") {
		t.Fatalf("a floor in bytes: %q", b.String())
	}
}
