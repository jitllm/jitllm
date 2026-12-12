package main

import (
	"bytes"
	"os"
	"os/exec"
	"strings"
	"testing"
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
