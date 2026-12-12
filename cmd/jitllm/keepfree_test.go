package main

import (
	"strings"
	"testing"
)

// TestRunRefusesAFloorWithoutAFigure: `-keep-free cuda:0=` names a device
// and no memory, and run says so before it opens anything.
func TestRunRefusesAFloorWithoutAFigure(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"cuda:0=", "needs a figure"},
		{"gpu=1G", "no one device"},
	} {
		code, _, stderr := cli(t, "run", "-embedded", "-keep-free", tc.in, "missing.jlm", "hi")
		if code == 0 || !strings.Contains(stderr, tc.want) {
			t.Fatalf("run -keep-free %q: exit %d, stderr %q", tc.in, code, stderr)
		}
	}
	code, stdout, stderr := cli(t, "doctor", "-keep-free", "cuda:0=")
	if code == 0 || !strings.Contains(stdout+stderr, "needs a figure") {
		t.Fatalf("doctor -keep-free cuda:0=: exit %d, output %q", code, stdout+stderr)
	}
}
