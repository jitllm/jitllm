package testlock

import (
	"fmt"
	"os"
	"os/exec"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/backend/cuda"
	"github.com/jitllm/jitllm/internal/testdevices"
)

const childVar = "JITLLM_TESTLOCK_CHILD"

// TestAPinnedRunNamesTheCardItHolds: a run pinned to one card by
// CUDA_VISIBLE_DEVICES takes the file an unpinned run takes for that card,
// and not the file of a run pinned to another. The driver reads the pin once
// a process, so each run is a child of this one.
func TestAPinnedRunNamesTheCardItHolds(t *testing.T) {
	if os.Getenv(childVar) != "" {
		fmt.Printf("locks=%s\n", strings.Join(names(), ","))
		return
	}
	drv, err := cuda.Load()
	if err != nil {
		t.Skipf("no CUDA driver: %v", err)
	}
	if n, err := drv.Count(); err != nil || n < 2 {
		t.Skipf("needs 2 CUDA cards in sight, has %d (%v)", n, err)
	}
	// run is the files a child selecting spec takes, pinned to the card pin
	// names, or unpinned where pin is empty.
	run := func(pin, spec string) string {
		cmd := exec.Command(os.Args[0], "-test.run=^TestAPinnedRunNamesTheCardItHolds$", "-test.v")
		env := slices.DeleteFunc(os.Environ(), func(v string) bool { return strings.HasPrefix(v, "CUDA_VISIBLE_DEVICES=") })
		cmd.Env = append(env, childVar+"=1", testdevices.Var+"="+spec)
		if pin != "" {
			cmd.Env = append(cmd.Env, "CUDA_VISIBLE_DEVICES="+pin)
		}
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("pinned %q: %v\n%s", pin, err, out)
		}
		_, rest, ok := strings.Cut(string(out), "locks=")
		if !ok {
			t.Fatalf("pinned %q: the child named no lock:\n%s", pin, out)
		}
		line, _, _ := strings.Cut(rest, "\n")
		return line
	}
	first, second, unpinned := run("0", "cuda:0"), run("1", "cuda:0"), run("", "cuda:1")
	t.Logf("pinned to 0: %s; pinned to 1: %s; unpinned cuda:1: %s", first, second, unpinned)
	if first == second {
		t.Errorf("runs pinned to two cards both take %s", first)
	}
	if second != unpinned {
		t.Errorf("a run pinned to card 1 takes %s, an unpinned run on it %s", second, unpinned)
	}
}
