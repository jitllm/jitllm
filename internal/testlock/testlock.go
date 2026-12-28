// Package testlock serialises GPU tests across processes.
//
// `go test ./...` runs packages in parallel, and packages that open a device
// contend for VRAM and the driver, failing in a different package each run. A
// file lock costs nothing when uncontended and turns the failure into a wait.
//
// Tests only: nothing in the engine takes it.
package testlock

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/backend/cuda"
	"github.com/jitllm/jitllm/internal/filelock"
	"github.com/jitllm/jitllm/internal/testdevices"
)

// GPU takes the cross-process GPU test lock and releases it when t ends. Every
// package that allocates on a card takes the same file, so two of them do not
// allocate on one card at the same time.
//
// With JITLLM_TEST_DEVICES set the test binary touches only the devices it
// names (internal/testdevices), so the lock is one file per selected device,
// taken in a fixed order: two gates on different cards of one box do not wait
// for each other, and two on the same card still do. With it unset, one file
// serves the whole box.
//
// A lock that cannot be taken is no lock rather than no test: the test runs.
func GPU(t testing.TB) {
	t.Helper()
	for _, n := range names() {
		f, err := os.OpenFile(filepath.Join(os.TempDir(), n), os.O_CREATE|os.O_RDWR, 0o666)
		if err != nil {
			continue
		}
		if err := filelock.Lock(f); err != nil {
			f.Close()
			continue
		}
		t.Cleanup(func() {
			filelock.Unlock(f)
			f.Close()
		})
	}
}

// names is the lock files of the selection, in the order they are taken. A
// CUDA ordinal counts the cards CUDA_VISIBLE_DEVICES shows, so two runs
// pinned to two cards both name cuda:0: a CUDA card is named by its UUID,
// and by its spec where no driver states one. Sorting the files, not the
// specs, gives every process the same order.
func names() []string {
	if !testdevices.Selected() {
		return []string{"jitllm-gpu-test.lock"}
	}
	drv, loadErr := cuda.Load()
	var out []string
	for _, d := range testdevices.Selection() {
		id := strings.ReplaceAll(d, ":", "")
		if ord, ok := strings.CutPrefix(d, "cuda:"); ok && loadErr == nil {
			if n, err := strconv.Atoi(ord); err == nil {
				if u, ok := drv.DeviceUUID(n); ok {
					id = fmt.Sprintf("%x", u)
				}
			}
		}
		out = append(out, "jitllm-gpu-test-"+id+".lock")
	}
	sort.Strings(out)
	return out
}
