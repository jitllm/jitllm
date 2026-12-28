package server

import (
	"os"
	"os/exec"
	"testing"
	"time"

	"github.com/jitllm/jitllm/internal/filelock"
)

// rowLock is a row's measurement lock on a shared box (AGENTS.md RULE 2). A
// round takes it once for all its samples and gives it back after, taking it
// again only rowRelock after its release: a release wakes every waiter, and a
// row that locks again at once wins nearly every race. Inside the hold it
// asks quiet (a shell command that succeeds when the pinned cores are quiet)
// once; on busy cores it gives the lock back and asks again rowBusyRetry
// later, so it never holds the lock waiting on another tenant. An empty path
// takes no lock.
type rowLock struct {
	path, quiet string
	released    time.Time
}

const (
	rowRelock    = 15 * time.Second
	rowBusyRetry = time.Minute
)

// take holds the lock with the cores quiet. It returns how long that took and
// the release.
func (l *rowLock) take(t *testing.T) (time.Duration, func()) {
	start := time.Now()
	for {
		release := l.hold(t)
		if l.quiet == "" || exec.Command("sh", "-c", l.quiet).Run() == nil {
			return time.Since(start), release
		}
		release()
		time.Sleep(rowBusyRetry)
	}
}

func (l *rowLock) hold(t *testing.T) func() {
	if l.path == "" {
		return func() {}
	}
	if !l.released.IsZero() {
		time.Sleep(rowRelock - time.Since(l.released))
	}
	f, err := os.OpenFile(l.path, os.O_RDWR|os.O_CREATE, 0o644)
	if err != nil {
		t.Fatalf("the measurement lock: %v", err)
	}
	if err := filelock.Lock(f); err != nil {
		f.Close()
		t.Fatalf("the measurement lock: %v", err)
	}
	return func() {
		filelock.Unlock(f)
		f.Close()
		l.released = time.Now()
	}
}
