package composer_test

import (
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jitllm/jitllm/composer"
)

// TestEachWidensAsGrantsComeBack: a walk started inside a walk that holds
// every grant runs on its caller alone, and widens onto the grants the outer
// walk's goroutines give back as they run out of work, while it still has
// work: a lent core a walk's tail leaves is taken by the walk still running.
// Its width never passes the grants there are.
func TestEachWidensAsGrantsComeBack(t *testing.T) {
	if runtime.GOMAXPROCS(0) < 4 {
		t.Skipf("GOMAXPROCS %d: the walk needs four goroutines to widen onto", runtime.GOMAXPROCS(0))
	}
	const grants = 3
	var mu sync.Mutex
	free := grants
	fan := composer.Fan(func(want int) (int, func()) {
		mu.Lock()
		defer mu.Unlock()
		n := 1 + min(want-1, free)
		free -= n - 1
		var once sync.Once
		return n, func() {
			once.Do(func() {
				mu.Lock()
				free += n - 1
				mu.Unlock()
			})
		}
	})
	var running, widest atomic.Int64
	fan.Each(grants+1, func(take func() (int, bool)) {
		for i, ok := take(); ok; i, ok = take() {
			if i > 0 {
				time.Sleep(20 * time.Millisecond)
				continue
			}
			fan.Each(400, func(take func() (int, bool)) {
				for _, ok := take(); ok; _, ok = take() {
					n := running.Add(1)
					for w := widest.Load(); n > w && !widest.CompareAndSwap(w, n); w = widest.Load() {
					}
					time.Sleep(500 * time.Microsecond)
					running.Add(-1)
				}
			})
		}
	})
	if w := widest.Load(); w < 2 || w > grants+1 {
		t.Fatalf("the inner walk ran %d wide once the outer gave its %d grants back, want 2 to %d", w, grants, grants+1)
	}
	if free != grants {
		t.Fatalf("%d of %d grants came back", free, grants)
	}
	t.Logf("the inner walk widened to %d", widest.Load())
}
