package composer_test

import (
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jitllm/jitllm/composer"
)

// TestEachRunsOnItsGrant: a walk takes every index once, on its caller and
// the goroutines its grant names, and a walk started inside a walk that
// holds every grant runs on its caller alone however many the outer one
// gives back while it runs; every grant comes back.
func TestEachRunsOnItsGrant(t *testing.T) {
	if runtime.GOMAXPROCS(0) < 4 {
		t.Skipf("GOMAXPROCS %d: the walk needs four goroutines", runtime.GOMAXPROCS(0))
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
	var outer, running, widest atomic.Int64
	seen := make([]atomic.Int64, 400)
	fan.Each(grants+1, func(take func() (int, bool)) {
		outer.Add(1)
		for i, ok := take(); ok; i, ok = take() {
			if i > 0 {
				time.Sleep(20 * time.Millisecond)
				continue
			}
			fan.Each(len(seen), func(take func() (int, bool)) {
				for j, ok := take(); ok; j, ok = take() {
					seen[j].Add(1)
					n := running.Add(1)
					for w := widest.Load(); n > w && !widest.CompareAndSwap(w, n); w = widest.Load() {
					}
					time.Sleep(500 * time.Microsecond)
					running.Add(-1)
				}
			})
		}
	})
	if n := outer.Load(); n != grants+1 {
		t.Errorf("the outer walk ran on %d goroutines, want its grant's %d", n, grants+1)
	}
	if w := widest.Load(); w != 1 {
		t.Errorf("the inner walk ran %d wide, want 1: it took grants the outer walk gave back", w)
	}
	for j := range seen {
		if n := seen[j].Load(); n != 1 {
			t.Fatalf("index %d taken %d times", j, n)
		}
	}
	if free != grants {
		t.Errorf("%d of %d grants came back", free, grants)
	}
}
