package server

import (
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device/gpu"
)

// closeBound is how long an engine on a card holding 64 requests' history may
// take to close: jitllmd closes it on SIGTERM after its own 10 s of HTTP
// grace. The close takes 0.3 s on a V100 here.
const closeBound = 5 * time.Second

// TestAClosingEngineReadsNothingHome loads Llama 3.2 1B wholly onto gpu:0,
// answers 64 concurrent completions of their own text, so the card names
// every sealed page of their history for the model's prefix cache, and
// closes the engine as jitllmd does on SIGTERM. Nothing reads that cache
// again, so the close reads none of the card's named pages home (Stats'
// KVPagesHomed), and it ends within closeBound.
//
// VIOLATION SIGNATURE: an Engine.Close that leaves the model's shared store
// open has the card read every named page back and convert it for the host's
// cache before freeing it: "the close read 8432 named pages home" on a V100,
// and a close ten times as long (3.4 s). The read grows with the history:
// jitllmd serving Llama 3.1 8B there took past two minutes to exit after 128
// requests at 64 concurrent.
func TestAClosingEngineReadsNothingHome(t *testing.T) {
	const name = "Llama-3.2-1B-Instruct-Q4_K_M.jlm"
	requireDevice(t, "gpu:0")
	path := modelPath(t, name)
	e := New(admitConfig(Config{Probe: oneCardProbe, Version: "test", DefaultMaxSeq: 1024, MaxBatchRows: 64}))
	closed := false
	t.Cleanup(func() {
		if !closed {
			e.Close()
		}
	})
	lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "dev", DeviceIDs: []string{"gpu:0"},
		tierConfig: func(c *gpu.Config) { c.KVPage = 64 }})
	if err != nil {
		t.Fatalf("loading %s onto -devices gpu:0: %v", name, err)
	}
	requireWholeOnDevice(t, e, lm)
	if lm.ttft.shared == nil {
		t.Fatal("the model has no shared store: its card names no pages for the prefix cache")
	}
	c := serveEngine(t, e)
	words := strings.Fields(strings.Repeat("the clerk counted barrels of salt on the upper floor while rain fell ", 50))
	const n = 64
	errs := make([]error, n)
	var wg sync.WaitGroup
	for i := range n {
		w := 128
		if i%2 == 1 {
			w = 512
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			errs[i] = complete64(c.url, fmt.Sprintf("%d ", i)+strings.Join(words[:w], " "))
		}()
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			t.Fatalf("request %d: %v", i, err)
		}
	}
	named := lm.ttft.shared.Stats().Sets
	if named == 0 {
		t.Fatal("the card named no page for the prefix cache: the close has nothing to read home")
	}
	g := lm.gpuTier()
	homed := g.Stats().KVPagesHomed
	start := time.Now()
	e.Close()
	closed = true
	took := time.Since(start)
	homed = g.Stats().KVPagesHomed - homed
	t.Logf("%d pages named on the card; the close read %d of them home and took %s", named, homed, took.Round(time.Millisecond))
	if homed != 0 {
		t.Errorf("the close read %d named pages home for a prefix cache nothing reads again", homed)
	}
	if took > closeBound {
		t.Errorf("the close took %s, past %s", took.Round(time.Millisecond), closeBound)
	}
}
