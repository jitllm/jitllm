package server

import (
	"path/filepath"
	"sync/atomic"
	"testing"

	"github.com/jitllm/jitllm/sched"
)

// TestARequestReadsTheHostOnce: a model_id request on a model with its memory
// cache re-divides the host's share once, at its release, and reads the host
// once for it -- through the step loop and alone (a speculative generate,
// which runs apart from the loop; a prompt of spans is a row too). Against a
// re-division at the generate's end and again at the release, each reading
// the host for every bound it computes, a request reads it four times.
func TestARequestReadsTheHostOnce(t *testing.T) {
	path := modelPath(t, deviceModel)
	e := New(admitConfig(Config{ModelDir: filepath.Dir(path), Version: "test", HostBudget: sched.Bytes(8 << 30)}))
	var reads atomic.Int64
	e.hostAvail = func() uint64 { reads.Add(1); return 4 << 30 }
	t.Cleanup(e.Close)
	lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m"})
	if err != nil {
		t.Fatal(err)
	}
	if lm.loop == nil || lm.ttft.store == nil || lm.ttft.shared == nil || lm.budget == 0 {
		t.Fatal("the model has no step loop, no memory cache or no page budget: the gate cannot see what it is about")
	}
	ids := lm.m.Vocab.EncodeSpecial("Once upon a time", true)
	for _, arm := range []struct {
		name string
		spec *Speculation
	}{
		{"loop", nil},
		{"alone", &Speculation{Enabled: true}},
	} {
		t.Run(arm.name, func(t *testing.T) {
			o := GenerateOptions{ModelID: "m", Prompt: idsPrompt(ids), MaxTokens: 4, IgnoreEOS: true, Speculation: arm.spec}
			generate(t, e, o)
			reads.Store(0)
			s0 := lm.loop.stats.steps.Load()
			generate(t, e, o)
			if stepped := lm.loop.stats.steps.Load() != s0; stepped != (arm.name == "loop") {
				t.Fatalf("the request stepped the loop %v", stepped)
			}
			if n := reads.Load(); n != 1 {
				t.Fatalf("a request read the host %d times, want once", n)
			}
		})
	}
}
