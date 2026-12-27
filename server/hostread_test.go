package server

import (
	"path/filepath"
	"sync/atomic"
	"testing"

	"github.com/jitllm/jitllm/sched"
)

// TestARequestReadsTheHostOnce: a model_id request on a model with its memory
// cache re-divides the host's share once, at its release, and reads the host
// once for it -- through the step loop (a prompt of ids) and on the
// one-at-a-time path (a server with no loop, MaxBatchRows 1). Against a
// re-division at the generate's end and again at the release, each reading the
// host for every bound it computes, a request reads it four times.
func TestARequestReadsTheHostOnce(t *testing.T) {
	path := modelPath(t, deviceModel)
	for _, arm := range []struct {
		name string
		rows int
	}{{"loop", 0}, {"alone", 1}} {
		t.Run(arm.name, func(t *testing.T) {
			e := New(admitConfig(Config{ModelDir: filepath.Dir(path), Version: "test", HostBudget: sched.Bytes(8 << 30), MaxBatchRows: arm.rows}))
			var reads atomic.Int64
			e.hostAvail = func() uint64 { reads.Add(1); return 4 << 30 }
			t.Cleanup(e.Close)
			lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m"})
			if err != nil {
				t.Fatal(err)
			}
			if (lm.loop != nil) != (arm.name == "loop") || lm.ttft.store == nil || lm.ttft.shared == nil || lm.budget == 0 {
				t.Fatalf("a step loop %v, and the model needs a memory cache and a page budget: the gate cannot see what it is about", lm.loop != nil)
			}
			o := GenerateOptions{ModelID: "m", Prompt: idsPrompt(lm.m.Vocab.EncodeSpecial("Once upon a time", true)), MaxTokens: 4, IgnoreEOS: true}
			generate(t, e, o)
			reads.Store(0)
			generate(t, e, o)
			if n := reads.Load(); n != 1 {
				t.Fatalf("a request read the host %d times, want once", n)
			}
		})
	}
}
