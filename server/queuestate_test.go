package server

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device/gpu"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// TestAHeldRequestReportsItsWait: sixtyFour's load -- 64 completions at
// once on a card whose budget holds half their histories -- at fairness 0,
// where a request held back waits for room alone, and GetStats says so: a
// session is WAITING for NO_ROOM at a queue position, the batch's kv_waits
// rises while it waits, and every row starts ADMITTED. The violation admits
// every request whatever the room (admitAll): no session shows a wait for
// room, and the gate must see that.
func TestAHeldRequestReportsItsWait(t *testing.T) {
	for _, violate := range []bool{false, true} {
		err := heldReportsWait(t, violate)
		t.Logf("violate=%v: %v", violate, err)
		if !violate && err != nil {
			t.Fatal(err)
		}
		if violate && err == nil {
			t.Fatal("VIOLATION: with every request admitted the gate still saw a request waiting for room")
		}
	}
}

// heldReportsWait runs TestAHeldRequestReportsItsWait's load and returns
// what the stats failed to show, nil when they showed all of it.
func heldReportsWait(t *testing.T, admitAll bool) error {
	const name, n = "Llama-3.2-1B-Instruct-Q4_K_M.jlm", 64
	requireDevice(t, "gpu:0")
	level := 0
	cfg := Config{Probe: oneCardProbe, Version: "test", DefaultMaxSeq: 1024, MaxBatchRows: n, Fairness: &level}
	e := New(admitConfig(cfg))
	t.Cleanup(e.Close)
	lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, name), ModelID: "dev", DeviceIDs: []string{"gpu:0"},
		tierConfig: func(c *gpu.Config) { c.KVPage = 64 }})
	if err != nil {
		t.Fatal(err)
	}
	requireWholeOnDevice(t, e, lm)
	lm.loop.admitAll = admitAll
	var started, unadmitted atomic.Int64
	lm.loop.onStarted = func(r *row) {
		started.Add(1)
		if r.s.queueState.Load() != int32(v1.QueueState_QUEUE_STATE_ADMITTED) {
			unadmitted.Add(1)
		}
	}
	c := serveEngine(t, e)
	words := strings.Fields(strings.Repeat("the clerk counted barrels of salt on the upper floor while rain fell ", 50))
	prompt := func(i int) string {
		w := 128
		if i%2 == 1 {
			w = 512
		}
		return fmt.Sprintf("%d ", i) + strings.Join(words[:w], " ")
	}
	// As sixtyFour prices it: half the histories' room.
	need := 0
	for i := range n {
		need += len(lm.m.Vocab.Encode(prompt(i), true)) + 128
	}
	placed := lm.gpu.Stats()
	used := placed.BudgetUsed - placed.OptionalBytes
	const probe = 1 << 30
	if _, err := lm.gpu.SetBudget(used + probe); err != nil {
		t.Fatal(err)
	}
	room, _ := lm.gpu.KVRoom()
	if room <= 0 {
		t.Fatal("a budget past placement leaves no room for history")
	}
	if _, err := lm.gpu.SetBudget(used + uint64(need/2)*probe/uint64(room)); err != nil {
		t.Fatal(err)
	}
	stats := func() (*v1.BatchStats, []*v1.SessionStats) {
		st, err := c.telemetry.GetStats(context.Background(), req(&v1.GetStatsRequest{ModelId: "dev"}))
		if err != nil {
			t.Fatal(err)
		}
		return st.Msg.GetModels()[0].GetBatch(), st.Msg.GetSessions()
	}
	errs := make([]error, n)
	var wg sync.WaitGroup
	var done atomic.Int64
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer done.Add(1)
			errs[i] = complete64(c.url, prompt(i))
		}()
	}
	var held *v1.SessionStats
	var waits, rose int64
	for done.Load() < n && (held == nil || rose == 0) {
		b, ss := stats()
		switch {
		case held == nil:
			for _, s := range ss {
				if s.GetQueueState() == v1.QueueState_QUEUE_STATE_WAITING && s.GetWaitReason() == v1.WaitReason_WAIT_REASON_NO_ROOM && s.GetQueuePosition() >= 1 {
					held, waits = s, b.GetKvWaits()
					break
				}
			}
		case b.GetKvWaits() > waits:
			rose = b.GetKvWaits()
		}
		time.Sleep(2 * time.Millisecond)
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			t.Fatalf("request %d: %v", i, err)
		}
	}
	switch {
	case held == nil:
		b, _ := stats()
		return fmt.Errorf("no session showed WAITING for NO_ROOM while %d requests shared half their room (kv_waits %d)", n, b.GetKvWaits())
	case rose == 0:
		return fmt.Errorf("kv_waits stood at %d while session %s waited for room", waits, held.GetSessionId())
	case started.Load() == 0 || unadmitted.Load() > 0:
		return fmt.Errorf("%d of %d rows started without their session ADMITTED", unadmitted.Load(), started.Load())
	}
	t.Logf("session %s WAITING for NO_ROOM at queue position %d; kv_waits %d then %d; %d rows started ADMITTED",
		held.GetSessionId(), held.GetQueuePosition(), waits, rose, started.Load())
	return nil
}
