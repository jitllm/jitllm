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

// TestAHeldRequestReportsItsWait: on a card whose room for history holds one
// running request and not a second beside it, at fairness 0, the second
// waits for room -- and GetStats says so: its session is WAITING for
// NO_ROOM, the batch's kv_waits rises while it waits, and once it runs the
// session is ADMITTED. The violation admits every request whatever the room
// (admitAll): the second never shows a wait, and the gate must see that.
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
	requireDevice(t, "gpu:0")
	level := 0
	cfg := Config{Probe: oneCardProbe, Version: "test", DefaultMaxSeq: 512, MaxBatchRows: 2, Fairness: &level}
	e := New(admitConfig(cfg))
	t.Cleanup(e.Close)
	lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, deviceModel), ModelID: "dev", DeviceIDs: []string{"gpu:0"},
		tierConfig: func(c *gpu.Config) { c.KVPage = 64 }})
	if err != nil {
		t.Fatal(err)
	}
	requireWholeOnDevice(t, e, lm)
	lm.loop.admitAll = admitAll
	var admittedAs atomic.Int32
	lm.loop.onStarted = func(r *row) {
		if r.maxTokens == 32 {
			admittedAs.Store(r.s.queueState.Load())
		}
	}
	c := serveEngine(t, e)
	long := strings.Repeat("the clerk counted barrels of salt on the upper floor while rain fell ", 24)
	first := &v1.GenerateRequest{ModelId: "dev", Prompt: text(hostPrompts()[0]), MaxTokens: 400, IgnoreEos: true}
	second := &v1.GenerateRequest{ModelId: "dev", Prompt: text(long), MaxTokens: 32, IgnoreEos: true}
	// The room holds the first request's promise and less than the second's
	// beside it, priced at what a position costs on the card.
	placed := lm.gpu.Stats()
	used := placed.BudgetUsed - placed.OptionalBytes
	const probe = 64 << 20
	if _, err := lm.gpu.SetBudget(used + probe); err != nil {
		t.Fatal(err)
	}
	room, _ := lm.gpu.KVRoom()
	if room <= 0 {
		t.Fatal("a budget past placement leaves no room for history")
	}
	na := len(lm.m.Vocab.Encode(hostPrompts()[0], true)) + 400
	want := na + len(lm.m.Vocab.Encode(long, true))/2
	if _, err := lm.gpu.SetBudget(used + uint64(want)*probe/uint64(room)); err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	var errs [2]error
	wg.Add(1)
	go func() {
		defer wg.Done()
		errs[0] = complete(c, first).err
	}()
	waitFor(t, "the first request to decode", func() bool {
		lm.loop.mu.Lock()
		defer lm.loop.mu.Unlock()
		return len(lm.loop.rows) == 1 && !lm.loop.rows[0].prompting()
	})
	wg.Add(1)
	go func() {
		defer wg.Done()
		errs[1] = complete(c, second).err
	}()
	defer wg.Wait()
	stats := func() (*v1.BatchStats, []*v1.SessionStats) {
		st, err := c.telemetry.GetStats(context.Background(), req(&v1.GetStatsRequest{ModelId: "dev"}))
		if err != nil {
			t.Fatal(err)
		}
		return st.Msg.GetModels()[0].GetBatch(), st.Msg.GetSessions()
	}
	state := func(ss []*v1.SessionStats, st v1.QueueState) *v1.SessionStats {
		for _, s := range ss {
			if s.GetQueueState() == st {
				return s
			}
		}
		return nil
	}
	var waits int64
	var held *v1.SessionStats
	for dl := time.Now().Add(10 * time.Second); time.Now().Before(dl) && held == nil; time.Sleep(5 * time.Millisecond) {
		b, ss := stats()
		if held = state(ss, v1.QueueState_QUEUE_STATE_WAITING); held != nil {
			waits = b.GetKvWaits()
		}
	}
	if held == nil {
		return fmt.Errorf("no session showed WAITING while the second request was sent beside a first the room holds alone")
	}
	if held.GetWaitReason() != v1.WaitReason_WAIT_REASON_NO_ROOM || held.GetQueuePosition() != 1 {
		return fmt.Errorf("the held session shows reason %v at queue position %d, want NO_ROOM at 1",
			held.GetWaitReason(), held.GetQueuePosition())
	}
	time.Sleep(20 * time.Millisecond)
	b, ss := stats()
	if s := state(ss, v1.QueueState_QUEUE_STATE_WAITING); s == nil || s.GetSessionId() != held.GetSessionId() {
		return fmt.Errorf("the second request stopped waiting within 20 ms: the first ran out before the gate looked twice")
	}
	if b.GetKvWaits() <= waits || b.GetKvWaits() == 0 {
		return fmt.Errorf("kv_waits stood at %d and then %d while a request waited for room", waits, b.GetKvWaits())
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			t.Fatalf("request %d: %v", i, err)
		}
	}
	if got := v1.QueueState(admittedAs.Load()); got != v1.QueueState_QUEUE_STATE_ADMITTED {
		return fmt.Errorf("the held request's session showed %v once its prompt was in, want ADMITTED", got)
	}
	return nil
}
