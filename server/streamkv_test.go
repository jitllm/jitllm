package server

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
)

// TestSixtyFourRequestsWhoseHistoryStreams is the load that killed jitllmd on
// a V100 (httpbench at 64 concurrent requests, Llama 3.1 8B) and then failed
// 172 of 256 requests there: 64 completions at once over HTTP, twice -- the
// second wave on the pooled instances the first left -- with the card's budget
// held below what their histories take. Admission (stepLoop.kvRoom) keeps the
// admitted rows' histories on the card and holds the rest back until rows
// retire, so the rows that run step together: every request completes, the
// budget bound (admissions were put off), and joint steps ran in both waves.
// Before admission every row was admitted, the oldest pages of most sessions
// went home, and a step with two sequences' pages at home is refused as one
// step, so each session ran alone and re-streamed its evicted prefix every
// token, a Sync a pass. Its violation is
// TestSixtyFourRequestsGateDiscriminates.
func TestSixtyFourRequestsWhoseHistoryStreams(t *testing.T) {
	for wave, w := range sixtyFour(t, 2, false) {
		t.Logf("wave %d: %d of 64 requests failed; %d joint steps, %d admissions put off for room, "+
			"%d refusals, %d rows parked for room, %d evictions, %d streamed passes", wave, w.failed, w.joint, w.waits,
			w.refusals, w.roomParks, w.evictions, w.passes)
		if w.failed > 0 {
			t.Fatalf("wave %d: %d of 64 requests failed", wave, w.failed)
		}
		if w.joint == 0 {
			t.Fatalf("wave %d: no joint step ran: the rows stepped one session at a time", wave)
		}
		if w.waits == 0 {
			t.Fatalf("wave %d: no admission was put off: the budget never bound and the gate proved nothing", wave)
		}
	}
}

// TestSixtyFourRequestsGateDiscriminates runs one wave of the gate with every
// waiting request admitted whatever the card has room for, beside one wave
// admitted by room, and demands the card thrash without admission: no
// admission put off, and each joint step streaming at least ten times the
// history through the card that a step of the admitted wave does. A card
// that pages never refuses the step; the thrash is the history it streams.
func TestSixtyFourRequestsGateDiscriminates(t *testing.T) {
	ok := sixtyFour(t, 1, false)[0]
	w := sixtyFour(t, 1, true)[0]
	for _, c := range []struct {
		arm string
		w   waveCounts
	}{{"admitted", ok}, {"violation", w}} {
		t.Logf("%s: %d of 64 requests failed; %d joint steps, %d admissions put off, %d refusals, "+
			"%d rows parked for room, %d evictions, %d streamed passes", c.arm, c.w.failed, c.w.joint, c.w.waits,
			c.w.refusals, c.w.roomParks, c.w.evictions, c.w.passes)
		if c.w.joint == 0 {
			t.Fatalf("%s: no joint step ran", c.arm)
		}
	}
	if w.waits != 0 {
		t.Fatalf("%d admissions were put off with admission off", w.waits)
	}
	if ok.waits == 0 {
		t.Fatalf("the admitted wave put no admission off: the budget never bound and the gate proved nothing")
	}
	if w.evictions == 0 || w.passes*ok.joint < 10*max(ok.passes, 1)*w.joint {
		t.Fatalf("with every request admitted a joint step streamed %d passes (%d evictions), admitted by room %d: "+
			"the load does not bind and the gate cannot tell admission from none",
			w.passes/w.joint, w.evictions, ok.passes/ok.joint)
	}
}

// TestSixtyFourRequestsTimeSliced is the same load at fairness level 100:
// rows are parked for the requests waiting on the card's room, and every
// request still completes, in both waves, with joint steps.
//
// The first wave parks: until a swap has been timed the slice is the
// level's. Past that it is no shorter than keeps the rows' swaps within the
// decode step's share (stepLoop.quantum), which at 64 rows can outlast the
// 128 tokens a request generates, so a later wave may park none.
func TestSixtyFourRequestsTimeSliced(t *testing.T) {
	for wave, w := range sixtyFour(t, 2, false, 100) {
		t.Logf("wave %d: %d of 64 requests failed; %d joint steps, %d parks, %d resumes parked again, "+
			"%d admissions put off, %d refusals, %d evictions", wave, w.failed, w.joint, w.parks, w.short,
			w.waits, w.refusals, w.evictions)
		if w.failed > 0 {
			t.Fatalf("wave %d: %d of 64 requests failed", wave, w.failed)
		}
		if w.joint == 0 {
			t.Fatalf("wave %d: no joint step", wave)
		}
		if wave == 0 && w.parks == 0 {
			t.Fatal("wave 0: no row parked at the level's slice: the gate did not time-slice joint rows")
		}
	}
}

// waveCounts is what one wave of sixtyFour did.
type waveCounts struct {
	failed                                    int
	joint, waits, refusals, evictions, passes int64
	// roomParks is the rows parked because their step alone had no room for
	// their history (parkForRoom).
	roomParks    int64
	parks, short int64
}

// sixtyFour loads Llama 3.2 1B wholly onto gpu:0 with the budget past what
// placement spent holding at most half the wave's histories, whatever a position
// costs in the card's history format, and sends waves of 64 concurrent
// greedy completions, half of 128 words and half of 512; admitAll is the
// violation.
//
// Each request's prompt opens with its own number and wave: prompts that
// agree on a prefix hold its pages once on the card (Instance.ShareKV), and
// 64 histories of one text would take a fraction of the room this load is
// about -- the gate's pressure is 64 histories of their own.
func sixtyFour(t *testing.T, waves int, admitAll bool, level ...int) []waveCounts {
	const name = "Llama-3.2-1B-Instruct-Q4_K_M.jlm"
	requireDevice(t, "gpu:0")
	path := modelPath(t, name)
	cfg := Config{Probe: oneCardProbe, Version: "test", DefaultMaxSeq: 1024, MaxBatchRows: 64}
	if len(level) > 0 {
		cfg.Fairness = &level[0]
	}
	e := New(admitConfig(cfg))
	t.Cleanup(e.Close)
	lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "dev", DeviceIDs: []string{"gpu:0"},
		tierConfig: func(c *gpu.Config) { c.KVPage = 64 }})
	if err != nil {
		t.Fatalf("loading %s onto -devices gpu:0: %v", name, err)
	}
	if lm.loop == nil || lm.gpu == nil {
		t.Fatal("a model loaded onto a device has no step loop")
	}
	lm.loop.admitAll = admitAll
	requireWholeOnDevice(t, e, lm)
	c := serveEngine(t, e)
	words := strings.Fields(strings.Repeat("the clerk counted barrels of salt on the upper floor while rain fell ", 50))
	const n = 64
	prompt := func(wave, i int) string {
		w := 128
		if i%2 == 1 {
			w = 512
		}
		return fmt.Sprintf("%d.%d ", wave, i) + strings.Join(words[:w], " ")
	}
	// The card holds at most half the wave's histories at their full length,
	// priced at what a position of history costs on it: room the budget's
	// step makes, over the positions KVRoom then counts, which include the
	// pool's free pages. What placement spent leaves out the rows' walks,
	// which a history short of room takes back before any page goes home
	// (Stats.OptionalBytes): counted in, the budget would not bind and the
	// violation arm would thrash no more than the admitted one.
	need := 0
	for i := range n {
		need += len(lm.m.Vocab.Encode(prompt(waves-1, i), true)) + 128
	}
	placed := lm.gpu.Stats()
	used := placed.BudgetUsed - placed.OptionalBytes
	const probe = 1 << 30
	if _, err := lm.gpu.SetBudget(used + probe); err != nil {
		t.Fatal(err)
	}
	room, _ := lm.gpu.KVRoom()
	if room <= 0 {
		t.Fatalf("a budget %d bytes past placement leaves no room for history", probe)
	}
	if _, err := lm.gpu.SetBudget(used + uint64(need/2)*probe/uint64(room)); err != nil {
		t.Fatal(err)
	}
	st := &lm.loop.stats
	var out []waveCounts
	for wave := range waves {
		j0, w0, r0, rp0 := st.jointSteps.Load(), st.kvWaits.Load(), st.refusals.Load(), st.roomParks.Load()
		p0, q0 := st.parks.Load(), st.shortResumes.Load()
		s0 := lm.gpu.Stats()
		errs := make([]error, n)
		var wg sync.WaitGroup
		for i := range n {
			wg.Add(1)
			go func() {
				defer wg.Done()
				errs[i] = complete64(c.url, prompt(wave, i))
			}()
		}
		wg.Wait()
		var wc waveCounts
		for i, err := range errs {
			if err != nil {
				wc.failed++
				if wc.failed <= 3 && !admitAll {
					t.Errorf("wave %d, request %d: %v", wave, i, err)
				} else if wc.failed == 1 {
					t.Logf("wave %d, request %d, the first to fail: %v", wave, i, err)
				}
			}
		}
		s1 := lm.gpu.Stats()
		wc.joint, wc.waits, wc.refusals = st.jointSteps.Load()-j0, st.kvWaits.Load()-w0, st.refusals.Load()-r0
		wc.roomParks = st.roomParks.Load() - rp0
		wc.evictions, wc.passes = int64(s1.KVEvictions-s0.KVEvictions), int64(s1.KVStreamPasses-s0.KVStreamPasses)
		wc.parks, wc.short = st.parks.Load()-p0, st.shortResumes.Load()-q0
		out = append(out, wc)
	}
	return out
}

// complete64 posts one greedy 128-token completion of prompt and reports
// anything but a 200 carrying a choice and its tokens.
func complete64(url, prompt string) error {
	// The prompt is plain lowercase words: %q is its JSON string.
	body := fmt.Sprintf(`{"model":"dev","prompt":%q,"max_tokens":128,"temperature":0,"ignore_eos":true}`, prompt)
	resp, err := http.Post(url+"/v1/completions", "application/json", strings.NewReader(body))
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	var out struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage struct {
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	if resp.StatusCode != 200 || json.Unmarshal(b, &out) != nil || len(out.Choices) != 1 ||
		out.Usage.CompletionTokens == 0 {
		return fmt.Errorf("status %d: %s", resp.StatusCode, b)
	}
	return nil
}
