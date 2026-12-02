package server

import (
	"fmt"
	"math"
	"slices"
	"time"
)

// Fairness is the step loop's policy between throughput and the spread of
// the requests' waits, one level from 0 to 100 (Config.Fairness).
//
// At 0 the loop is first come first served: a request waits for a free row
// and the card's room for its history (kvRoom), a row runs until its
// generation ends, and the admitted prompts are fed oldest first. That is the
// most tokens a second, and under load the worst wait: a request behind a full
// card gets nothing until whole generations ahead of it finish (on a V100 at
// 64 concurrent, a first token minutes out while the rows ahead decoded at
// 12-16 ms a token).
//
// Above 0 three mechanisms engage, each monotonic in the level:
//
//   - Time slices. A decoding row that has generated its quantum of tokens
//     since it was admitted or resumed is parked when a request is waiting
//     for its row or its room (engine.Instance.Park: its blocks' KV and recurrent
//     state from the card, its sealed pages into a store), and the
//     waiting request is admitted in its place. The parked row waits in the
//     same queue and resumes byte for byte (Instance.Resume) when its turn comes;
//     its next token is sampled from the logits it held, so its answer is the
//     one it would have given unparked. The quantum is derived from the
//     measured step and swap times (stepLoop.quantum) and shrinks with the
//     level.
//   - Fair prompt feeding. The level's share of a step's prompt budget is
//     split evenly across the prompts admitted after the oldest, a window of
//     one to three (fairWindow), the rest fed oldest first as at 0, so the
//     oldest prompt does not hold the next ones at zero while it runs.
//   - Ordering. The queue -- new requests and parked rows alike -- is served
//     by the time each began waiting (a parked row's is when it was parked),
//     a high-priority request (jitllm_priority) counted as having waited
//     one time slice longer (stepLoop.boost). Age dominates past that head
//     start, so nothing starves, and the head start shrinks as the level
//     rises.
//
// A parked row's history is on the host while it waits, so a swap costs the
// bus its history twice; that is the throughput the level spends.
const (
	// DefaultFairness is Config.Fairness's default: every wait bounded by
	// time slices, their swaps allowed as much of the card as the decoding.
	// Level 0 is the most tokens a second and, under load, an unbounded wait.
	DefaultFairness = 100
	// fairSwapMax is fairSwapRatio at level 1.
	fairSwapMax = 8.0
	// fairAlpha is how fast the swap and step averages forget.
	fairAlpha = 0.1
)

// fairLevel clamps a configured level; nil is the default.
func fairLevel(p *int) int {
	if p == nil {
		return DefaultFairness
	}
	return min(max(*p, 0), 100)
}

// fairSwapRatio is how many times the swaps' share of a step the decoding
// must outweigh at level f (stepLoop.quantum): fairSwapMax at 1, falling
// geometrically to 1 at 100.
func fairSwapRatio(f int) float64 {
	t := float64(max(f, 1)-1) / 99
	return math.Pow(fairSwapMax, 1-t)
}

// quantum is the time slice the loop runs, in tokens; 0 is none. Each of
// the rows is parked and resumed about once a quantum, so a step spends
// rows*swap/quantum on swaps; the quantum is the shortest that keeps that
// at most the measured decode step over fairSwapRatio -- an eighth of it at
// level 1, all of it at 100. Until a step and a swap are measured it is one
// token, and the first park measures the swap. A slice that ignores its swap
// spends the card moving histories rather than decoding them.
func (lp *stepLoop) quantum() int {
	if lp.fair <= 0 {
		return 0
	}
	if lp.stepNs <= 0 {
		return 1
	}
	swaps := float64(max(len(lp.rows), 1)) * (lp.parkNs + lp.resumeNs)
	return max(1, int(math.Ceil(fairSwapRatio(lp.fair)*swaps/lp.stepNs)))
}

// ewma folds x into the moving average avg.
func ewma(avg, x float64) float64 {
	if avg == 0 {
		return x
	}
	return avg + fairAlpha*(x-avg)
}

// boost is the head start a priority level is worth: one time slice at the
// measured step, so a high-priority request goes ahead of the requests that
// began to wait within the last slice and behind any older. The slice is
// what a waiting row is promised, so the head start is as short as that
// promise; until a step is measured nothing has waited a slice, and priority
// goes first.
func (lp *stepLoop) boost() time.Duration {
	if lp.stepNs <= 0 {
		return math.MaxInt64
	}
	return time.Duration(float64(lp.quantum()) * lp.stepNs)
}

// rowPriority is a request's priority in the queue: 1 for PriorityHigh.
func rowPriority(p string) int {
	if p == PriorityHigh {
		return 1
	}
	return 0
}

// fairShare is the prompt tokens of a budget the level splits evenly across
// its window: a quarter of the budget at 100.
func fairShare(f, budget int) int { return budget * max(f, 0) / 400 }

// fairWindow is how many prompts after the oldest the level's share goes
// to: none at 0, one from 1, three at 100. The window is bounded on purpose.
// Feeding every admitted prompt each step is processor sharing, and prompts
// of near-equal length then all finish late: on a V100 at 64 concurrent
// requests (Llama 3.1 8B) it held 56 prompts prefilling at once, 512 prompt
// rows over 59 sessions a step at about 2 s a step, and no prompt finished
// before its request timed out; at 16 concurrent it raised the first token's
// median from 9.0 s to 14.1 s. Time slices are what bound a wait.
func fairWindow(f int) int {
	if f <= 0 {
		return 0
	}
	return 1 + (f-1)*2/99
}

// key is when r counts as having begun to wait, its priority's head start
// boost taken off: the queue is served smallest first.
func key(r *row, boost time.Duration) time.Time {
	return r.since.Add(-time.Duration(r.prio) * boost)
}

// order sorts the queue for admission. lp.mu held. At level 0 the queue
// stays in arrival order.
func (lp *stepLoop) order() {
	if lp.fair <= 0 {
		return
	}
	b := lp.boost()
	slices.SortStableFunc(lp.waiting, func(x, y *row) int { return key(x, b).Compare(key(y, b)) })
}

// victims is the decoding rows to park so that r is admitted: those past
// their quantum, the lowest priority and longest served first, as few as
// free a row and room for need positions. It is nil when they cannot, so a
// swap that would not admit r parks nobody. lp.mu held.
func (lp *stepLoop) victims(r *row, need, room, page int) []*row {
	q := lp.quantum()
	if q == 0 {
		return nil
	}
	var cand []*row
	for _, x := range lp.rows {
		if !x.prompting() && !x.cancelled.Load() && x.slice >= q && x.n < x.maxTokens {
			cand = append(cand, x)
		}
	}
	slices.SortStableFunc(cand, func(a, b *row) int {
		if a.prio != b.prio {
			return a.prio - b.prio
		}
		return b.slice - a.slice
	})
	rows := len(lp.rows)
	for i, x := range cand {
		rows--
		room += rowPages(x, 0, page) * page
		if rows < lp.width && (page == 0 || rows == 0 || need <= room || lp.admitAll) {
			return cand[:i+1]
		}
	}
	return nil
}

// parkRow takes a decoding row out of the step and parks its session, the
// row going back into the queue. A refused park leaves the row where it was.
// lp.mu held.
func (lp *stepLoop) parkRow(r *row) error {
	// The next token is sampled from these logits after the resume; the
	// instance's buffer behind them may be reused meanwhile.
	if r.logits != nil {
		r.held = append(r.held[:0], r.logits...)
		r.logits = r.held
	}
	if lp.parkDropsLogits {
		clear(r.held)
		r.tok = 0
	}
	before, t0 := lp.room(), time.Now()
	if lp.parkFault != nil {
		return lp.parkFault
	}
	if err := lp.e.parkLocked(r.s); err != nil {
		return err
	}
	lp.parkNs = ewma(lp.parkNs, float64(time.Since(t0)))
	lp.stats.parkFreed.Add(int64(lp.room() - before))
	for i, x := range lp.rows {
		if x == r {
			lp.rows = append(lp.rows[:i], lp.rows[i+1:]...)
			break
		}
	}
	r.parked = true
	r.since = time.Now()
	lp.waiting = append(lp.waiting, r)
	lp.shape++
	lp.stats.parks.Add(1)
	return nil
}

// room is the card's room for history in positions (gpu.GPU.KVRoom), 0 on
// the host.
func (lp *stepLoop) room() int {
	if lp.lm.gpuTier() == nil {
		return 0
	}
	n, _ := lp.lm.gpuTier().KVRoom()
	return n
}

// resumeRow brings a parked row back into the step. lp.mu held.
func (lp *stepLoop) resumeRow(r *row) error {
	t0 := time.Now()
	if err := lp.e.resumeLocked(r.s); err != nil {
		return fmt.Errorf("server: resuming a time-sliced row: %w", err)
	}
	lp.resumeNs = ewma(lp.resumeNs, float64(time.Since(t0)))
	r.parked = false
	r.resumedAt = r.n
	lp.stats.resumes.Add(1)
	return nil
}

// dropParked retires the parked rows whose requests left. Their sessions stay
// parked, and the next generate on one resumes it (admitKV). lp.mu held.
func (lp *stepLoop) dropParked() {
	for i := 0; i < len(lp.waiting); i++ {
		r := lp.waiting[i]
		if !r.parked || !r.cancelled.Load() {
			continue
		}
		lp.waiting = append(lp.waiting[:i], lp.waiting[i+1:]...)
		i--
		lp.mu.Unlock()
		lp.finish(r, FinishCancelled, "", nil)
		lp.mu.Lock()
	}
}
