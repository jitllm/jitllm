package engine

import (
	"hash/fnv"
	"math"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestRelocationHasNoDowntime holds a move to the shape of weights are
// pages: relocation copies pages while the block keeps running at the
// source and switches at a step boundary. A session decodes through a move
// (PrepareMove), committed only once the target is ready, and every arm
// asserts: tokens ran at the source while the pages were in flight
// (BlockMove.Beside); the commit waited for nothing and the pause it reports
// is the call's whole time; the commit took every block's prepared copy as it
// was (Staged: a card's staged block routed or placed with no preparation, a
// page the CPU read ahead still resident, and the CPU's first token after the
// move faulting in none of them); a move between the CPU and a card copied
// the history ahead and moved at the commit only the positions the tokens
// since wrote (KVAhead, and the card's count of positions migrated inside
// the commit); the source formed nothing for the move and
// neither did a target that keeps the blocks' code (CodeKeeper; the CPU
// device does); the logits are an unmoved control's bit for bit up to the
// commit and after it where both ends run the same kernels; and the ids are
// the control's, across the CPU and a card inside the reduction-order band
// (RULE 11c). The arms: every block card to CPU, CPU to card and card to
// card, a mixture's among them, its expert pages read or staged with its
// blocks; half the blocks to the CPU already running the other half; half
// the blocks to a card stepping another instance's blocks all the while, each
// staged beside its steps and that instance's tokens its run alone's,
// among them, in a build injecting faults, a staging that grows the
// device's KV pools beside its steps, every growth held until one of them
// is in flight (gpu.Faults.SetGrowBeside) and counted meeting it; under a
// page budget of half the blocks, the CPU reading ahead only what fits and
// evicting nothing, a mixture's blocks each with its routing width of
// experts, those the history routed to most (with routed, a history whose
// first tokens ran on the CPU, which counts their routing), and the first token on
// the CPU faulting in no page it read ahead; and a move cancelled once
// ready, which leaves the CPU's frames as they were.
func TestRelocationHasNoDowntime(t *testing.T) {
	a, b := moveDevices(t)
	ran := 0
	dense := []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "qwen35/Qwen3.5-0.8B-Q4_K_M.gguf"}
	for i, name := range append(dense, "olmoe-1b-7b-0924-instruct-Q4_K_M.gguf", "Qwen3-MOE-4x0.6B-Q4_K_M.gguf") {
		t.Run(name, func(t *testing.T) {
			path, ok := existingModel(testmodels.Path(name))
			if !ok {
				testmodels.Missing(t, "MODEL MISSING: %s", name)
			}
			path = jlmOf(t, path)
			arms := []moveArm{{name: "card-cpu", from: a, to: device.CPU},
				{name: "cpu-card", from: device.CPU, to: a},
				{name: "card-card", from: a, to: b},
				{name: "card-cpu-budget", from: a, to: device.CPU, budget: true},
				{name: "cpu-card-budget", from: device.CPU, to: a, budget: true}}
			if i >= len(dense) {
				arms = append(arms, moveArm{name: "card-cpu-budget-routed", from: a, to: device.CPU, budget: true, routed: true})
			} else {
				arms = append(arms,
					moveArm{name: "card-card-busy", from: a, to: b, busy: true},
					moveArm{name: "cpu-card-busy", from: device.CPU, to: a, busy: true},
					moveArm{name: "card-cpu-half", from: a, to: device.CPU, half: true},
					moveArm{name: "card-cpu-cancel", from: a, to: device.CPU, cancel: true})
				if growBesideRuns {
					arms = append(arms, moveArm{name: "card-card-busy-grow", from: a, to: b, busy: true, grow: true})
				}
			}
			for _, arm := range arms {
				t.Run(arm.name, func(t *testing.T) {
					noDowntime(t, path, a, b, arm)
					ran++
				})
			}
		})
	}
	if ran == 0 {
		testmodels.Missing(t, "no arm ran")
	}
}

// moveArm is one move TestRelocationHasNoDowntime makes: blocks from one
// device to another; with half, the lower half of the blocks already on the
// target and the upper half moving; with busy, the upper half moving to a
// card that steps another instance's lower half while it stages them, and
// with grow the other instance holding every block there and the session's
// prompt long enough that the staging grows the pools the other instance
// writes (prewarmKV) as it steps, under poisoned pools and scratch; with budget, the CPU's frames holding half the
// blocks' pages, a mixture's each with its routing width of expert pages
// (what one run of the block holds); with routed, the prompt and the first
// tokens run on the CPU, which counts their routing, and every block moved
// to from before the move is prepared; with cancel,
// the move abandoned once ready.
type moveArm struct {
	name, from, to                           string
	half, busy, grow, budget, routed, cancel bool
}

// devName is the name Account and DeviceOf know device d by.
func devName(d string) string {
	if onCPU(d) {
		return device.CPU
	}
	return gpu.DeviceName(d)
}

// logitSum is a fingerprint of a token's logits, bit for bit.
func logitSum(l []float32) uint64 {
	h := fnv.New64a()
	var b [4]byte
	for _, v := range l {
		x := math.Float32bits(v)
		b[0], b[1], b[2], b[3] = byte(x), byte(x>>8), byte(x>>16), byte(x>>24)
		h.Write(b[:])
	}
	return h.Sum64()
}

func noDowntime(t *testing.T, path, a, b string, arm moveArm) {
	from, to := arm.from, arm.to
	var hold growHold
	gopts := []gpu.Option{gpu.WithDevices(a + "," + b), gpu.WithDeviceTune(gpu.TuneOff)}
	if arm.grow {
		gopts = append(append(gopts, gpu.WithPoisonKV(true), gpu.WithPoisonScratch(true)), hold.opts()...)
	}
	g, err := openGPU(t, gopts...)
	if err != nil || g == nil {
		noDevice(t, a+","+b, err)
	}
	defer g.Close()
	distinctCards(t, g)
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	n := m.Cfg.NLayer
	lo := 0
	if arm.half || arm.busy {
		lo = n / 2
	}
	moved := n - lo
	prompt := m.Vocab.Encode("The river rose every spring until the bridges were islands, and the clerk counted", true)
	busyPrompt := prompt
	if arm.grow {
		prompt = m.Vocab.Encode(strings.Repeat("The river rose every spring until the bridges were islands, and the clerk counted. ", 64), true)
	}
	// The preparation runs as long as it runs: the session decodes until it
	// is ready, up to maxTok tokens, and after more past the commit.
	const maxTok, after, moveAt = 16384, 16, 6
	place := Placement{Rest: &Place{On: from}, Strict: true}
	switch {
	case arm.routed:
		place.Rest = &Place{On: device.CPU}
	case !onCPU(from):
		place.Head = &Place{On: from}
	}
	opts := []Option{WithPlacement(place)}
	// width is a block's routing width of its experts in expert pages, 0
	// without them.
	width := func(li int) int { return min(m.Cfg.NExpertUsed, m.PagedExperts(li)) }
	if arm.budget {
		// The budget covers the always-resident dense region too, so half
		// the blocks is named beside it: a budget inside the region leaves
		// the pages the one-frame floor.
		half := m.Container.H.DenseLen
		for li := range n / 2 {
			half += m.Container.PageBytes(m.Container.PageOf(li)) + uint64(width(li))*m.Container.ExpertPageBytes(li)
		}
		opts = append(opts, WithPageBudget(sched.Bytes(half)))
	}
	src, dst := devName(from), devName(to)
	routes := 0
	for li := lo; li < n; li++ {
		routes += width(li)
	}

	// The moved run decodes on its own greedy ids and the control is then
	// teacher-forced on them: up to the commit the two are compared by a
	// fingerprint of each token's logits, after it value by value.
	type result struct {
		ids    []int32
		sums   []uint64
		lg     [][]float32
		mv     BlockMove
		at     int
		wall   time.Duration
		asks   [2]int64
		keeps  bool
		formed [2]int64
		faults int64
		evict  int64
		held   [2]uint64
		// tail is the positions of history the card migrated inside the
		// commit, want those the tokens since the move was prepared wrote
		// over the blocks that hold a history.
		tail, want int
		// tok is the time of the tokens before the move was prepared and of
		// those that ran while it was in flight.
		tok [2]time.Duration
		// other is the busy target's other instance: its logits'
		// fingerprints, and the tokens it ran while the pages were in flight.
		other       []uint64
		otherBeside int
		// grown is the pages the pools grew ahead, the times a pool layer
		// grew ahead and those of them that began with a submission in flight
		// on the device, while the pages were in flight.
		grown [3]int
		// uses is the instance's counts of every block's experts when the
		// move was prepared. At the commit, page says the CPU's view holds
		// each moved block's page, the block read ahead, and exp each of its
		// experts' pages. need is the pages the first token on the CPU ran
		// that the read-ahead did not hold: the page and every routed expert
		// of a block it did not read, the routed experts outside what it held
		// of one it did. routed is the experts the token routed to, hits
		// those the read-ahead held.
		uses         []uint32
		page         []bool
		exp          [][]bool
		need         int64
		routed, hits int
	}
	run := func(ids []int32, move bool) result {
		r := result{at: -1}
		st := testInstance(t, m, len(prompt)+maxTok+after+1, opts...)
		defer st.Close()
		if err := st.SetDevice(g); err != nil {
			t.Fatalf("%v (%s)", err, g.Err())
		}
		on := func(d string, lo, hi int) {
			t.Helper()
			for li := lo; li < hi; li++ {
				if at, card := st.DeviceOf(li); card == onCPU(d) || card && at != devName(d) {
					t.Fatalf("block %d is on %q, wanted on %s (%s)", li, at, d, g.Err())
				}
			}
		}
		switch {
		case arm.half:
			if _, err := st.MoveBlocks(0, lo, to); err != nil {
				t.Fatal(err)
			}
			on(to, 0, lo)
		case arm.routed:
			on(device.CPU, 0, n)
		default:
			on(from, 0, lo)
		}
		if !arm.routed {
			on(from, lo, n)
		}
		var other *busyInstance
		if move && arm.busy {
			other = openBusy(t, m, g, to, n, busyPrompt, arm.grow)
			defer other.close(t)
		}
		logits, err := st.Prefill(prompt)
		if err != nil {
			t.Fatal(err)
		}
		var pm *PendingMove
		var faulted int64
		total := maxTok + after
		if ids != nil {
			total = len(ids)
		}
		for i := 0; i < total; i++ {
			next := Greedy(logits)
			if ids != nil {
				next = ids[i]
			}
			r.ids = append(r.ids, next)
			if ids == nil && r.at < 0 || ids != nil && i < len(ids)-after {
				r.sums = append(r.sums, logitSum(logits))
			} else {
				r.lg = append(r.lg, append([]float32(nil), logits...))
			}
			if arm.routed && i == moveAt/2 {
				if _, err := st.MoveBlocks(0, n, from); err != nil {
					t.Fatal(err)
				}
				on(from, 0, n)
			}
			if move && i == moveAt {
				r.asks = [2]int64{st.Account(src).Asks, st.Account(dst).Asks}
				r.keeps = keepsEvery(st, to, n)
				r.held[0] = st.fr.Held()
				_, r.evict = st.fr.Faults()
				gs := g.Stats()
				r.grown = [3]int{-gs.KVPrewarmPages, -gs.KVGrowsAhead, -gs.KVGrowsAheadBeside}
				if arm.grow {
					hold.set(true)
				}
				if other != nil {
					other.start()
				}
				if st.hot != nil {
					r.uses = append([]uint32(nil), st.hot.count...)
				}
				if pm, err = st.PrepareMove(lo, n, to); err != nil {
					t.Fatalf("%s -> %s: %v", from, to, err)
				}
			}
			if pm != nil && pm.Ready() {
				gs := g.Stats()
				r.grown[0] += gs.KVPrewarmPages
				r.grown[1] += gs.KVGrowsAhead
				r.grown[2] += gs.KVGrowsAheadBeside
				hold.set(false)
				if other != nil {
					other.flight.Store(false)
				}
				_, out := st.fr.Faults()
				r.evict = out - r.evict
				if arm.cancel {
					pm.Cancel()
					r.held[1] = st.fr.Held()
					on(from, lo, n)
				} else {
					rows := st.PrefillRows()
					faulted, _ = st.fr.Faults()
					for li := lo; li < n; li++ {
						if st.kv.layers[li].p != 0 && !st.readsOther(li) {
							r.want += st.pos - pm.at
						}
					}
					migrated := g.Stats().KVPositionsMigrated
					t0 := time.Now()
					if r.mv, err = pm.Commit(); err != nil {
						t.Fatalf("%s -> %s: %v (%s)", from, to, err, g.Err())
					}
					r.wall = time.Since(t0)
					r.tail = g.Stats().KVPositionsMigrated - migrated
					if got := st.PrefillRows() - rows; got != 0 {
						t.Fatalf("the move computed %d prompt rows again", got)
					}
					if arm.busy {
						on(from, 0, lo)
						on(to, lo, n)
					} else {
						on(to, 0, n)
					}
					if onCPU(to) {
						r.page, r.exp = make([]bool, n), make([][]bool, n)
						for li := lo; li < n; li++ {
							r.page[li] = st.fr.Retains(m.Container.PageOf(li))
							first := m.Container.FirstExpertPage(li)
							r.exp[li] = make([]bool, m.PagedExperts(li))
							for x := range r.exp[li] {
								r.exp[li][x] = st.fr.Retains(first + x)
							}
							if !r.page[li] {
								r.need++
							}
						}
						st.Trace(func(li int, name string, v []float32) {
							if name != "moe_topk" || li < lo || li >= n {
								return
							}
							for _, x := range v {
								if r.routed++; r.page[li] && r.exp[li][int(x)] {
									r.hits++
								} else {
									r.need++
								}
							}
						})
					}
				}
				pm, r.at, total = nil, i, i+1+after
			}
			if ids == nil && r.at < 0 && i >= maxTok {
				t.Fatalf("%s -> %s: the preparation had not landed after %d tokens", from, to, i+1)
			}
			t0 := time.Now()
			if logits, err = st.Forward(next); err != nil {
				t.Fatal(err)
			}
			switch {
			case i < moveAt:
				r.tok[0] += time.Since(t0)
			case pm != nil:
				r.tok[1] += time.Since(t0)
			}
			if move && r.at == i && !arm.cancel {
				in, _ := st.fr.Faults()
				r.faults = in - faulted
				st.Trace(nil)
			}
		}
		if move {
			r.formed = [2]int64{st.Account(src).Asks - r.asks[0], st.Account(dst).Asks - r.asks[1]}
		}
		if other != nil {
			r.other, r.otherBeside = other.finish(t)
		}
		return r
	}

	got := run(nil, true)
	ctl := run(got.ids, false)
	mv := got.mv
	if arm.busy {
		if got.otherBeside == 0 {
			t.Fatalf("the target stepped none of the other instance's tokens while the pages were in flight")
		}
		alone := openBusy(t, m, g, to, n, busyPrompt, arm.grow)
		want := alone.decode(t, len(got.other))
		alone.close(t)
		for i, s := range got.other {
			if want[i] != s {
				t.Fatalf("the other instance's token %d differs from its run alone: the staging changed what its card computed", i)
			}
		}
		t.Logf("the target stepped %d of the other instance's tokens while the pages were in flight, %d in all, each its run alone's",
			got.otherBeside, len(got.other))
		if arm.grow {
			t.Logf("the staging grew the pools ahead by %d pages, %d growths, %d of them with the other instance's step in flight, for a history of %d positions",
				got.grown[0], got.grown[1], got.grown[2], len(prompt)+moveAt)
			switch {
			case got.grown[0] == 0 || got.grown[1] == 0:
				t.Fatalf("the staging grew no pool on the target while the other instance stepped there")
			case got.grown[2] != got.grown[1] || hold.alone() != 0:
				t.Fatalf("%d of %d growths began with the other instance's step in flight (%d held for one in vain): the growths did not meet its steps",
					got.grown[2], got.grown[1], hold.alone())
			}
		}
	}
	t.Logf("%s -> %s: %d of %d blocks, %d taken staged after %v of preparing beside %d tokens; pause %v (call %v, "+
		"waited %v), KV %d B (%d B of it ahead, %d positions at the commit), path %q, head %v; the move asked %s for %d forms and %s for %d (the target keeps "+
		"every block's code: %v); %d page faults on the first token after, %d evictions while reading ahead",
		from, to, len(mv.Moved), moved, mv.Staged, mv.Prepare, mv.Beside, mv.Pause, got.wall, mv.Waited,
		mv.KVBytes, mv.KVAhead, got.tail, mv.Path, mv.Head, src, got.formed[0], dst, got.formed[1], got.keeps, got.faults, got.evict)
	switch {
	case arm.cancel && got.held[1] != got.held[0]:
		t.Fatalf("the cancelled move left the CPU's frames holding %d B, %d B before it", got.held[1], got.held[0])
	case arm.cancel:
	case len(mv.Moved) != moved || len(mv.Declined) != 0:
		t.Fatalf("%d of %d blocks moved, %v declined", len(mv.Moved), moved, mv.Declined)
	case mv.Beside == 0:
		t.Fatalf("no token ran at the source while the pages were in flight: the move waited on its copy")
	case mv.Waited > time.Millisecond:
		t.Fatalf("a commit made once the move was ready waited %v for its preparation", mv.Waited)
	case got.wall-mv.Pause > time.Millisecond:
		t.Fatalf("the commit took %v and reported a pause of %v", got.wall, mv.Pause)
	case arm.budget && onCPU(to) && (mv.Staged == 0 || mv.Staged == moved):
		t.Fatalf("under a budget of half the blocks the CPU read %d of %d ahead", mv.Staged, moved)
	case !(arm.budget && onCPU(to)) && mv.Staged != moved:
		t.Fatalf("the commit took %d of %d blocks as they were prepared", mv.Staged, moved)
	case onCPU(to) && got.evict != 0:
		t.Fatalf("reading ahead evicted %d pages", got.evict)
	case (onCPU(from) || onCPU(to)) && mv.KVAhead == 0:
		t.Fatalf("the commit moved every position of the history: none was copied ahead")
	case (onCPU(from) || onCPU(to)) && got.tail != got.want:
		t.Fatalf("the commit migrated %d positions of history, the tokens since the move was prepared wrote %d", got.tail, got.want)
	case onCPU(to) && got.routed != routes:
		t.Fatalf("the first token on the CPU was traced routing to %d experts, its blocks' widths are %d", got.routed, routes)
	case onCPU(to) && got.faults > got.need:
		t.Fatalf("the first token on the CPU faulted in %d pages, %d of them not read ahead, %d of %d blocks read ahead",
			got.faults, got.need, mv.Staged, moved)
	case got.formed[0] != 0:
		t.Fatalf("the move asked the source %s for %d forms", src, got.formed[0])
	case got.keeps && got.formed[1] != 0:
		t.Fatalf("the move asked %s, which keeps every block's code, for %d forms", dst, got.formed[1])
	case onCPU(to) && !got.keeps:
		t.Fatalf("the CPU device keeps no code of the blocks it is sent")
	}
	if onCPU(to) && !arm.cancel {
		readAheadExperts(t, m, got.page, got.exp, got.uses, lo, n, arm.routed)
		t.Logf("the first token on the CPU routed to %d experts, %d of them read ahead", got.routed, got.hits)
	}
	if len(ctl.sums) != len(got.sums) || len(ctl.lg) != len(got.lg) {
		t.Fatalf("the control ran %d+%d tokens, the move %d+%d", len(ctl.sums), len(ctl.lg), len(got.sums), len(got.lg))
	}
	for i, s := range got.sums {
		if ctl.sums[i] != s {
			t.Fatalf("token %d ran at the source and its logits differ from the control's", i)
		}
	}
	same := arm.cancel || !onCPU(from) && !onCPU(to) && strings.SplitN(from, ":", 2)[0] == strings.SplitN(to, ":", 2)[0]
	var band float64
	flips := 0
	for k := range got.lg {
		i := len(got.sums) + k
		var worst float64
		for j, v := range ctl.lg[k] {
			worst = max(worst, math.Abs(float64(v-got.lg[k][j])))
		}
		if math.IsNaN(worst) {
			t.Fatalf("token %d: a non-finite logit", i)
		}
		band = max(band, worst)
		switch {
		case same && worst != 0:
			t.Fatalf("token %d: two devices running the same kernels differ by %g after the move", i, worst)
		case worst > moveBand(moved):
			t.Fatalf("token %d: the moved logits are %g from the control's, outside the %g band of %d blocks", i, worst, moveBand(moved), moved)
		}
		if id, want := Greedy(got.lg[k]), Greedy(ctl.lg[k]); id != want {
			if margin := topTwoMargin(ctl.lg[k]); float64(margin) > 2*worst {
				t.Fatalf("token %d: id %d against the control's %d, a margin of %g the band (%g) does not cover", i, id, want, margin, worst)
			}
			flips++
		}
	}
	t.Logf("%d tokens, committed at %d; largest logit difference %g, %d ids inside the band's margin; "+
		"%.2f ms a token before the move, %.2f while it was in flight", len(got.ids), got.at, band, flips,
		float64(got.tok[0].Microseconds())/1000/moveAt, float64(got.tok[1].Microseconds())/1000/float64(max(got.at-moveAt, 1)))
}

// readAheadExperts holds a move to the CPU to what its read-ahead reads of a
// mixture's banks: every moved block whose page the CPU's view holds at the
// commit holds at least its routing width of its experts, and of them the
// width the history routed to most by the instance's counts uses when the
// move was prepared -- every expert counted more than the width's last,
// and the width at least that many times. With routed the history's
// routing was counted, so the counts are not all zero.
func readAheadExperts(t *testing.T, m *model.Model, page []bool, exp [][]bool, uses []uint32, lo, n int, routed bool) {
	t.Helper()
	ne, counted := m.Cfg.NExpert, false
	for li := lo; li < n; li++ {
		k := min(m.Cfg.NExpertUsed, len(exp[li]))
		if !page[li] || k == 0 {
			continue
		}
		var c []uint32
		if (li+1)*ne <= len(uses) {
			c = uses[li*ne : (li+1)*ne]
		}
		count := func(x int) uint32 {
			if x < len(c) {
				return c[x]
			}
			return 0
		}
		order := make([]uint32, len(exp[li]))
		for x := range order {
			order[x] = count(x)
		}
		slices.Sort(order)
		last := order[len(order)-k]
		held, atLeast := 0, 0
		for x, in := range exp[li] {
			counted = counted || count(x) > 0
			if !in {
				if count(x) > last {
					t.Fatalf("block %d was read ahead without expert %d, which the history routed to %d times, more than the %d of its width's last", li, x, count(x), last)
				}
				continue
			}
			held++
			if count(x) >= last {
				atLeast++
			}
		}
		switch {
		case held < k:
			t.Fatalf("block %d was read ahead with %d of its experts, its routing width is %d", li, held, k)
		case atLeast < k:
			t.Fatalf("block %d was read ahead with %d experts the history routed to %d times or more, its routing width is %d", li, atLeast, last, k)
		}
	}
	if routed && !counted {
		t.Fatalf("the history's first tokens ran on the CPU and the instance counted none of their routing")
	}
}

// keepsEvery says the device named to keeps every block's code (CodeKeeper):
// the CPU device's execution, or the card view.
func keepsEvery(st *Instance, to string, n int) bool {
	var d any = st.ld
	if onCPU(to) {
		d = st.places[routeLanes]
	}
	k, ok := d.(CodeKeeper)
	if !ok {
		return false
	}
	for li := range n {
		if !k.Keeps(li, st.planFor(li)) {
			return false
		}
	}
	return true
}

// topTwoMargin is the gap between the two largest logits.
func topTwoMargin(l []float32) float32 {
	a, b := float32(math.Inf(-1)), float32(math.Inf(-1))
	for _, v := range l {
		if v > a {
			a, b = v, a
		} else if v > b {
			b = v
		}
	}
	return a - b
}

// busyInstance is another instance of the model on a move's target: its
// lower half, or every block (all), and the projection there, the rest on
// the CPU, every block pinned, decoding on its own goroutine while the move stages its blocks
// beside it.
type busyInstance struct {
	st     *Instance
	logits []float32
	stop   atomic.Bool
	flight atomic.Bool
	done   chan struct{}
	sums   []uint64
	beside int
	err    error
	limit  int
	// started is set once start has run.
	started bool
}

func openBusy(t *testing.T, m *model.Model, g *gpu.GPU, on string, n int, prompt []int32, all bool) *busyInstance {
	t.Helper()
	const limit = 4096
	blocks := map[int]Place{}
	upto := n / 2
	if all {
		upto = n
	}
	for li := range upto {
		blocks[li] = Place{On: on, Pin: true}
	}
	st := testInstance(t, m, len(prompt)+limit+1,
		WithPlacement(Placement{Blocks: blocks, Rest: &Place{On: device.CPU, Pin: true}, Head: &Place{On: on}, Strict: true}))
	if err := st.SetDevice(g); err != nil {
		st.Close()
		t.Fatalf("the other instance: %v (%s)", err, g.Err())
	}
	for li := range upto {
		if at, card := st.DeviceOf(li); !card || at != devName(on) {
			st.Close()
			t.Fatalf("the other instance's block %d is on %q, wanted on %s", li, at, on)
		}
	}
	lg, err := st.Prefill(prompt)
	if err != nil {
		st.Close()
		t.Fatal(err)
	}
	return &busyInstance{st: st, logits: lg, limit: limit, done: make(chan struct{})}
}

// start decodes on another goroutine until finish, counting the tokens that
// ran while flight was set, wholly or in part: a token slower than the
// staging still runs beside it.
func (b *busyInstance) start() {
	b.started = true
	b.flight.Store(true)
	go func() {
		defer close(b.done)
		lg := b.logits
		for i := 0; i < b.limit && !b.stop.Load(); i++ {
			b.sums = append(b.sums, logitSum(lg))
			in := b.flight.Load()
			var err error
			if lg, err = b.st.Forward(Greedy(lg)); err != nil {
				b.err = err
				return
			}
			if in || b.flight.Load() {
				b.beside++
			}
		}
	}()
}

func (b *busyInstance) finish(t *testing.T) ([]uint64, int) {
	t.Helper()
	b.stop.Store(true)
	<-b.done
	if b.err != nil {
		t.Fatalf("the other instance: %v", b.err)
	}
	return b.sums, b.beside
}

// decode is the instance alone: n tokens on its own greedy ids.
func (b *busyInstance) decode(t *testing.T, n int) []uint64 {
	t.Helper()
	var sums []uint64
	lg := b.logits
	for range n {
		sums = append(sums, logitSum(lg))
		var err error
		if lg, err = b.st.Forward(Greedy(lg)); err != nil {
			t.Fatal(err)
		}
	}
	return sums
}

func (b *busyInstance) close(t *testing.T) {
	if b.st == nil {
		return
	}
	b.stop.Store(true)
	if b.started {
		<-b.done
	}
	b.st.Close()
	b.st = nil
}
