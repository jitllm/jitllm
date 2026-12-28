package engine

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/nn"
)

// moveDevices is the two devices of one tier the device-to-device gates move
// blocks between: the first two of JITLLM_TEST_DEVICES, or the laptop's one
// card under two backends.
func moveDevices(t *testing.T) (string, string) {
	t.Helper()
	d := testdevices.Take(t, 2, "cuda:0,vulkan:1")
	return d[0], d[1]
}

// TestBlocksMoveBetweenDevices moves every block of a sequence from one device
// of a tier to another mid-generation and back (MoveBlocks), teacher-forced
// on an unmoved control's tokens: no prompt row is computed again, every block
// lands where it was sent, and the logits after each move are the control's --
// bit for bit between two devices running the same kernels, and inside the
// reduction-order band between two backends (RULE 11c).
//
// The default arm prepares each move while the sequence keeps generating
// (PrepareMove) and commits it at the first token the target is ready, the
// history copied device to device: it asserts the direct path ran and the
// blocks were staged. The host arm (WithDirectMoves(false)) is the control
// the direct path is measured against: every history through the instance's
// cache. The upper arm moves only the upper half, so the output projection
// stays behind on a device that no longer holds the last block: the
// projection's own submission, which no placement reached before a block
// could be moved. The CPU arm prepares a move to the CPU and one back from it
// (PrepareMove at both ends), each made at its commit.
func TestBlocksMoveBetweenDevices(t *testing.T) {
	names := append([]string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf"}, relocModels()...)
	// Each subtest converts its own model, so a model missing from the box
	// skips its subtests and not every model after it.
	for _, name := range names {
		src := testmodels.Path(name)
		// A decode row's and a prompt's input rows gathered by the composer
		// on the head's card, wherever block 0 has moved.
		t.Run(name, func(t *testing.T) { blocksMoveBetweenDevices(t, jlmOf(t, src), moveWhole, composedParts) })
		t.Run(name+"/host", func(t *testing.T) {
			blocksMoveBetweenDevices(t, jlmOf(t, src), moveHost, composedParts, WithDirectMoves(false))
		})
		t.Run(name+"/upper", func(t *testing.T) { blocksMoveBetweenDevices(t, jlmOf(t, src), moveUpper, composedParts) })
		t.Run(name+"/split", func(t *testing.T) { blocksMoveBetweenDevices(t, jlmOf(t, src), moveSplit, composedParts) })
		t.Run(name+"/cpu", func(t *testing.T) { blocksMoveBetweenDevices(t, jlmOf(t, src), moveCPU, composedParts) })
	}
	// With the composed CPU on: a block the instance composed for the CPU at
	// its placement there releases its composition as it goes to a card,
	// and the moves between the cards are the same moves.
	for _, name := range cpuServedModels() {
		src := testmodels.Path(name)
		t.Run(name+"/composed-cpu", func(t *testing.T) {
			blocksMoveBetweenDevices(t, jlmOf(t, src), moveWhole, composedParts)
		})
	}
	// Every encoder's readouts: the embedding models and Laya's fixture
	// (embedprinciples_test.go).
	eachEncoder(t, embedBlocksMoveBetweenDevices)
}

// TestTheCPUArmRefusesAWrongMove runs TestBlocksMoveBetweenDevices' CPU arm
// with each wrong move and demands it fails: the history check on every
// model, and the logit band, which the model's own CPU distance sets, too on
// every model above two bits.
func TestTheCPUArmRefusesAWrongMove(t *testing.T) {
	wrong := []string{moveDropsHistory: "drops-history", moveShortPosition: "short-position", moveStaleUpload: "stale-upload"}
	for _, name := range append([]string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf"}, weightTypeModels()...) {
		src := testmodels.Path(name)
		for viol := moveDropsHistory; viol < len(wrong); viol++ {
			t.Run(name+"/"+wrong[viol], func(t *testing.T) {
				path := jlmOf(t, src)
				open := func() (*model.Model, error) { return model.Open(path) }
				band, hist := movedLogitsBand(t, open, moveCPU, composedParts, nil, viol)
				t.Logf("the band: %v; the history: %v", band, hist)
				if hist == nil {
					t.Fatalf("the history check took a move that %s", wrong[viol])
				}
				if band == nil && !lowBit(name) {
					t.Fatalf("the band took a move that %s", wrong[viol])
				}
			})
		}
	}
}

// lowBit is the model the gate runs whose weights are under two bits a
// weight: its logits amplify the CPU's rounding as far as a lost block's
// history moves them.
func lowBit(name string) bool { return strings.Contains(name, "IQ1") }

// The arms of TestBlocksMoveBetweenDevices.
const (
	moveWhole = iota
	moveHost
	moveUpper
	// moveSplit moves the upper half as placed, a KV-sharing group it reaches
	// split over the two cards: the rest of the group stays where it was, and
	// the card reading a history the other card's block writes holds a copy
	// of it.
	moveSplit
	// moveCPU prepares the move to the CPU and the one back to the card.
	moveCPU
)

func blocksMoveBetweenDevices(t *testing.T, path string, arm int, parts nn.Parts, opts ...Option) {
	blocksMoveBetweenDevicesWith(t, path, arm, parts, nil, opts...)
}

// blocksMoveBetweenDevicesWith is blocksMoveBetweenDevices with check given
// the tier's counts once the moves ran.
func blocksMoveBetweenDevicesWith(t *testing.T, path string, arm int, parts nn.Parts, check func(gpu.Stats), opts ...Option) {
	blocksMoveBetweenDevicesOf(t, func() (*model.Model, error) { return model.Open(path) }, arm, parts, check, opts...)
}

// blocksMoveBetweenDevicesOf is blocksMoveBetweenDevicesWith on the model
// open opens.
func blocksMoveBetweenDevicesOf(t *testing.T, open func() (*model.Model, error), arm int, parts nn.Parts, check func(gpu.Stats), opts ...Option) {
	band, hist := movedLogitsBand(t, open, arm, parts, check, moveRight, opts...)
	if band != nil {
		t.Fatal(band)
	}
	if hist != nil {
		t.Fatal(hist)
	}
}

// The moves the CPU arm's band must refuse (RULE 10), each a test-side
// mutation of one move's history:
const (
	moveRight = iota
	// moveDropsHistory: the move to the CPU leaves one moved block's
	// history behind, its pages read as zero.
	moveDropsHistory
	// moveShortPosition: the move to the CPU carries every moved block's
	// history one position short, the last row unwritten.
	moveShortPosition
	// moveStaleUpload: the move back leaves every block on the card with
	// its history as it stood at the move to the CPU, none of the rows the
	// CPU wrote.
	moveStaleUpload
)

// histRows reads block li's history as far as the instance's position from
// the side route r reaches.
func histRows(t *testing.T, st *Instance, r *route, li int) [][]float32 {
	t.Helper()
	if st.readsOther(li) || st.pos == 0 {
		return nil
	}
	_, _, k, v := kvMigBufs(st.kvlAt(li), st.pos)
	if r.kvmig == nil || !r.kvmig.MigrateKV(li, k, v, st.pos, false) {
		t.Fatalf("block %d's history would not read", li)
	}
	return [][]float32{slices.Clone(k), slices.Clone(v)}
}

// moveRoute is the route a move's history leaves from (arrived false) or
// lands on: the CPU's for a move to the CPU's side, the card's otherwise.
func (s *Instance) moveRoute(toCPU, arrived bool) *route {
	if toCPU == arrived {
		return &s.routes[routeLanes]
	}
	return &s.routes[routeView]
}

// zeroRows zeroes block li's history at positions [from, pos) on the side
// route r reaches.
func zeroRows(t *testing.T, st *Instance, r *route, li, from, pos int) {
	t.Helper()
	if st.readsOther(li) {
		return
	}
	_, _, k, v := kvMigBufs(st.kvlAt(li), pos)
	w := st.kvlAt(li).kvDim()
	if r.kvmig == nil || !r.kvmig.MigrateKV(li, k, v, pos, false) {
		t.Fatalf("block %d's history would not read for the violation", li)
	}
	clear(k[from*w:])
	clear(v[from*w:])
	if !r.kvmig.MigrateKV(li, k, v, pos, true) {
		t.Fatalf("block %d's history would not write for the violation", li)
	}
}

// movedLogitsBand is blocksMoveBetweenDevicesOf with the move viol names,
// returning what the logit band found and what the CPU arm's history check
// found.
func movedLogitsBand(t *testing.T, open func() (*model.Model, error), arm int, parts nn.Parts, check func(gpu.Stats), viol int, opts ...Option) (error, error) {
	a, b := moveDevices(t)
	g, err := openGPU(t, gpu.WithDevices(a+","+b), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, a+","+b, err)
	}
	defer g.Close()
	distinctCards(t, g)
	instOpts := append(slices.Clone(opts), WithPlacement(Placement{Rest: &Place{On: a}, Head: &Place{On: a}}))
	m, err := open()
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if arm == moveSplit && !readsAnother(m) {
		t.Skip("no KV-sharing group: the split arm is the upper arm")
	}

	const ntok, moveAt, backAt = 14, 4, 8
	prompt := m.Vocab.Encode("The capital of France is a city that", true)
	maxSeq := len(prompt) + ntok + 1

	// run feeds ids (nil: its own greedy picks) and moves the blocks at
	// moveAt and back at backAt when move is set; histErr is the first
	// moved history that did not arrive as it left.
	var histErr error
	histCompared := 0
	run := func(ids []int32, move bool) ([]int32, [][]float32, []BlockMove) {
		st := testInstance(t, m, maxSeq, instOpts...)
		defer st.Close()
		if err := st.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		placed := st.placedOn(a)
		if len(placed) == 0 {
			t.Skipf("%s took no block of this model: %s", a, g.Err())
		}
		if arm == moveUpper || arm == moveSplit {
			if len(placed) < 2 {
				t.Skipf("%s took %d block(s); the upper half of one is all of it", a, len(placed))
			}
			placed = placed[len(placed)/2:]
		}
		logits, err := st.Prefill(prompt)
		if err != nil {
			t.Fatal(err)
		}
		// The range the moves name: the placed blocks and every KV-sharing
		// group they reach, whole.
		lo, hi := placed[0], placed[len(placed)-1]+1
		wlo, whi := lo, hi
		for _, li := range placed {
			glo, ghi := st.kvSpan(li)
			wlo, whi = min(wlo, glo), max(whi, ghi)
		}
		if arm != moveSplit {
			lo, hi = wlo, whi
		} else if wlo == lo && whi == hi {
			if li := readsOutside(m, lo, hi); li >= 0 {
				t.Fatalf("block %d reads a history of a block outside %d..%d, and the KV-sharing group the move takes is %d..%d", li, lo, hi-1, wlo, whi-1)
			}
			t.Skipf("blocks %d..%d hold every KV-sharing group they reach: nothing to split", lo, hi-1)
		}
		var out []int32
		var lg [][]float32
		var moves []BlockMove
		var pm *PendingMove
		to, from := b, a
		atCPU := 0
		for i := 0; i < ntok; i++ {
			lg = append(lg, append([]float32(nil), logits...))
			next := Greedy(logits)
			if ids != nil {
				next = ids[i]
			}
			out = append(out, next)
			if move && (i == moveAt || i == backAt) {
				to, from = b, a
				if arm == moveCPU {
					to = nn.CPU
				}
				if i == backAt {
					to, from = a, to
				}
				if pm, err = st.PrepareMove(lo, hi, to); err != nil {
					t.Fatalf("%s -> %s, blocks %d..%d: %v", from, to, lo, hi-1, err)
				}
			}
			// The host arm commits at once, as MoveBlocks does; the others at
			// the first token the target is ready, and at the latest the last
			// before the next move, or two tokens before the end, so the
			// logits see where the move back landed.
			if pm != nil && (arm == moveHost || pm.Ready() || i == backAt-1 || i == ntok-3) {
				rows := st.PrefillRows()
				// The CPU arm holds each moved history to its source's rows,
				// a check no model's amplification of the CPU's rounding can
				// hide behind.
				var before [][][]float32
				if arm == moveCPU {
					for li := lo; li < hi; li++ {
						before = append(before, histRows(t, st, st.moveRoute(to == nn.CPU, false), li))
					}
				}
				mv, err := pm.Commit()
				if err != nil {
					t.Fatalf("%s -> %s, blocks %d..%d: %v", from, to, lo, hi-1, err)
				}
				pm = nil
				if viol != moveRight && len(mv.Moved) > 0 {
					switch {
					case to == nn.CPU && viol == moveDropsHistory:
						zeroRows(t, st, &st.routes[routeLanes], mv.Moved[len(mv.Moved)/2], 0, st.pos)
					case to == nn.CPU && viol == moveShortPosition:
						for _, li := range mv.Moved {
							zeroRows(t, st, &st.routes[routeLanes], li, st.pos-1, st.pos)
						}
					case from == nn.CPU && viol == moveStaleUpload:
						for _, li := range mv.Moved {
							zeroRows(t, st, &st.routes[routeView], li, atCPU, st.pos)
						}
					}
				}
				if to == nn.CPU {
					atCPU = st.pos
				}
				for j := range before {
					exact, total, first := sameHistory(histRows(t, st, st.moveRoute(to == nn.CPU, true), lo+j), before[j])
					histCompared += total
					if exact != total && histErr == nil {
						histErr = fmt.Errorf("block %d's history after the move %s -> %s: %d of %d floats as they left%s", lo+j, from, to, exact, total, first)
					}
				}
				if got := st.PrefillRows() - rows; got != 0 {
					t.Fatalf("the move %s -> %s computed %d prompt rows again", from, to, got)
				}
				want := to
				if want == nn.CPU {
					want = ""
				}
				for li := wlo; li < whi; li++ {
					w := want
					if arm == moveSplit && (li < lo || li >= hi) {
						w = a
					}
					if at, _ := st.DeviceOf(li); at != w {
						t.Fatalf("block %d is on %q after a move of %d..%d to %s (declined %v)", li, at, lo, hi-1, to, mv.Declined)
					}
				}
				if held := g.Stats().HistoryCopiesHeld; arm == moveSplit && (held > 0) != (want == b) {
					t.Fatalf("after a move of %d..%d to %s the cards hold %d history copies", lo, hi-1, to, held)
				}
				moves = append(moves, mv)
			}
			if logits, err = st.Forward(next); err != nil {
				t.Fatal(err)
			}
		}
		return out, lg, moves
	}

	ctl, ctlLogits, _ := run(nil, false)
	_, movedLogits, moves := run(ctl, true)
	if len(moves) != 2 || len(moves[0].Moved) == 0 || moves[0].KVBytes+moves[0].RecBytes == 0 {
		t.Fatalf("the moves did not run: %+v", moves)
	}
	if arm == moveCPU && histCompared == 0 {
		t.Fatalf("the CPU arm compared no history across its moves")
	}
	for i, mv := range moves {
		t.Logf("move %d: %d block(s), %d KV and %d recurrent bytes, path %q, %d copied, head moved %v, "+
			"%d staged in %v, pause %v", i, len(mv.Moved), mv.KVBytes, mv.RecBytes, mv.Path, mv.Copied,
			mv.Head, mv.Staged, mv.Prepare, mv.Pause)
	}
	_, mover := any(g.Attach()).(nn.BlockMover)
	switch {
	case arm == moveHost && moves[0].Path != nn.CPU:
		t.Fatalf("the host arm's history went by %q", moves[0].Path)
	case arm != moveHost && mover && moves[0].Path == nn.CPU:
		t.Fatalf("the direct arm's history came home: the direct path did not run")
	case arm == moveWhole && mover && !m.Cfg.MoE() && moves[0].Staged != len(moves[0].Moved):
		t.Fatalf("%d of %d blocks were prepared ahead of the move", moves[0].Staged, len(moves[0].Moved))
	}
	same := arm != moveCPU && strings.SplitN(a, ":", 2)[0] == strings.SplitN(b, ":", 2)[0]
	// The CPU arm's band is the model's own, token by token: cpuBandK times
	// how far the CPU's run lies from the card's with nothing moved, around
	// the same token. A low-bit model amplifies the CPU's activation rounding,
	// and the band grows with it; a move that loses history lands past it.
	var spread []float64
	var refLogits [][]float32
	if arm == moveCPU {
		refLogits = unmovedCPURun(t, m, g, a, b, prompt, ctl, maxSeq, opts)
		for i := range refLogits {
			spread = append(spread, maxDiff(refLogits[i], ctlLogits[i]))
		}
	}
	var band float64
	defer func() { t.Logf("largest logit difference after a move: %g", band) }()
	var out error
	for i := range ctlLogits {
		var worst float64
		for j, v := range ctlLogits[i] {
			worst = max(worst, math.Abs(float64(v-movedLogits[i][j])))
		}
		if math.IsNaN(worst) {
			return fmt.Errorf("token %d: a non-finite logit", i), histErr
		}
		band = max(band, worst)
		if spread != nil {
			t.Logf("token %d: moved %.4f (NMSE %.3e), the CPU's run %.4f (NMSE %.3e) from the control", i, worst,
				swaNMSE(movedLogits[i], ctlLogits[i]), spread[i], swaNMSE(refLogits[i], ctlLogits[i]))
		}
		limit := 2.5
		if spread != nil {
			limit = cpuBandK * slices.Max(spread[max(i-1, 0):min(i+2, len(spread))])
		}
		switch {
		case i <= moveAt && worst != 0:
			t.Fatalf("token %d is before any move and its logits differ by %g", i, worst)
		case same && worst != 0:
			t.Fatalf("token %d: two devices running the same kernels differ by %g after a move", i, worst)
		case worst > limit && out == nil:
			out = fmt.Errorf("token %d: the moved logits are %g from the control's, outside the band %g", i, worst, limit)
		}
	}
	if out != nil || histErr != nil {
		return out, histErr
	}
	composedRan(t, parts, nil, g)
	if check != nil {
		check(g.Stats())
	}
	if parts&nn.ComposedEmbed != 0 {
		st := g.Stats()
		n, d := st.ServedPart(nn.ComposedEmbed)
		np, dp := st.ServedPart(nn.PromptEmbed)
		if n == 0 || d != 0 || np == 0 || dp != 0 {
			t.Fatalf("the composer gathered %d steps' rows (%d declined) and %d prompts' (%d declined): %s", n, d, np, dp, declinesOf(st))
		}
		t.Logf("the composer gathered %d steps' rows and %d prompts', the head moved %v", n, np, moves[0].Head)
	}
	return nil, nil
}

// cpuBandK is the multiple of the distance between the CPU's unmoved run and
// the card's, the largest of a token's and its two neighbours', that the CPU
// arm's moved logits may reach on that token: one token's distance alone
// dips below a right move's. A right move reaches at most 1.11 of it on the
// four models the gate runs, on either backend, and a wrong one on the
// models above two bits at least 2.2. On a one-bit model a wrong move can
// land inside it (one block's history dropped reaches 1.08), so the moved
// histories are held to their sources too, bit for bit.
const cpuBandK = 1.5

// maxDiff is the largest difference between two logit rows.
func maxDiff(a, b []float32) float64 {
	var d float64
	for j, v := range a {
		d = max(d, math.Abs(float64(v-b[j])))
	}
	return d
}

// unmovedCPURun runs every block and the projection on the CPU from the prompt on,
// teacher-forced on ids, and gives each token's logits.
func unmovedCPURun(t *testing.T, m *model.Model, g *gpu.GPU, a, b string, prompt, ids []int32, maxSeq int, opts []Option) [][]float32 {
	t.Helper()
	st := testInstance(t, m, maxSeq, append(slices.Clone(opts), WithPlacement(Placement{Rest: &Place{On: nn.CPU}, Head: &Place{On: nn.CPU}}))...)
	defer st.Close()
	if err := st.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if on := len(st.placedOn(a)) + len(st.placedOn(b)); on > 0 {
		t.Fatalf("the CPU's run left %d block(s) on the cards", on)
	}
	logits, err := st.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	var lg [][]float32
	for i := range ids {
		lg = append(lg, append([]float32(nil), logits...))
		if math.IsNaN(maxDiff(logits, logits)) {
			t.Fatalf("token %d: a non-finite logit on the CPU", i)
		}
		if logits, err = st.Forward(ids[i]); err != nil {
			t.Fatal(err)
		}
	}
	return lg
}

// placedOn lists the blocks the named device holds for this Instance.
func (s *Instance) placedOn(name string) []int {
	var out []int
	for li := s.lo; li < s.hi; li++ {
		if at, ok := s.DeviceOf(li); ok && at == nn.DeviceName(name) {
			out = append(out, li)
		}
	}
	return out
}

// TestBlocksMoveToADeviceAddedLater: a tier opened on one card takes a second
// mid-sequence (gpu.GPU.AddDevices), the blocks move onto it and back with
// their history, and the logits stay in the band of a run that never moved --
// the plasticity a running model needs to reach a card it was not opened with,
// without a second tier holding its weights twice.
func TestBlocksMoveToADeviceAddedLater(t *testing.T) {
	a, b := moveDevices(t)
	g, err := openGPU(t, gpu.WithDevices(a), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, a, err)
	}
	defer g.Close()
	instOpts := []Option{WithPlacement(Placement{Rest: &Place{On: a}, Head: &Place{On: a}})}
	m, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	const ntok, moveAt, backAt = 10, 3, 7
	prompt := m.Vocab.Encode("The capital of France is a city that", true)
	run := func(ids []int32, move bool) [][]float32 {
		st := testInstance(t, m, len(prompt)+ntok+1, instOpts...)
		defer st.Close()
		if err := st.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		placed := st.placedOn(a)
		if len(placed) == 0 {
			t.Skipf("%s took no block: %s", a, g.Err())
		}
		lo, hi := placed[0], placed[len(placed)-1]+1
		logits, err := st.Prefill(prompt)
		if err != nil {
			t.Fatal(err)
		}
		var lg [][]float32
		for i := 0; i < ntok; i++ {
			lg = append(lg, append([]float32(nil), logits...))
			next := Greedy(logits)
			if ids != nil {
				next = ids[i]
			}
			if move && i == moveAt {
				added, err := g.AddDevices(b)
				if err != nil || len(added) != 1 {
					t.Fatalf("adding %s: %v %v", b, added, err)
				}
				if _, err := g.AddDevices(b); err == nil {
					t.Fatalf("%s was added twice", b)
				}
			}
			if move && (i == moveAt || i == backAt) {
				to := b
				if i == backAt {
					to = a
				}
				mv, err := st.MoveBlocks(lo, hi, to)
				if err != nil || len(mv.Moved) == 0 {
					t.Fatalf("move to %s: %+v %v", to, mv, err)
				}
				if at, _ := st.DeviceOf(placed[0]); at != nn.DeviceName(to) {
					t.Fatalf("block %d is on %q after a move to %s", placed[0], at, to)
				}
			}
			if logits, err = st.Forward(next); err != nil {
				t.Fatal(err)
			}
		}
		return lg
	}
	ctl := run(nil, false)
	var ids []int32
	for _, l := range ctl {
		ids = append(ids, Greedy(l))
	}
	moved := run(ids, true)
	for i := range ctl {
		var worst float64
		for j, v := range ctl[i] {
			worst = max(worst, math.Abs(float64(v-moved[i][j])))
		}
		switch {
		case math.IsNaN(worst):
			t.Fatalf("token %d: a non-finite logit", i)
		case i <= moveAt && worst != 0:
			t.Fatalf("token %d is before any move and differs by %g", i, worst)
		case worst > 2.5:
			t.Fatalf("token %d: %g from the control, outside the band", i, worst)
		}
	}
}

// TestABinary16HistoryMovesToTheDevice: a session that built its history on
// the host in the f16 cache moves onto a device and back mid-sequence -- its
// rows widened on the way up and narrowed home (moveKV) -- and the logits
// stay in the band of a host run that never moved. A host-loaded model need not
// give up the f16 cache to keep its plasticity.
func TestABinary16HistoryMovesToTheDevice(t *testing.T) {
	a, _ := moveDevices(t)
	g, err := openGPU(t, gpu.WithDevices(a), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, a, err)
	}
	defer g.Close()
	instOpts := []Option{WithKVF16(true)}
	m, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	const ntok, upAt, homeAt = 10, 3, 7
	prompt := m.Vocab.Encode("The capital of France is a city that", true)
	run := func(ids []int32, move bool) [][]float32 {
		st := testInstance(t, m, len(prompt)+ntok+1, instOpts...)
		defer st.Close()
		if st.kvFmt != nn.KVF16 {
			t.Skipf("the host cache is %v, not binary16: this gate proved nothing", st.kvFmt)
		}
		logits, err := st.Prefill(prompt)
		if err != nil {
			t.Fatal(err)
		}
		var lg [][]float32
		for i := 0; i < ntok; i++ {
			lg = append(lg, append([]float32(nil), logits...))
			next := Greedy(logits)
			if ids != nil {
				next = ids[i]
			}
			if move && i == upAt {
				if err := st.SetDevice(g); err != nil {
					t.Fatalf("a binary16 history with %d positions could not attach: %v", st.pos, err)
				}
				if st.SetGPULayers(m.Cfg.NLayer); st.GPULayers() == 0 {
					t.Skipf("%s took no block: %s", a, g.Err())
				}
			}
			if move && i == homeAt {
				if st.SetGPULayers(0); st.GPULayers() != 0 {
					t.Fatalf("%d blocks stayed on the device", st.GPULayers())
				}
			}
			if logits, err = st.Forward(next); err != nil {
				t.Fatal(err)
			}
		}
		return lg
	}
	ctl := run(nil, false)
	var ids []int32
	for _, l := range ctl {
		ids = append(ids, Greedy(l))
	}
	moved := run(ids, true)
	for i := range ctl {
		var worst float64
		for j, v := range ctl[i] {
			worst = max(worst, math.Abs(float64(v-moved[i][j])))
		}
		switch {
		case math.IsNaN(worst):
			t.Fatalf("token %d: a non-finite logit", i)
		case i <= upAt && worst != 0:
			t.Fatalf("token %d is before the move and differs by %g", i, worst)
		case worst > 2.5:
			t.Fatalf("token %d: %g from the host control, outside the band", i, worst)
		}
	}
}

// TestAnyRangeMovesWithItsHistory: placement is a set. A middle range of
// blocks goes to the device mid-sequence (PlaceBlocks), part of it comes home
// leaving a hole between two device runs (MoveBlocks to the CPU), the rest after it,
// and every token stays in the band of a host run that never moved.
func TestAnyRangeMovesWithItsHistory(t *testing.T) {
	a, _ := moveDevices(t)
	g, err := openGPU(t, gpu.WithDevices(a), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, a, err)
	}
	defer g.Close()
	instOpts := []Option{WithKVF16(false)}
	m, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	n := m.Cfg.NLayer
	const ntok, placeAt, holeAt, homeAt = 12, 3, 6, 9
	prompt := m.Vocab.Encode("The capital of France is a city that", true)
	run := func(ids []int32, move bool) [][]float32 {
		st := testInstance(t, m, len(prompt)+ntok+1, instOpts...)
		defer st.Close()
		if move {
			if err := st.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			st.SetGPULayers(0)
		}
		logits, err := st.Prefill(prompt)
		if err != nil {
			t.Fatal(err)
		}
		var lg [][]float32
		for i := 0; i < ntok; i++ {
			lg = append(lg, append([]float32(nil), logits...))
			next := Greedy(logits)
			if ids != nil {
				next = ids[i]
			}
			switch {
			case move && i == placeAt:
				got, err := st.PlaceBlocks(n/4, 3*n/4)
				if err != nil || got != n/2 {
					t.Fatalf("placed %d of blocks %d..%d: %v (%s)", got, n/4, 3*n/4-1, err, g.Err())
				}
				if st.devAt(0) || st.devAt(n-1) || !st.devAt(n/4) {
					t.Fatalf("the placement is not the range asked")
				}
			case move && i == holeAt:
				got, err := st.MoveBlocks(n/4+1, n/4+3, nn.CPU)
				if err != nil || len(got.Moved) != 2 {
					t.Fatalf("moved %v to the CPU: %v", got.Moved, err)
				}
				if !st.devAt(n/4) || st.devAt(n/4+1) || !st.devAt(n/4+3) {
					t.Fatalf("no hole between two device runs")
				}
			case move && i == homeAt:
				if _, err := st.MoveBlocks(0, n, nn.CPU); err != nil {
					t.Fatal(err)
				}
				if st.devCount() != 0 {
					t.Fatalf("%d blocks stayed on the device", st.devCount())
				}
			}
			if logits, err = st.Forward(next); err != nil {
				t.Fatal(err)
			}
		}
		return lg
	}
	ctl := run(nil, false)
	var ids []int32
	for _, l := range ctl {
		ids = append(ids, Greedy(l))
	}
	moved := run(ids, true)
	for i := range ctl {
		var worst float64
		for j, v := range ctl[i] {
			worst = max(worst, math.Abs(float64(v-moved[i][j])))
		}
		switch {
		case math.IsNaN(worst):
			t.Fatalf("token %d: a non-finite logit", i)
		case i <= placeAt && worst != 0:
			t.Fatalf("token %d is before the move and differs by %g", i, worst)
		case worst > 2.5:
			t.Fatalf("token %d: %g from the host control, outside the band", i, worst)
		}
	}
}

// TestTwoModelsShareACardThroughTheRegistry: two models, each with its own
// tier, on one card whose shared pool (gpu.WithPoolRegistry) cannot hold
// both: the second places what the card has left; when the first brings its
// blocks home the second takes the room. Without the registry each tier keeps
// the budget it opened with and the room the first gave back stays out of the
// second's reach -- the orchestrator's room to make.
func TestTwoModelsShareACardThroughTheRegistry(t *testing.T) {
	a, _ := moveDevices(t)
	for _, shared := range []bool{true, false} {
		t.Run(fmt.Sprintf("shared=%v", shared), func(t *testing.T) {
			var reg *gpu.PoolRegistry
			opts := []gpu.Option{gpu.WithDevices(a + "=1G"), gpu.WithDeviceTune(gpu.TuneOff)}
			if shared {
				reg = gpu.NewPoolRegistry()
				opts = append(opts, gpu.WithPoolRegistry(reg))
			}
			ga, err := openGPU(t, opts...)
			if err != nil || ga == nil {
				noDevice(t, a, err)
			}
			defer ga.Close()
			gb, err := openGPU(t, opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer gb.Close()
			ma, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")))
			if err != nil {
				t.Fatal(err)
			}
			defer ma.Close()
			mb, err := model.Open(jlmOf(t, testmodels.Path("Qwen3-0.6B-Q8_0.gguf")))
			if err != nil {
				t.Fatal(err)
			}
			defer mb.Close()
			sa, sb := testInstance(t, ma, 64), testInstance(t, mb, 64)
			defer sa.Close()
			defer sb.Close()
			if err := sa.SetDevice(ga); err != nil {
				t.Fatal(err)
			}
			if err := sb.SetDevice(gb); err != nil {
				t.Fatal(err)
			}
			na, nb := sa.GPULayers(), sb.GPULayers()
			if na == 0 {
				t.Skipf("the first model took no block of %s: %s", a, ga.Err())
			}
			if shared && nb == mb.Cfg.NLayer {
				t.Fatalf("both models fit a shared 1G card whole (%d+%d blocks): the gate cannot see the pool", na, nb)
			}
			if _, err := sa.MoveBlocks(0, ma.Cfg.NLayer, nn.CPU); err != nil || sa.GPULayers() != 0 {
				t.Fatalf("the first model kept %d blocks: %v", sa.GPULayers(), err)
			}
			if _, err := sb.PlaceBlocks(0, mb.Cfg.NLayer); err != nil {
				t.Fatal(err)
			}
			grew := sb.GPULayers() > nb
			t.Logf("shared=%v: first model %d blocks, second %d, then %d once the first went home (%s)", shared, na, nb, sb.GPULayers(), gb.Err())
			if shared && !grew {
				t.Fatalf("the second model took no room the first gave back (%d blocks before and after)", nb)
			}
		})
	}
}

// TestAStagedBlockWaitsForItsCommit: a block staged on a card for a move
// (PrepareMove) is not the session's there until the move commits. Every
// block moved to the second card and the projection named on the first, the
// blocks are prepared back onto the first while the sequence decodes on: its
// tokens run the projection alone on the first card, and take no page for a
// staged block there nor check one, so the first card holds no more of the
// sequence's history (Stats.KVBytes) until the commit copies it. Every block
// is staged, every token runs the projection on the first card, and the
// logits are an unmoved control's, teacher-forced, bit for bit between two
// cards running the same kernels and inside the band between two backends.
//
// VIOLATION SIGNATURE. Count a staged block as one the session runs
// (heldLayers without stagedFor) and the token after the staging takes the
// sequence's pages for every staged block on the first card. Its
// intermittent form was a step refused between taking its pages and checking
// them, a staging landing between: "paged attention: block 0: sequence {2 0}
// holds 0 page(s) and writes position 19".
func TestAStagedBlockWaitsForItsCommit(t *testing.T) {
	m, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	a, b := moveDevices(t)
	g, err := openGPU(t, gpu.WithDevices(a+","+b), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, a+","+b, err)
	}
	defer g.Close()
	distinctCards(t, g)
	ia := -1
	for d, c := range g.Hardware() {
		if c.Name == a {
			ia = d
		}
	}
	if ia < 0 {
		t.Fatalf("no card is named %s", a)
	}
	n := m.Cfg.NLayer
	const ntok, away, stage, commit = 10, 2, 4, 7
	prompt := m.Vocab.Encode("The capital of France is a city that", true)
	run := func(ids []int32, move bool) ([]int32, [][]float32) {
		st := testInstance(t, m, len(prompt)+ntok+1, WithPlacement(Placement{Rest: &Place{On: a}, Head: &Place{On: a}, Strict: true}))
		defer st.Close()
		if err := st.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		headOn(t, st, a)
		lg, err := st.Prefill(prompt)
		if err != nil {
			t.Fatal(err)
		}
		var out []int32
		var all [][]float32
		var pm *PendingMove
		for i := range ntok {
			all = append(all, append([]float32(nil), lg...))
			next := Greedy(lg)
			if ids != nil {
				next = ids[i]
			}
			out = append(out, next)
			staged := move && pm != nil
			switch {
			case move && i == away:
				if _, err := st.MoveBlocks(0, n, b); err != nil || st.placedOn(b) == nil || len(st.placedOn(b)) != n {
					t.Fatalf("blocks 0..%d to %s: %v (%s)", n-1, b, err, g.Err())
				}
				headOn(t, st, a)
			case move && i == stage:
				if pm, err = st.PrepareMove(0, n, a); err != nil {
					t.Fatalf("blocks 0..%d back to %s: %v", n-1, a, err)
				}
				<-pm.done
				for j, ok := range pm.staged {
					if !ok {
						t.Fatalf("block %d was not staged on %s: %s", pm.blocks[j], a, g.Err())
					}
				}
				if len(pm.staged) != n {
					t.Fatalf("%d of %d blocks to stage", len(pm.staged), n)
				}
				staged = true
			case move && i == commit:
				mv, err := pm.Commit()
				if err != nil || len(mv.Moved) != n || mv.Staged != n {
					t.Fatalf("the move back to %s: %d moved, %d staged: %v (%s)", a, len(mv.Moved), mv.Staged, err, g.Err())
				}
				pm, staged = nil, false
				if kv := g.DevStats()[ia].KVBytes; kv == 0 {
					t.Fatalf("the move back to %s copied no history there", a)
				}
			}
			before := g.DevStats()[ia]
			if lg, err = st.Forward(next); err != nil {
				t.Fatalf("token %d: %v", i, err)
			}
			after := g.DevStats()[ia]
			if ran := after.Heads - before.Heads; ran != 1 {
				t.Fatalf("token %d: %s ran the projection %d time(s)", i, a, ran)
			}
			if staged && after.KVBytes != before.KVBytes {
				t.Fatalf("token %d: %s holds %d bytes of history beside blocks staged for the sequence, %d before the token: a staged block took its pages",
					i, a, after.KVBytes, before.KVBytes)
			}
			if staged {
				t.Logf("token %d: %d staged blocks on %s, which holds %d bytes of history", i, n, a, after.KVBytes)
			}
		}
		return out, all
	}
	ctl, want := run(nil, false)
	_, got := run(ctl, true)
	same := strings.SplitN(a, ":", 2)[0] == strings.SplitN(b, ":", 2)[0]
	var band float64
	for i := range want {
		var worst float64
		for j, v := range want[i] {
			worst = max(worst, math.Abs(float64(v-got[i][j])))
		}
		switch {
		case math.IsNaN(worst):
			t.Fatalf("token %d: a non-finite logit", i)
		case same && worst != 0, worst > 2.5:
			t.Fatalf("token %d: the moved logits are %g from the control's", i, worst)
		}
		band = max(band, worst)
	}
	t.Logf("largest logit difference from the control: %g", band)
}
