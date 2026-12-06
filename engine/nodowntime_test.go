package engine

import (
	"math"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// TestRelocationHasNoDowntime holds a move to the shape of weights are
// pages: relocation copies pages while the block keeps running at the
// source and switches at a step boundary. A session decodes through a move
// of every block, card to CPU, CPU to card and card to card, prepared
// (PrepareMove) and committed at the first token the target is ready,
// teacher-forced on an unmoved control's tokens. It asserts tokens ran at the
// source while the pages were in flight (BlockMove.Beside), every block was
// prepared ahead, the source formed nothing for the move and neither did a
// target that keeps the blocks' code (nn.CodeKeeper; the CPU device does), the
// logits are the control's bit for bit up to the commit and after it where
// both ends run the same kernels, and the ids are the control's -- across
// the CPU and a card inside the reduction-order band (RULE 11c), an id
// differing only where the band covers the control's top-two margin.
func TestRelocationHasNoDowntime(t *testing.T) {
	a, b := moveDevices(t)
	ran := 0
	for _, name := range []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "qwen35/Qwen3.5-0.8B-Q4_K_M.gguf"} {
		t.Run(name, func(t *testing.T) {
			path, ok := existingModel(testmodels.Path(name))
			if !ok {
				testmodels.Missing(t, "MODEL MISSING: %s", name)
			}
			path = jlmOf(t, path)
			for _, pair := range []struct{ name, from, to string }{
				{"card-cpu", a, nn.CPU}, {"cpu-card", nn.CPU, a}, {"card-card", a, b},
			} {
				t.Run(pair.name, func(t *testing.T) {
					noDowntime(t, path, a, b, pair.from, pair.to)
					ran++
				})
			}
		})
	}
	if ran == 0 {
		testmodels.Missing(t, "no pair ran")
	}
}

// devName is the name Account and DeviceOf know device d by.
func devName(d string) string {
	if onCPU(d) {
		return nn.CPU
	}
	return nn.DeviceName(d)
}

func noDowntime(t *testing.T, path, a, b, from, to string) {
	g, err := openGPU(t, gpu.WithDevices(a+","+b), gpu.WithDeviceTune(gpu.TuneOff))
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
	prompt := m.Vocab.Encode("The river rose every spring until the bridges were islands, and the clerk counted", true)
	const ntok, moveAt = 40, 6
	place := Placement{Rest: &Place{On: from}, Strict: true}
	if !onCPU(from) {
		place.Head = &Place{On: from}
	}
	src, dst := devName(from), devName(to)

	type result struct {
		lg     [][]float32
		mv     BlockMove
		at     int
		asks   [2]int64
		keeps  bool
		formed [2]int64
	}
	run := func(ids []int32, move bool) result {
		var r result
		st := testInstance(t, m, len(prompt)+ntok+1, WithPlacement(place))
		defer st.Close()
		if err := st.SetDevice(g); err != nil {
			t.Fatalf("%v (%s)", err, g.Err())
		}
		on := func(d string) {
			t.Helper()
			for li := range n {
				if at, card := st.DeviceOf(li); card == onCPU(d) || card && at != devName(d) {
					t.Fatalf("block %d is on %q, wanted on %s (%s)", li, at, d, g.Err())
				}
			}
		}
		on(from)
		logits, err := st.Prefill(prompt)
		if err != nil {
			t.Fatal(err)
		}
		var pm *PendingMove
		for i := range ntok {
			r.lg = append(r.lg, append([]float32(nil), logits...))
			next := Greedy(logits)
			if ids != nil {
				next = ids[i]
			}
			if move && i == moveAt {
				r.asks = [2]int64{st.Account(src).Asks, st.Account(dst).Asks}
				r.keeps = keepsEvery(st, to, n)
				if pm, err = st.PrepareMove(0, n, to); err != nil {
					t.Fatalf("%s -> %s: %v", from, to, err)
				}
			}
			if pm != nil && (pm.Ready() || i == ntok-8) {
				rows := st.PrefillRows()
				if r.mv, err = pm.Commit(); err != nil {
					t.Fatalf("%s -> %s: %v (%s)", from, to, err, g.Err())
				}
				pm, r.at = nil, i
				if got := st.PrefillRows() - rows; got != 0 {
					t.Fatalf("the move computed %d prompt rows again", got)
				}
				on(to)
			}
			if logits, err = st.Forward(next); err != nil {
				t.Fatal(err)
			}
		}
		if move {
			r.formed = [2]int64{st.Account(src).Asks - r.asks[0], st.Account(dst).Asks - r.asks[1]}
		}
		return r
	}

	ctl := run(nil, false)
	var ids []int32
	for _, l := range ctl.lg {
		ids = append(ids, Greedy(l))
	}
	got := run(ids, true)
	mv := got.mv
	t.Logf("%s -> %s: %d blocks, %d staged in %v beside %d tokens, pause %v, KV %d B, path %q, head %v; "+
		"the move asked %s for %d forms and %s for %d (the target keeps every block's code: %v)",
		from, to, len(mv.Moved), mv.Staged, mv.Prepare, mv.Beside, mv.Pause, mv.KVBytes, mv.Path, mv.Head,
		src, got.formed[0], dst, got.formed[1], got.keeps)
	switch {
	case len(mv.Moved) != n || len(mv.Declined) != 0:
		t.Fatalf("%d of %d blocks moved, %v declined", len(mv.Moved), n, mv.Declined)
	case mv.Staged != n:
		t.Fatalf("%d of %d blocks had their pages copied ahead of the commit", mv.Staged, n)
	case mv.Beside == 0:
		t.Fatalf("no token ran at the source while the pages were in flight: the move waited on its copy")
	case got.formed[0] != 0:
		t.Fatalf("the move asked the source %s for %d forms", src, got.formed[0])
	case got.keeps && got.formed[1] != 0:
		t.Fatalf("the move asked %s, which keeps every block's code, for %d forms", dst, got.formed[1])
	case onCPU(to) && !got.keeps:
		t.Fatalf("the CPU device keeps no code of the blocks it is sent")
	}
	same := !onCPU(from) && !onCPU(to) && strings.SplitN(from, ":", 2)[0] == strings.SplitN(to, ":", 2)[0]
	var band float64
	flips := 0
	for i := range ctl.lg {
		var worst float64
		for j, v := range ctl.lg[i] {
			worst = max(worst, math.Abs(float64(v-got.lg[i][j])))
		}
		if math.IsNaN(worst) {
			t.Fatalf("token %d: a non-finite logit", i)
		}
		band = max(band, worst)
		switch {
		case i <= got.at && worst != 0:
			t.Fatalf("token %d ran at the source and its logits differ from the control's by %g", i, worst)
		case same && worst != 0:
			t.Fatalf("token %d: two devices running the same kernels differ by %g after the move", i, worst)
		case worst > 2.5:
			t.Fatalf("token %d: the moved logits are %g from the control's, outside the band", i, worst)
		}
		if id := Greedy(got.lg[i]); id != ids[i] {
			if margin := topTwoMargin(ctl.lg[i]); float64(margin) > 2*worst {
				t.Fatalf("token %d: id %d against the control's %d, a margin of %g the band (%g) does not cover", i, id, ids[i], margin, worst)
			}
			flips++
		}
	}
	t.Logf("%d tokens, committed at %d; largest logit difference %g, %d ids inside the band's margin", ntok, got.at, band, flips)
}

// keepsEvery says the device named to keeps every block's code (nn.CodeKeeper):
// the CPU device's execution, or the card view.
func keepsEvery(st *Instance, to string, n int) bool {
	var d any = st.ld
	if onCPU(to) {
		d = st.places[routeLanes]
	}
	k, ok := d.(nn.CodeKeeper)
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
