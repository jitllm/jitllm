package engine

import (
	"context"
	"math"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// TestACallersMovesKeepTheOwnSessionWhereItsHistoryIs moves an instance's
// top two blocks to the CPU in one placement call (Place) while a session
// decodes on the card, then moves them back in another. The first move's
// settle leaves the instance's own session bound and away (bindOwn), so the
// second moves its block for a session that keeps where its history is in
// held, not in the instance's routes. A held the move did not update says
// the card; the decoding session's settle lets the card's copy go, and
// every placement call after reports that history would not come home --
// the memory policy's promotions stopped there (server
// TestTheMemoryWatchFollowsAFreedCard). The session's logits are held to a
// control's that never moved, teacher-forced on its tokens.
//
// VIOLATION SIGNATURE: without heldFollows in moveOffCards the call that
// moves the blocks back fails "block N's history would not come to the
// CPU: a session's history would not leave its device".
func TestACallersMovesKeepTheOwnSessionWhereItsHistoryIs(t *testing.T) {
	dev := stepDevices()[0]
	g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, dev, err)
	}
	defer g.Close()
	m, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	nl := m.Cfg.NLayer
	const ntok, moveAt, backAt = 10, 3, 5
	prompt := m.Vocab.Encode("The capital of France is a city that", true)
	seq := len(prompt) + ntok + 1
	ctx := context.Background()

	run := func(ids []int32, move bool) ([]int32, [][]float32) {
		in := testInstance(t, m, seq, WithPlacement(Placement{Rest: &Place{On: dev}, Head: &Place{On: dev}}))
		defer in.Close()
		if err := in.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		if n := len(in.placedOn(dev)); n != nl {
			t.Skipf("%s took %d of %d blocks: %s", dev, n, nl, g.Err())
		}
		pool := NewPool()
		if err := pool.Serve(in, 0); err != nil {
			t.Fatal(err)
		}
		defer func() {
			if err := pool.Unserve(in); err != nil {
				t.Error(err)
			}
		}()
		s, err := pool.NewSession(seq)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		var logits []float32
		if err := s.Run(ctx, PhasePrefill, func(in *Instance) error {
			logits, err = in.Prefill(prompt)
			return err
		}); err != nil {
			t.Fatal(err)
		}
		var out []int32
		var lg [][]float32
		for i := range ntok {
			lg = append(lg, append([]float32(nil), logits...))
			next := Greedy(logits)
			if ids != nil {
				next = ids[i]
			}
			out = append(out, next)
			if move && i == moveAt {
				var e1, e2 error
				if err := in.Place(func(in *Instance) {
					_, e1 = in.MoveBlocks(nl-1, nl, nn.CPU)
					_, e2 = in.MoveBlocks(nl-2, nl-1, nn.CPU)
				}); err != nil || e1 != nil || e2 != nil {
					t.Fatalf("moving blocks %d and %d to the CPU: %v; %v; %v", nl-1, nl-2, err, e1, e2)
				}
				if n := len(in.placedOn(dev)); n != nl-2 {
					t.Fatalf("%d blocks on %s after moving two of %d off", n, dev, nl)
				}
			}
			if move && i == backAt {
				var e error
				if err := in.Place(func(in *Instance) { _, e = in.MoveBlocks(nl-2, nl, dev) }); err != nil || e != nil {
					t.Fatalf("moving blocks %d..%d back to %s: %v; %v", nl-2, nl-1, dev, err, e)
				}
				if n := len(in.placedOn(dev)); n != nl {
					t.Fatalf("%d of %d blocks on %s after moving them back", n, nl, dev)
				}
			}
			if err := s.Run(ctx, PhaseGenerate, func(in *Instance) error {
				logits, err = in.Forward(next)
				return err
			}); err != nil {
				t.Fatalf("token %d: %v", i, err)
			}
		}
		return out, lg
	}

	ctl, ctlLogits := run(nil, false)
	_, movedLogits := run(ctl, true)
	var band float64
	for i := range ctlLogits {
		var worst float64
		for j, v := range ctlLogits[i] {
			worst = max(worst, math.Abs(float64(v-movedLogits[i][j])))
		}
		switch {
		case math.IsNaN(worst):
			t.Fatalf("token %d: a non-finite logit", i)
		case i <= moveAt && worst != 0:
			t.Fatalf("token %d is before any move and its logits differ by %g", i, worst)
		case worst > 2.5:
			t.Fatalf("token %d: the moved logits are %g from the control's, outside the band", i, worst)
		}
		band = max(band, worst)
	}
	t.Logf("largest logit difference after the moves: %g", band)
}
