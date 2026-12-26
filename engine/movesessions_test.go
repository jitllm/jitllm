package engine

import (
	"context"
	"testing"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestACardToCardMoveCarriesEverySession moves every block of an instance
// three sessions lease from one card of a tier to another, mid-reply, and
// holds the move to the KV rule: a position's history is in one place per
// device, and a move between two cards takes every session's there card to
// card. The gate reads what the move reports of each session's history --
// mv.Carried against mv.Homed and mv.HostBytes -- so a session whose pages
// went home to host memory and up again fails it however fast the moving
// session's own copy was.
//
// Each session then decodes the tokens it decodes with no move at all, so a
// carry that lost or crossed a history fails too (RULE 10: diff the token
// ids). The host arm (WithDirectMoves(false)) is the violation: it is the
// path that brings every session's history home, and the gate fails if it
// reports none.
//
// The prepared arm is PrepareMove, every session stepping on the source
// while the target prepares, then Commit: the commit is where each
// session's history crosses, so a session that stepped between the two is
// carried like any other and none is left reading the block on the source.
func TestACardToCardMoveCarriesEverySession(t *testing.T) {
	a, b := moveDevices(t)
	g, err := openGPU(t, gpu.WithDevices(a+","+b), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, a+","+b, err)
	}
	defer g.Close()
	distinctCards(t, g)
	m, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	prompts := [][]int32{
		m.Vocab.Encode("The capital of France is a city that", true),
		m.Vocab.Encode("Once upon a time, in a village by the sea, there lived", true),
		m.Vocab.Encode("Water boils at a temperature that", true),
	}
	const seq, before, after = 128, 4, 6

	// run decodes every session `before` tokens, moves every placed block
	// from a to b when move is set, and decodes `after` more. It gives each
	// session's tokens and what the move reported. prepared prepares the
	// move, steps every session on the source, and commits after.
	run := func(t *testing.T, move, prepared bool, opts ...Option) ([][]int32, BlockMove) {
		ctx := context.Background()
		instOpts := append([]Option{WithPlacement(Placement{Rest: &Place{On: a}, Head: &Place{On: a}})}, opts...)
		in := testInstance(t, m, seq, instOpts...)
		defer in.Close()
		if err := in.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		placed := in.placedOn(a)
		if len(placed) != m.Cfg.NLayer {
			t.Skipf("%s took %d of %d blocks: %s", a, len(placed), m.Cfg.NLayer, g.Err())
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
		sess := make([]*Session, len(prompts))
		last := make([][]float32, len(prompts))
		for i, p := range prompts {
			s, err := pool.NewSession(seq)
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			sess[i] = s
			if err := s.Run(ctx, PhasePrefill, func(in *Instance) error {
				lg, err := in.Prefill(p)
				last[i] = lg
				return err
			}); err != nil {
				t.Fatal(err)
			}
		}
		out := make([][]int32, len(prompts))
		taken := 0
		step := func() {
			t.Helper()
			taken++
			for i, s := range sess {
				tok := Greedy(last[i])
				out[i] = append(out[i], tok)
				if err := s.Run(ctx, PhaseGenerate, func(in *Instance) error {
					lg, err := in.Forward(tok)
					last[i] = lg
					return err
				}); err != nil {
					t.Fatal(err)
				}
			}
		}
		for range before {
			step()
		}
		var mv BlockMove
		if move {
			lo, hi := placed[0], placed[len(placed)-1]+1
			var merr error
			if prepared {
				var pm *PendingMove
				if perr := in.Place(func(in *Instance) { pm, merr = in.PrepareMove(lo, hi, b) }); perr != nil {
					t.Fatal(perr)
				}
				if merr != nil {
					t.Fatalf("preparing a move of blocks %d..%d to %s: %v", lo, hi-1, b, merr)
				}
				// Every session steps on the source while the target
				// prepares: the commit carries what they wrote.
				step()
				step()
				if perr := in.Place(func(in *Instance) { mv, merr = pm.Commit() }); perr != nil {
					t.Fatal(perr)
				}
			} else if perr := in.Place(func(in *Instance) { mv, merr = in.MoveBlocks(lo, hi, b) }); perr != nil {
				t.Fatal(perr)
			}
			if merr != nil {
				t.Fatalf("moving blocks %d..%d to %s: %v", lo, hi-1, b, merr)
			}
			if len(mv.Moved) == 0 {
				t.Fatalf("the move took no block to %s (declined %v)", b, mv.Declined)
			}
			for _, li := range mv.Moved {
				if at, _ := in.DeviceOf(li); at != gpu.DeviceName(b) {
					t.Fatalf("block %d is on %q after a move to %s", li, at, b)
				}
			}
			for _, s := range sess {
				if err := in.Settle(s); err != nil {
					t.Fatalf("settling a session after the move: %v", err)
				}
			}
		}
		// Every arm decodes the same tokens, whether or not two of them ran
		// while a move prepared.
		for taken < before+after {
			step()
		}
		return out, mv
	}

	ctl, _ := run(t, false, false)
	for _, arm := range []struct {
		name     string
		prepared bool
	}{{"at once", false}, {"prepared", true}} {
		moved, mv := run(t, true, arm.prepared)
		t.Logf("%s: %d block(s) by %q, %d bytes copied; %d session histories carried, %d homed over %d host bytes, pause %v",
			arm.name, len(mv.Moved), mv.Path, mv.Copied, mv.Carried, mv.Homed, mv.HostBytes, mv.Pause)
		for i := range ctl {
			if !equalIDs(ctl[i], moved[i]) {
				t.Errorf("%s: session %d decoded %v across the move, %v with none", arm.name, i, moved[i], ctl[i])
			}
		}
		// The moving session is the instance's own, which holds no history:
		// the three sessions' are the ones the move carries, each block's.
		if want := len(prompts) * len(mv.Moved); mv.Carried != want || mv.Homed != 0 || mv.HostBytes != 0 {
			t.Errorf("%s: a move between %s and %s carried %d of %d session histories card to card and brought %d home over %d host bytes",
				arm.name, a, b, mv.Carried, want, mv.Homed, mv.HostBytes)
		}
		if mv.Path == device.CPU {
			t.Errorf("%s: the histories travelled by %q", arm.name, mv.Path)
		}
	}

	// The violation: the host path, which is what the gate must be able to
	// see. It brings every session's history home.
	hostOut, hmv := run(t, true, false, WithDirectMoves(false))
	t.Logf("host arm: %d session histories carried, %d homed over %d host bytes, %d bytes copied, path %q, pause %v",
		hmv.Carried, hmv.Homed, hmv.HostBytes, hmv.Copied, hmv.Path, hmv.Pause)
	if hmv.Homed == 0 || hmv.HostBytes == 0 {
		t.Errorf("the host arm homed %d session histories over %d bytes: the gate cannot see a host round trip",
			hmv.Homed, hmv.HostBytes)
	}
	for i := range ctl {
		if !equalIDs(ctl[i], hostOut[i]) {
			t.Errorf("session %d decoded %v across the host arm's move, %v with none", i, hostOut[i], ctl[i])
		}
	}
}
