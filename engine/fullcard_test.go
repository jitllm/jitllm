package engine

import (
	"context"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// TestAFullCardStillAnswers asks a model on a card with no room left for its
// history for a greedy answer, as the server asks: its prompt through the
// prefix cache (PrefillCached, its pages named and shared), each token after
// it stepped alone (Forward), through StepRuns or through StepJoint. The card
// is squeezed before the prompt: every block placed with room, then the budget
// lowered to what the card holds once its pools give their free pages back and
// its rows' walks their room (Stats.OptionalBytes), which goes before any block
// moves, as memory another program takes after the load. Nothing pages out for
// it. The answer is the CPU's token for token, past a near tie (RULE 11c), and
// every arm asserts the path that made the room.
//
// squeezed: a short prompt. The pages placement left for a first prompt chunk
// are the pools' floor and stay: the prompt and the copy of its last page,
// which the prefix cache shares, take them.
//
// taken: a prompt past one chunk takes every page the floor kept. Its last
// page is the prefix cache's, so the first token past it needs a page to copy
// that one into, and the earlier pages are shared too: no page sent home
// frees an id. A block moves to the CPU, or a block's weights stream, to make
// the room.
//
// The violation is the code before: the squeezed pools kept one page a session,
// a copy of a shared page found no page, and the request failed.
func TestAFullCardStillAnswers(t *testing.T) {
	const n, maxSeq = 12, 4096
	path := jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf"))
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	short := m.Vocab.Encode("The capital of France is Paris. The capital of Italy is", true)
	long := m.Vocab.Encode(strings.Repeat("The quick brown fox jumps over the lazy dog by the river bank. ", 64), true)[:700]

	cpuAnswer := func(prompt []int32) ([]int32, []float32) {
		in := testInstance(t, m, maxSeq)
		defer in.Close()
		ids, margins, err := answerInSession(in, prompt, n, "alone", nil)
		if err != nil {
			t.Fatal(err)
		}
		return ids, margins
	}
	wantShort, marginShort := cpuAnswer(short)
	wantLong, marginLong := cpuAnswer(long)

	spec := testdevices.One("cuda:0")
	for _, way := range []string{"alone", "stepped", "joint"} {
		for _, arm := range []string{"squeezed", "taken"} {
			t.Run(arm+"/"+way, func(t *testing.T) {
				g, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff))
				if err != nil || g == nil {
					noDevice(t, spec, err)
				}
				defer g.Close()
				in := testInstance(t, m, maxSeq)
				defer in.Close()
				if err := in.SetDevice(g); err != nil {
					t.Fatal(err)
				}
				if in.devCount() != m.Cfg.NLayer {
					t.Fatalf("%d of %d blocks on a card with room: %s", in.devCount(), m.Cfg.NLayer, g.Err())
				}
				var before gpu.Stats
				room := 0
				// Lowered to a byte under what the card holds, less its rows'
				// walks, and the slack a buffer rounds into, the walks and the
				// pools' free pages go; lowered again to what it then holds,
				// nothing pages out and nothing grows.
				squeeze := func() {
					st := g.Stats()
					if _, err := g.SetBudget(st.BudgetUsed - st.OptionalBytes + st.Slack - 1); err != nil {
						t.Fatal(err)
					}
					shrunk := g.Stats()
					if _, err := g.SetBudget(shrunk.BudgetUsed - shrunk.OptionalBytes + shrunk.Slack); err != nil {
						t.Fatal(err)
					}
					before = g.Stats()
					room, _ = g.KVRoom()
					t.Logf("%d of %d blocks on the card, %d page-out(s), room for %d positions once the budget went from %d bytes (%d the rows' walks) to %d",
						in.devCount(), m.Cfg.NLayer, before.PageOuts-st.PageOuts, room, st.BudgetUsed, st.OptionalBytes, shrunk.BudgetUsed-shrunk.OptionalBytes+shrunk.Slack)
				}
				prompt, want, margins := short, wantShort, marginShort
				if arm == "taken" {
					prompt, want, margins = long, wantLong, marginLong
				}
				got, _, err := answerInSession(in, prompt, n, way, squeeze)
				checkAnswer(t, g, in, got, want, margins, err)
				after := g.Stats()
				switch {
				case before.PageOuts != 0:
					t.Fatalf("the squeeze paged %d block(s) out: the arm is not the card it states", before.PageOuts)
				case before.OptionalBytes != 0:
					t.Fatalf("the squeeze left the rows' walks %d bytes, room the card gives before a block moves", before.OptionalBytes)
				case arm == "squeezed" && room < nn.MaxDevicePrefillChunk:
					t.Fatalf("the squeezed card kept room for %d positions, under a prompt chunk's %d", room, nn.MaxDevicePrefillChunk)
				case arm == "taken" && in.Relocations()+in.Spills() == 0 && after.PageOuts == before.PageOuts && after.KVEvictions == before.KVEvictions:
					t.Fatal("the card made room for the token past the prompt without moving a block, streaming one or sending a page home")
				}
			})
		}
	}
}

// TestAFullCardSeatsASession asks a hybrid model for a greedy answer from a
// session that first binds once the card is squeezed as TestAFullCardStillAnswers
// squeezes it, after the instance's own session has taken the slot placement
// charged: its recurrent state needs a seat the card has no room for, and
// no page sent home makes one. Blocks move to the CPU, each session's history
// with them (roomFor), and the answer is the CPU's. The violation is the code
// before: a session's first run (Session.Run) bound it without roomFor, and
// the request failed naming no setting.
func TestAFullCardSeatsASession(t *testing.T) {
	const n, maxSeq = 12, 4096
	m, err := model.Open(jlmOf(t, testmodels.Path("qwen35/Qwen3.5-0.8B-Q4_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	prompt := m.Vocab.Encode("The capital of France is Paris. The capital of Italy is", true)
	cpu := testInstance(t, m, maxSeq)
	want, margins, err := answerInSession(cpu, prompt, n, "alone", nil)
	cpu.Close()
	if err != nil {
		t.Fatal(err)
	}
	spec := testdevices.One("cuda:0")
	for _, way := range []string{"alone", "stepped", "joint"} {
		t.Run(way, func(t *testing.T) {
			g, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff))
			if err != nil || g == nil {
				noDevice(t, spec, err)
			}
			defer g.Close()
			in := testInstance(t, m, maxSeq)
			defer in.Close()
			if err := in.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			if in.devCount() != m.Cfg.NLayer {
				t.Fatalf("%d of %d blocks on a card with room: %s", in.devCount(), m.Cfg.NLayer, g.Err())
			}
			// The pools' slot placement charged is the first state's to take:
			// the instance's own session takes it here, so the session asked
			// below needs a seat of its own.
			if _, err := in.Prefill(prompt[:1]); err != nil {
				t.Fatal(err)
			}
			var before gpu.Stats
			squeeze := func() {
				st := g.Stats()
				if _, err := g.SetBudget(st.BudgetUsed - st.OptionalBytes + st.Slack - 1); err != nil {
					t.Fatal(err)
				}
				shrunk := g.Stats()
				if _, err := g.SetBudget(shrunk.BudgetUsed - shrunk.OptionalBytes + shrunk.Slack); err != nil {
					t.Fatal(err)
				}
				before = g.Stats()
			}
			got, _, err := answerInSession(in, prompt, n, way, squeeze)
			checkAnswer(t, g, in, got, want, margins, err)
			switch {
			case before.PageOuts != 0:
				t.Fatalf("the squeeze paged %d block(s) out: the arm is not the card it states", before.PageOuts)
			case before.OptionalBytes != 0:
				t.Fatalf("the squeeze left the rows' walks %d bytes, room the card gives before a block moves", before.OptionalBytes)
			case in.Relocations()+in.Spills() == 0:
				t.Fatal("the session was seated without a block moving off the card: the squeeze left it room")
			}
		})
	}
}

// checkAnswer holds got to the CPU's want, token for token up to the first
// where the CPU's top two logits are nearer than the device's reduction order
// moves them (RULE 11c).
func checkAnswer(t *testing.T, g *gpu.GPU, in *Instance, got, want []int32, margins []float32, err error) {
	t.Helper()
	st := g.Stats()
	t.Logf("relocated %d, spilled %d, %d block(s) on the card, %d page(s) sent home, %d page-out(s), %d copied shared page(s), evacuations %+v",
		in.Relocations(), in.Spills(), in.devCount(), st.KVEvictions, st.PageOuts, st.KVPagesCopied, in.Evacuations())
	if err != nil {
		t.Fatalf("the request failed: %v", err)
	}
	for i := range want {
		if got[i] == want[i] {
			continue
		}
		if margins[i] < 1 {
			t.Logf("token %d is %d where the CPU's is %d, whose top two logits are %.3f apart: compared to there", i, got[i], want[i], margins[i])
			return
		}
		t.Fatalf("token %d is %d where the CPU's is %d, %.3f clear of its second (%v against %v)", i, got[i], want[i], margins[i], got, want)
	}
}

// answerInSession is n greedy tokens after prompt, and the margin of each over
// its second, from a session of a pool serving in whose prompt goes through a
// prefix cache it shares: the prompt alone (PrefillCached), then each token
// stepped as way says -- alone (Forward), StepRuns or StepJoint. squeeze runs
// before the prompt.
func answerInSession(in *Instance, prompt []int32, n int, way string, squeeze func()) ([]int32, []float32, error) {
	pool := NewPool()
	if err := pool.Serve(in, 0); err != nil {
		return nil, nil, err
	}
	defer pool.Unserve(in)
	s, err := pool.NewSession(len(prompt) + n + 1)
	if err != nil {
		return nil, nil, err
	}
	defer s.Close()
	ctx := context.Background()
	if squeeze != nil {
		squeeze()
	}
	var lg []float32
	if err := s.Run(ctx, PhasePrefill, func(in *Instance) error {
		if err := in.SetCacheKey("a-full-card"); err != nil {
			return err
		}
		if err := in.ShareKV(NewSharedStore()); err != nil {
			return err
		}
		var err error
		lg, err = in.PrefillCached(prompt)
		return err
	}); err != nil {
		return nil, nil, err
	}
	var ids []int32
	var margins []float32
	for range n {
		tok := argmaxID(lg)
		second := float32(-1e30)
		for j, v := range lg {
			if int32(j) != tok {
				second = max(second, v)
			}
		}
		ids = append(ids, tok)
		margins = append(margins, lg[tok]-second)
		if way == "alone" {
			err = s.Run(ctx, PhaseGenerate, func(in *Instance) error {
				var err error
				lg, err = in.Forward(tok)
				return err
			})
		} else {
			err = stepOne(ctx, s, tok, way == "joint", &lg)
		}
		if err != nil {
			return ids, margins, err
		}
	}
	return ids, margins, nil
}

// stepOne steps session s's token through StepRuns, or StepJoint where joint
// says, its logits in lg.
func stepOne(ctx context.Context, s *Session, tok int32, joint bool, lg *[]float32) error {
	if err := s.Acquire(ctx, PhaseGenerate); err != nil {
		return err
	}
	defer s.Release()
	runs := []Run{{Session: s, Tokens: []int32{tok}, Logits: true}}
	var out [][]float32
	var err error
	if joint {
		out, err = StepJoint(runs, nil)
	} else {
		out, err = StepRuns(runs)
	}
	if err != nil {
		return err
	}
	*lg = append([]float32(nil), out[0]...)
	return nil
}
