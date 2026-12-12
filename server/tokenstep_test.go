package server

import (
	"context"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine"
)

// TestARowsTokenStaysWhereItIsDrawn is the serving path's per-token overhead
// against in-process decode, counted rather than timed: a row of the step
// loop decoding alone whose sampler is the only reader of its logits takes
// each next token from its step (engine.Run.Argmax, engine.Run.Draw), as
// jitllm run's ForwardGreedy and ForwardSample do, so on a card holding the
// head no row of logits comes home a token. Greedy and a seeded top-k draw,
// on the host and on a card. The tokens match the same request with
// logprobs, which reads every row back and draws on the host: that arm is
// the violation, and both counts -- the loop's token-only steps and the
// card's read bytes -- must see it.
func TestARowsTokenStaysWhereItIsDrawn(t *testing.T) {
	for _, dev := range []string{CPUGateID, "gpu:0"} {
		t.Run(dev, func(t *testing.T) { rowsTokenStays(t, dev) })
	}
}

func rowsTokenStays(t *testing.T, dev string) {
	path := modelPath(t, deviceModel)
	e := New(admitConfig(Config{ModelDir: filepath.Dir(path), Version: "test", DefaultMaxSeq: 256}))
	defer e.Close()
	lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: []string{dev}})
	if err != nil {
		if dev == CPUGateID {
			t.Fatal(err)
		}
		t.Skipf("NO DEVICE: %v -- this gate proved nothing", err)
	}
	if lm.loop == nil {
		t.Fatal("the model serves no step loop")
	}
	card := lm.gpu
	if dev != CPUGateID && (card == nil || !lm.inst.HeadOnDevice()) {
		t.Skip("CARD TOO SMALL: the head is not on the device -- this gate proved nothing")
	}
	vocab := uint64(lm.m.Cfg.NVocab)
	reads := func() uint64 {
		if card == nil {
			return 0
		}
		_, b := card.Counters().HostReads()
		return b
	}
	const n = 24
	gen := func(sm engine.Sampler, logprobs bool) (ids []int32, tokenSteps int64, read uint64) {
		t.Helper()
		s0, b0 := lm.loop.stats.tokenSteps.Load(), reads()
		o := GenerateOptions{ModelID: "m", Prompt: Prompt{Kind: PromptText, Text: "Once upon a time"}, MaxTokens: n,
			IgnoreEOS: true, Sampling: &sm, Logprobs: logprobs}
		var batched bool
		err := e.Generate(context.Background(), o, func(ev Event) error {
			switch {
			case ev.Kind == EventStarted:
				batched = ev.Started.Batched
			case ev.Kind == EventToken && ev.Token.ID >= 0:
				ids = append(ids, ev.Token.ID)
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		if !batched || len(ids) != n {
			t.Fatalf("a row of the step loop %v, %d tokens: want one, of %d", batched, len(ids), n)
		}
		return ids, lm.loop.stats.tokenSteps.Load() - s0, reads() - b0
	}
	for _, c := range []struct {
		name string
		sm   engine.Sampler
	}{{"greedy", engine.Sampler{}}, {"draw", engine.Sampler{Temp: 0.8, TopK: 20, TopP: 0.95, Seed: 11}}} {
		t.Run(c.name, func(t *testing.T) {
			ids, steps, read := gen(c.sm, false)
			want, back, wantRead := gen(c.sm, true)
			if !slices.Equal(ids, want) {
				t.Fatalf("token-only %v\nfrom logits %v", ids, want)
			}
			// The last token is kept, not run; the first comes from the prompt.
			if steps < n-2 || back != 0 {
				t.Fatalf("%d of %d tokens left by their step, and %d where the reply reads its logits", steps, n-2, back)
			}
			if card == nil {
				return
			}
			// One row comes home where the prompt ends; the rows after it are
			// the tokens'.
			if read >= 2*4*vocab || wantRead < (n-2)*4*vocab {
				t.Fatalf("the card read %d bytes back token-only and %d with logprobs, a row of logits is %d",
					read, wantRead, 4*vocab)
			}
		})
	}
}
