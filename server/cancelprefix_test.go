package server

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/nn"
)

// cancelPrefixText is a long prompt of varied sentences, so its tokens do not
// repeat in a pattern a model would lock onto.
func cancelPrefixText(n int) string {
	var b strings.Builder
	for i := 0; b.Len() < n*6; i++ {
		fmt.Fprintf(&b, "Note %d: the courier left crate %d at dock %d before the %s shift, and the ledger read %d. ",
			i, i*7%113, i*3%17, []string{"morning", "late", "night", "early"}[i%4], i*i%997)
	}
	return b.String()
}

type cancelTurn struct {
	ids              []int32
	restored, prompt int
	prefill          time.Duration
	cancelled        bool
}

func cancelGenerate(t *testing.T, e *Engine, o GenerateOptions, cancelAt int) cancelTurn {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var r cancelTurn
	err := e.Generate(ctx, o, func(ev Event) error {
		switch ev.Kind {
		case EventStarted:
			r.restored, r.prompt, r.prefill = ev.Started.Restored, ev.Started.PromptTokens, ev.Started.Prefill
		case EventToken:
			if ev.Token.ID >= 0 {
				r.ids = append(r.ids, ev.Token.ID)
				if cancelAt > 0 && len(r.ids) == cancelAt {
					cancel()
				}
			}
		}
		return nil
	})
	if errors.Is(err, context.Canceled) {
		r.cancelled = true
		err = nil
	}
	if err != nil {
		t.Fatalf("generate: %v", err)
	}
	return r
}

func TestCancelPrefixRepro(t *testing.T) {
	models := strings.Split(os.Getenv("JITLLM_CANCELPREFIX_MODELS"), ",")
	if models[0] == "" {
		models = []string{"Qwen3-0.6B-Q8_0.jlm", "qwen35/Qwen3.5-0.8B-Q4_K_M.jlm"}
	}
	L := 2000
	if v, err := strconv.Atoi(os.Getenv("JITLLM_CANCELPREFIX_LEN")); err == nil {
		L = v
	}
	capCard := os.Getenv("JITLLM_CANCELPREFIX_CARD")
	if capCard == "" {
		capCard = "1200M"
	}
	wheres := strings.Split(os.Getenv("JITLLM_CANCELPREFIX_WHERE"), ",")
	if wheres[0] == "" {
		wheres = []string{"cpu", "card"}
	}
	const diverge = 40
	for _, name := range models {
		for _, where := range wheres {
			for _, cancelAt := range []int{0, 3} {
				for _, held := range []bool{true, false} {
					t.Run(fmt.Sprintf("%s/%s/cancel=%d/held=%v", name, where, cancelAt, held), func(t *testing.T) {
						path := modelPath(t, name)
						ids := []string{nn.CPU}
						if where == "card" {
							devs := testdevices.Take(t, 1, "cuda:0")
							ids = []string{devs[0] + "=" + capCard, nn.CPU}
						}
						e := New(admitConfig(Config{DefaultMaxSeq: L + 256, Version: "test"}))
						t.Cleanup(e.Close)
						lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: ids})
						if err != nil {
							t.Fatal(err)
						}
						p1 := lm.m.Vocab.Encode(cancelPrefixText(L), true)[:L]
						tail := lm.m.Vocab.Encode(" Then the inspector asked which crate had gone missing.", false)
						p2 := append(append([]int32(nil), p1[:L-diverge]...), tail...)
						var sid string
						if held {
							s, err := e.CreateSession(SessionOptions{ModelID: "m", MaxSeq: L + 256})
							if err != nil {
								t.Fatal(err)
							}
							sid = s.id
						}
						opts := func(p []int32, n int) GenerateOptions {
							o := GenerateOptions{Prompt: idsPrompt(p), MaxTokens: n, Sampling: &engine.Sampler{}}
							if held {
								o.SessionID = sid
							} else {
								o.ModelID = "m"
							}
							return o
						}
						max1 := 16
						a := cancelGenerate(t, e, opts(p1, max1), cancelAt)
						st1 := e.MemCacheStats(lm)
						b := cancelGenerate(t, e, opts(p2, 8), 0)
						st2 := e.MemCacheStats(lm)
						t.Logf("REPRO %s %s cancel=%d held=%v: first %d tokens cancelled=%v restored %d/%d prefill %v; second restored %d/%d prefill %v (want ~%d); store after 1: %+v; after 2: %+v",
							name, where, cancelAt, held, len(a.ids), a.cancelled, a.restored, a.prompt, a.prefill,
							b.restored, b.prompt, b.prefill, L-diverge, st1.Store, st2.Store)
					})
				}
			}
		}
	}
}
