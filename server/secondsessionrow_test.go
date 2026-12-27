package server

import (
	"context"
	"os"
	"slices"
	"strconv"
	"testing"
	"time"
)

// TestASecondSessionRow measures what a second session on a full card
// costs: the report's card (held by another device handle down to 2 GiB
// free, the load "auto" with that budget), a first session's turn, a second
// session's first turn, then the first session's next turn, each 32 tokens.
// JITLLM_SEAT_ROUNDS names how many rounds, each on a load of its own; it is
// a measurement, not a gate, and runs only when named.
func TestASecondSessionRow(t *testing.T) {
	rounds, _ := strconv.Atoi(os.Getenv("JITLLM_SEAT_ROUNDS"))
	if rounds < 1 {
		t.Skip("a measurement: JITLLM_SEAT_ROUNDS names its rounds")
	}
	path := modelPath(t, "qwen35/Qwen3.5-4B-Q4_K_M.jlm")
	const n = 32
	type turn struct{ ttft, tps float64 }
	run := func(e *Engine, sid, prompt string) turn {
		start := time.Now()
		var first time.Duration
		got := 0
		err := e.Generate(context.Background(), GenerateOptions{
			SessionID: sid, Prompt: Prompt{Kind: PromptText, Text: prompt}, MaxTokens: n, IgnoreEOS: true,
		}, func(ev Event) error {
			if ev.Kind == EventToken && ev.Token.ID >= 0 {
				got++
				if got == 1 {
					first = time.Since(start)
				}
			}
			return nil
		})
		if err != nil || got < 2 {
			t.Fatalf("session %s: %d tokens: %v", sid, got, err)
		}
		return turn{first.Seconds() * 1000, float64(got-1) / (time.Since(start) - first).Seconds()}
	}
	holdTheCard(t, 2144993280)
	var bTTFT, bTPS, aTPS []float64
	var a1, b1, a2 []turn
	for r := range rounds {
		t.Run(strconv.Itoa(r), func(t *testing.T) {
			e := New(admitConfig(Config{Version: "test"}))
			defer e.Close()
			if _, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: []string{"auto=2144993280"}}); err != nil {
				t.Fatal(err)
			}
			for _, id := range []string{"a", "b"} {
				if _, err := e.CreateSession(SessionOptions{ModelID: "m", SessionID: id}); err != nil {
					t.Fatal(err)
				}
			}
			x := run(e, "a", "The capital of France is Paris. The capital of Italy is")
			y := run(e, "b", "Once upon a time, in a small village by the sea,")
			z := run(e, "a", " and the capital of Spain is")
			a1, b1, a2 = append(a1, x), append(b1, y), append(a2, z)
			bTTFT, bTPS, aTPS = append(bTTFT, y.ttft/x.ttft), append(bTPS, y.tps/x.tps), append(aTPS, z.tps/x.tps)
			t.Logf("round %d: a TTFT %.0f ms %.2f tok/s; b TTFT %.0f ms %.2f tok/s; a again TTFT %.0f ms %.2f tok/s",
				r, x.ttft, x.tps, y.ttft, y.tps, z.ttft, z.tps)
		})
	}
	med := func(v []float64) (float64, float64) {
		s := slices.Clone(v)
		slices.Sort(s)
		q := func(f float64) float64 { return s[int(f*float64(len(s)-1)+0.5)] }
		return q(0.5), q(0.75) - q(0.25)
	}
	field := func(ts []turn, f func(turn) float64) []float64 {
		v := make([]float64, len(ts))
		for i, x := range ts {
			v[i] = f(x)
		}
		return v
	}
	for _, row := range []struct {
		what string
		v    []float64
	}{
		{"a's first turn TTFT ms", field(a1, func(x turn) float64 { return x.ttft })},
		{"a's first turn tok/s", field(a1, func(x turn) float64 { return x.tps })},
		{"b's first turn TTFT ms", field(b1, func(x turn) float64 { return x.ttft })},
		{"b's first turn tok/s", field(b1, func(x turn) float64 { return x.tps })},
		{"a's next turn tok/s", field(a2, func(x turn) float64 { return x.tps })},
		{"b/a TTFT", bTTFT},
		{"b/a tok/s", bTPS},
		{"a next/a first tok/s", aTPS},
	} {
		m, iqr := med(row.v)
		t.Logf("%-24s median %.3f IQR %.3f (n=%d)", row.what, m, iqr, len(row.v))
	}
}
