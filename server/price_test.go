package server

import (
	"context"
	"testing"
	"time"

	"github.com/jitllm/jitllm/internal/testdevices"
)

// TestPlacementPricesEveryK prices a model's first k blocks on its card for
// every k, in milliseconds, before and after a generate: the generate's
// decode steps are observed in the model's price book and move its prices.
//
// VIOLATION SIGNATURE. A generate whose decode is not observed
// (LoadedModel.observe not called) leaves the book with no step seen.
func TestPlacementPricesEveryK(t *testing.T) {
	card := testdevices.Take(t, 1, "cuda:0")
	e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
	t.Cleanup(e.Close)
	lm := e.mustLoad(t, "a", "Qwen3-0.6B-Q8_0.jlm", card[0])
	price := func() []float64 {
		t0 := time.Now()
		ps, err := e.PlacementPrices("a", 64)
		if err != nil {
			t.Fatal(err)
		}
		took := time.Since(t0)
		if n := int(lm.m.Cfg.NLayer) + 1; len(ps) != n {
			t.Fatalf("%d prices, want one for each of k = 0..%d", len(ps), n-1)
		}
		if took > 50*time.Millisecond {
			t.Errorf("pricing %d placements took %v", len(ps), took)
		}
		out := make([]float64, len(ps))
		for k, p := range ps {
			out[k] = p.Seconds
		}
		t.Logf("%d placements in %v: k=0 %.3f ms, k=%d %.3f ms, %d steps observed", len(ps), took, out[0]*1e3, len(ps)-1, out[len(out)-1]*1e3, ps[0].Observed)
		return out
	}
	before := price()
	err := e.Generate(context.Background(), GenerateOptions{ModelID: "a",
		Prompt: Prompt{Kind: PromptText, Text: "Once upon a time"}, MaxTokens: 2 * observedTokens},
		func(Event) error { return nil })
	if err != nil {
		t.Fatal(err)
	}
	b, err := lm.book()
	if err != nil {
		t.Fatal(err)
	}
	if b.Observed() == 0 {
		t.Fatalf("a generate of %d tokens left no step observed", 2*observedTokens)
	}
	after := price()
	if after[len(after)-1] == before[len(before)-1] {
		t.Errorf("the observed step left the card's price at %.3f ms", after[len(after)-1]*1e3)
	}
}
