package bench

import (
	"os"
	"testing"
	"time"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/engine/cost"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/internal/testmodels/fresh"
	"github.com/jitllm/jitllm/model"
)

// bookTook is the most pricing every placement of a model's first k blocks
// may take.
const bookTook = 50 * time.Millisecond

// TestBookPricesEveryKInTime holds a Book's pricing of every placement of a
// real model's first k blocks, from its statement alone and from its formed
// kernels, to bookTook. The prices themselves are held in engine/cost's
// TestBookPricesEveryK.
func TestBookPricesEveryKInTime(t *testing.T) {
	const name = "Qwen3-0.6B-Q8_0.jlm"
	fresh.Must(t, testmodels.Path(name))
	if _, err := os.Stat(testmodels.Path(name)); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS)", testmodels.Path(name))
	}
	m, err := model.Open(testmodels.Path(name))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	host, ok := cost.Known("Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz", "amd64")
	card, ok2 := cost.Known("Tesla V100-SXM2-16GB", "ptx")
	if !ok || !ok2 {
		t.Fatal("the table lost the Xeon E5-2680 v4 or the V100")
	}
	b, err := cost.NewBook(m.Composing())
	if err != nil {
		t.Fatal(err)
	}
	s := composer.Step{Rows: 1, Page: 64, Keys: 512}
	every := func(what string) {
		t0 := time.Now()
		ps := b.EveryK(host.Device, card.Device, s)
		took := time.Since(t0)
		t.Logf("%s: %d placements priced in %v", what, len(ps), took)
		if took > bookTook {
			t.Errorf("%s: %d placements took %v, more than %v", what, len(ps), took, bookTook)
		}
	}
	every("stated")
	if err := b.Form(composer.Default(), s, host.Device, card.Device); err != nil {
		t.Fatal(err)
	}
	every("formed")
}
