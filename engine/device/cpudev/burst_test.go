package cpudev

import (
	"maps"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestAPlacementSharesItsWalks forms sampler draws whose kernels are alike,
// one after another, inside one placement call and outside any, and
// requires the forms made inside to take more walks from the memo than
// those made outside, which take only the walks of their own formation
// (composer.Registry.Burst), with the same codes either way: a block a
// placement forms after another, where the fan grants it no goroutine
// beside the first, takes the walks the first made.
func TestAPlacementSharesItsWalks(t *testing.T) {
	form := func(placed bool) (int64, map[composer.Key]uint64) {
		t.Helper()
		d, err := Open(nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(d.Close)
		fs := d.Forms(1)
		if placed {
			defer NewComposer(fs, d.Target, 1, false, nil).Place()()
		}
		for _, c := range []graph.SampleCut{{}, {Prob: true}, {TopK: true}, {Typical: true}} {
			c.NVocab = 300
			g := c.Build()
			req := composer.Request{Graph: g, Formats: map[jlm.Role]jlm.Type{}, Step: composer.Step{Rows: 1, Page: 1, Keys: 1},
				Device: Target(d.Target.ISA(), 1), Apart: true}
			if _, err := fs.Of(req, g, 1, true, false, false, false); err != nil {
				t.Fatal(err)
			}
		}
		rp, wk := fs.Replays()
		ds, err := fs.Digests()
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("placed %v: %d forms, replays %d of %d walks", placed, len(ds), rp, rp+wk)
		return rp, ds
	}
	inside, placed := form(true)
	outside, alone := form(false)
	if inside <= outside {
		t.Errorf("the forms one placement call made one after another took %d walks from the memo, those made outside one %d: none took another's", inside, outside)
	}
	if len(placed) == 0 || !maps.Equal(placed, alone) {
		t.Errorf("the forms made inside a placement call are not those made outside: %d against %d", len(placed), len(alone))
	}
}
