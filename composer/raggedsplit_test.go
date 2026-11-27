package composer

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/graph"
)

// TestRaggedSplitIsSizedForTwoRows forms a split attention for a card at a
// step of a sequence a row (Step.Seqs 0) at 512 rows and at 2, and stops
// after SplitRange: both take the same partitions, none run in order, so a
// joint step of two sessions launches enough workgroups to fill the card.
// Sized for its 512 rows, the step ran one workgroup a row and head group,
// its partitions in order (RunningSplit): 32 workgroups for two rows.
func TestRaggedSplitIsSizedForTwoRows(t *testing.T) {
	r := Default()
	dev := Device{Kind: DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80}
	prof := r.Profiles[DeviceGPU].on(dev)
	i := slices.IndexFunc(prof.Passes, func(p Pass) bool { return p.Name() == SplitRange{}.Name() })
	if i < 0 {
		t.Fatal("the card's profile runs no SplitRange")
	}
	prof.Passes = prof.Passes[:i+1]
	split := func(rows int) (parts int, running bool) {
		b := graph.New()
		n := b.KVAppend(b.In("k", 8*128), b.In("v", 8*128), 0)
		b.Out(b.Attend(b.In("q", 32*128), n, graph.Attrs{NHead: 32, NKVHead: 8, HeadDim: 128, Scale: 0.1}))
		ks, err := r.formWith(Request{Graph: b.G, Step: Step{Rows: rows, Page: 128, Keys: 4096, ActWindow: 32}, Device: dev,
			History: History{Keys: Pool{ByDim: true}, Values: Pool{Half: true}}}, prof, nil)
		if err != nil {
			t.Fatalf("%d rows: %v", rows, err)
		}
		for _, k := range ks {
			p := k.Positions
			if !slices.Contains(k.Passes, SplitRange{}.Name()) || p == nil {
				continue
			}
			switch {
			case p.Axis > 0:
				parts = max(parts, k.Space[p.Axis-1])
			case p.Loop >= 0:
				parts = max(parts, k.Space[len(k.Space)-1])
			}
			running = running || k.Running != nil
		}
		return parts, running
	}
	wide, wideRun := split(512)
	two, twoRun := split(2)
	t.Logf("a sequence a row: %d partitions at 512 rows (in order %v), %d at 2 (in order %v)", wide, wideRun, two, twoRun)
	if two < 2 || twoRun {
		t.Fatalf("two rows took %d partitions, in order %v: the step cannot fill the card", two, twoRun)
	}
	if wide != two || wideRun {
		t.Fatalf("512 rows took %d partitions (in order %v), two rows %d: a joint step of two sessions launches the capacity's", wide, wideRun, two)
	}
}
