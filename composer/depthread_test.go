package composer

import (
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/composer/ptx"
	"github.com/jitllm/jitllm/graph"
)

// TestDecodeAttentionReadsHistoryRuns forms a decode attention over a
// binary16 history deep enough to split over workgroups, for a card that reads four words an
// access, and reads its PTX: a lane reads its keys' words four at a time and
// its four dimensions' values a pair of words at a time, and each position's
// weight is masked once for the four. Without AxisJam the values are read a
// word a lane and the gate fails.
func TestDecodeAttentionReadsHistoryRuns(t *testing.T) {
	r := Default()
	dev := Device{Kind: DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, Regs: 32, Shared: 96 << 10, GroupShared: 96 << 10, ExactDiv: true,
		HalfPairs: true, VectorLoads: true}
	form := func(off map[string]bool) (*Kernel, string) {
		b := graph.New()
		n := b.KVAppend(b.In("k", 8*128), b.In("v", 8*128), 0)
		b.Out(b.Attend(b.In("q", 32*128), n, graph.Attrs{NHead: 32, NKVHead: 8, HeadDim: 128, Scale: 0.088}))
		prof := r.Profile(DeviceGPU).on(dev)
		prof.Off = off
		ks, err := r.formWith(Request{Graph: b.G, Step: Step{Rows: 1, Page: 128, Keys: 16512, ActWindow: 32}, Device: dev,
			History: History{Keys: Pool{Half: true}, Values: Pool{Half: true}}}, prof, nil)
		if err != nil {
			t.Fatal(err)
		}
		for _, k := range ks {
			if k.Name != "stage" {
				continue
			}
			l, err := gpuLowering{}.Lower(k, dev)
			if err != nil {
				t.Fatalf("%s: %v", k.Name, err)
			}
			src, err := ptx.Lower(l.GPU, "sm_70")
			if err != nil {
				t.Fatalf("%s: %v", k.Name, err)
			}
			return k, src
		}
		t.Fatal("no stage")
		return nil, ""
	}
	k, src := form(nil)
	if !slices.Contains(k.Passes, "axisjam") {
		t.Fatalf("%s: axisjam did not run (passes %v)", k.Name, k.Passes)
	}
	v4, v2 := strings.Count(src, "ld.global.v4.b32"), strings.Count(src, "ld.global.v2.b32")
	if v4 == 0 || v2 == 0 {
		t.Fatalf("%s: %d four-word and %d two-word history reads, want both", k.Name, v4, v2)
	}
	if masked := maskChains(src); masked > 0 {
		t.Fatalf("%s: %d selects mask what another select of the same predicate masked", k.Name, masked)
	}
	t.Logf("%s: %d four-word and %d two-word history reads", k.Name, v4, v2)

	k, src = form(map[string]bool{"axisjam": true})
	if n := strings.Count(src, "ld.global.v2.b32"); slices.Contains(k.Passes, "axisjam") || n != 0 {
		t.Fatalf("%s without axisjam: passes %v, %d two-word reads", k.Name, k.Passes, n)
	}
}

// maskChains counts the selects of src whose value is another select's
// result under the same predicate.
func maskChains(src string) int {
	pred := map[string]string{}
	n := 0
	for _, line := range strings.Split(src, "\n") {
		f := strings.Fields(line)
		if len(f) != 2 || f[0] != "selp.f32" {
			continue
		}
		ops := strings.Split(strings.TrimSuffix(f[1], ";"), ",")
		if len(ops) != 4 {
			continue
		}
		if p, ok := pred[ops[1]]; ok && p == ops[3] {
			n++
		}
		pred[ops[0]] = ops[3]
	}
	return n
}
