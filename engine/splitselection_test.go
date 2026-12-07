package engine

import (
	"os"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// splitSlots is a page space holding each mixture block's first selection:
// every block keeps pages of its own, so a later token's selection both
// hits and misses.
func splitSlots(m *model.Model) int { return m.Cfg.NExpertUsed * mixtureBlocks(m) }

// TestSplitSelectionRunsWhereItsPagesAre: a decode step of a mixture block
// streaming its experts through the card's page space runs where the pages
// are -- the selected experts the space holds on the card, the rest on the
// CPU device from the host's pages, their sum added to the card's before
// the rest of the block reads it (nn.SplitOut, graph.SplitAdd: Ergo's
// post norm reads the routed and shared experts' sum, so the host's share
// cannot wait for the block's end). synth-hf-ergo, every block on the card,
// its experts in a space of K pages, one block's selection each, the miss
// rates set so the host is the cheaper (hostMisses): per token,
// each streamed block either splits or, holding none of its own pages,
// fills; the experts run on the card are the space's hits (Stats.SplitHits,
// StreamCacheHits) and those run on the host its misses, counted where the
// host's pager made them resident (blockLease.made), no miss uploaded
// (StreamCacheMisses only at the fills); both are above zero. The logits
// are within the card's band of the CPU's and the greedy ids equal,
// teacher-forced, and a warm split token allocates nothing.
//
// VIOLATION SIGNATURE. Every expert forced to the card
// (JITLLM_SPLIT_VIOLATION=1, WithSplitSelection(false)): the misses upload,
// nothing runs on the host, and the counts fail.
func TestSplitSelectionRunsWhereItsPagesAre(t *testing.T) {
	name := "synth-hf-ergo"
	path := jlmOf(t, testmodels.Path(name))
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) { splitRunsWhereItsPagesAre(t, path, spec) })
	}
}

func splitRunsWhereItsPagesAre(t *testing.T, path, spec string) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	k, e, mix := m.Cfg.NExpertUsed, m.Cfg.NExpert, mixtureBlocks(m)
	if k < 2 || e <= k || mix < 2 {
		t.Fatalf("the fixture routes %d of %d experts over %d mixture blocks; the gate needs a selection of two or more, fewer than the experts, over two blocks", k, e, mix)
	}
	ids := []int32{1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61}
	io := []Option{WithKVF16(false), WithStreamTrial(false)}
	if os.Getenv("JITLLM_SPLIT_VIOLATION") == "1" {
		io = append(io, WithSplitSelection(false))
	}
	cpu := func() [][]float32 {
		s := testInstance(t, m, len(ids)+16, WithKVF16(false))
		defer s.Close()
		out := make([][]float32, len(ids))
		for i, id := range ids {
			l, err := s.Forward(id)
			if err != nil {
				t.Fatal(err)
			}
			out[i] = append([]float32(nil), l...)
		}
		return out
	}()
	g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), hostMisses()}, streamedSpace(splitSlots(m))...)...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	s := testInstance(t, m, len(ids)+16, io...)
	defer s.Close()
	if err := s.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if s.GPULayers() != m.Cfg.NLayer {
		t.Fatalf("%d of %d blocks on %s (%s)", s.GPULayers(), m.Cfg.NLayer, spec, declinesOf(g.Stats()))
	}
	if st := g.Stats(); st.Streaming != mix || st.SpaceBlocks != mix || st.StreamCacheSize != splitSlots(m) {
		t.Fatalf("%d of %d mixture blocks streaming, %d in a space of %d sheets (want %d): the configuration under test was not selected",
			st.Streaming, mix, st.SpaceBlocks, st.StreamCacheSize, splitSlots(m))
	}
	var hits, misses int
	for p, id := range ids {
		b, made := g.Stats(), s.lease.made
		l, err := s.Forward(id)
		if err != nil {
			t.Fatalf("pos %d: %v (%s)", p, err, g.Err())
		}
		a := g.Stats()
		steps, fills := a.SplitSteps-b.SplitSteps, a.SplitFills-b.SplitFills
		dh, dm, host := a.SplitHits-b.SplitHits, a.SplitMisses-b.SplitMisses, s.lease.made-made
		t.Logf("pos %d: %d blocks split, %d filled: %d experts on the card, %d on the host (%d made resident there), %d uploaded",
			p, steps, fills, dh, dm, host, a.StreamCacheMisses-b.StreamCacheMisses)
		switch {
		case steps+fills != mix:
			t.Fatalf("pos %d: %d blocks split and %d filled of %d streamed", p, steps, fills, mix)
		case dh+dm != k*steps:
			t.Fatalf("pos %d: %d experts on the card and %d on the host over %d split steps of %d", p, dh, dm, steps, k)
		case a.StreamCacheHits-b.StreamCacheHits != dh:
			t.Fatalf("pos %d: the space hit %d experts and the card ran %d of them", p, a.StreamCacheHits-b.StreamCacheHits, dh)
		case host != dm:
			t.Fatalf("pos %d: %d experts left to the host and %d made resident there", p, dm, host)
		case a.StreamCacheMisses-b.StreamCacheMisses != k*fills:
			t.Fatalf("pos %d: %d experts uploaded over %d fills of %d: a split step's miss went to the card", p, a.StreamCacheMisses-b.StreamCacheMisses, fills, k)
		}
		hits, misses = hits+dh, misses+dm
		if gid, cid := Greedy(l), Greedy(cpu[p]); gid != cid {
			t.Fatalf("pos %d: the card's greedy id %d, the CPU's %d", p, gid, cid)
		}
		if e := logitNMSE(l, cpu[p]); !(e <= cardBand) {
			t.Fatalf("pos %d: the card's logits %.3e NMSE from the CPU's (bound %.0e)", p, e, cardBand)
		}
	}
	if hits == 0 || misses == 0 {
		t.Fatalf("%d experts ran on the card and %d on the host: the selection never split both ways", hits, misses)
	}
	// Warm: the host reads an expert page the first time a split leaves
	// it there, a read a later token of the same selections does not make.
	for range 8 {
		if _, err := s.Forward(ids[0]); err != nil {
			t.Fatal(err)
		}
	}
	b := g.Stats()
	allocs := testing.AllocsPerRun(4, func() {
		if _, err := s.Forward(ids[0]); err != nil {
			t.Fatal(err)
		}
	})
	a := g.Stats()
	t.Logf("%d experts on the card, %d on the host over %d tokens; a warm token %.1f allocations over %d split steps", hits, misses, len(ids), allocs, a.SplitSteps-b.SplitSteps)
	if a.SplitMisses == b.SplitMisses {
		t.Fatal("the warm tokens left nothing to the host: the allocation count measured no split")
	}
	if allocs != 0 {
		t.Fatalf("a warm split token made %.1f allocations", allocs)
	}
}
