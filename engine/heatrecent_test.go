package engine

import (
	"os"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestAdmissionFollowsTheRecentTokens: admission weighs the block's
// own recent selections (gpu.WithAdmissionHalf), so the experts
// earlier tokens selected do not keep their pages against the ones the
// tokens after them select. synth-hf-ergo, every block on the card, a space
// of one selection a block, the rates stated so the host is the cheaper and
// the bar is 2: 64 tokens alternating two ids, then 48 cycling three
// others, every token teacher-forced. With the recent counts the card runs a
// larger share of the last 48 tokens' selections than with the session's
// heat, which the first 64 filled. Both arms' logits are within the
// card's band of the CPU's and their greedy ids equal.
//
// VIOLATION SIGNATURE. The session's heat in both arms
// (JITLLM_ADMIT_VIOLATION=2): "the card ran 440 of 711 decode selections
// with the recent counts and 440 of 711 with the session's heat".
func TestAdmissionFollowsTheRecentTokens(t *testing.T) {
	path := jlmOf(t, testmodels.Path("synth-hf-ergo"))
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) { admissionFollowsRecent(t, path, spec) })
	}
}

func admissionFollowsRecent(t *testing.T, path, spec string) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	k, e, mix := m.Cfg.NExpertUsed, m.Cfg.NExpert, mixtureBlocks(m)
	if k < 2 || e <= 2*k || mix < 2 {
		t.Fatalf("the fixture routes %d of %d experts over %d mixture blocks; the gate needs a selection of two or more, under half the experts, over two blocks", k, e, mix)
	}
	first := make([]int32, 64)
	for i := range first {
		first[i] = []int32{3, 11}[i%2]
	}
	ids := make([]int32, 48)
	for i := range ids {
		ids[i] = []int32{5, 17, 29}[i%3]
	}
	maxSeq := len(first) + len(ids) + 8
	cpu := func() [][]float32 {
		s := testInstance(t, m, maxSeq, WithKVF16(false))
		defer s.Close()
		for _, id := range first {
			if _, err := s.Forward(id); err != nil {
				t.Fatal(err)
			}
		}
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
	type result struct{ admitted, hits, misses int }
	run := func(half int) result {
		opts := append([]gpu.Option{gpu.WithDevices(spec), gpu.WithMissRates(1e9, 2e9), gpu.WithExpertAdmission(true, 0), gpu.WithAdmissionHalf(half)}, streamedSpace(splitSlots(m))...)
		g, err := openGPU(t, opts...)
		if err != nil || g == nil {
			noDevice(t, spec, err)
		}
		defer g.Close()
		s := testInstance(t, m, maxSeq, WithKVF16(false))
		defer s.Close()
		if err := s.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		if st := g.Stats(); s.GPULayers() != m.Cfg.NLayer || st.Streaming != mix || st.SpaceBlocks != mix || st.StreamCacheSize != splitSlots(m) {
			t.Fatalf("%d of %d blocks on %s, %d of %d mixture blocks streaming, %d in a space of %d sheets (want %d): the configuration under test was not selected (%s)",
				s.GPULayers(), m.Cfg.NLayer, spec, st.Streaming, mix, st.SpaceBlocks, st.StreamCacheSize, splitSlots(m), declinesOf(st))
		}
		for p, id := range first {
			if _, err := s.Forward(id); err != nil {
				t.Fatalf("first pos %d: %v (%s)", p, err, g.Err())
			}
		}
		var r result
		for p, id := range ids {
			b := g.Stats()
			l, err := s.Forward(id)
			if err != nil {
				t.Fatalf("pos %d: %v (%s)", p, err, g.Err())
			}
			a := g.Stats()
			r.admitted += a.Admitted - b.Admitted
			r.hits += a.SplitHits - b.SplitHits
			r.misses += a.SplitMisses - b.SplitMisses
			e := logitNMSE(l, cpu[p])
			if gid, cid := Greedy(l), Greedy(cpu[p]); gid != cid || !(e <= cardBand) {
				t.Fatalf("pos %d: the card's greedy id %d, the CPU's %d; logits %.3e NMSE from the CPU's (bound %.0e); the CPU's logits for the two ids %.4f, %.4f",
					p, gid, cid, e, cardBand, cpu[p][gid], cpu[p][cid])
			}
		}
		t.Logf("half %d: %d pages admitted; %d selections on the card, %d on the host (%.1f%% on the card)",
			half, r.admitted, r.hits, r.misses, 100*float64(r.hits)/float64(max(r.hits+r.misses, 1)))
		return r
	}
	half := 8
	if os.Getenv("JITLLM_ADMIT_VIOLATION") == "2" {
		half = -1
	}
	recent, session := run(half), run(-1)
	switch {
	case recent.admitted == 0:
		t.Fatalf("0 pages admitted over %d tokens with the recent counts", len(ids))
	case recent.hits*(session.hits+session.misses) <= session.hits*(recent.hits+recent.misses):
		t.Fatalf("the card ran %d of %d decode selections with the recent counts and %d of %d with the session's heat",
			recent.hits, recent.hits+recent.misses, session.hits, session.hits+session.misses)
	}
}
