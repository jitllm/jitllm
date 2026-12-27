package engine

import (
	"os"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestExpertsAreAdmittedByHeat: a decode step whose missed expert pages the
// host runs the cheaper uploads those whose heat leads the coldest page the
// space would give up by more than the bar (gpu.WithExpertAdmission,
// streamBank.admitSlot), the host running the rest, so the space comes to
// hold the experts the tokens select most. synth-hf-ergo, every block on the
// card, its experts in a space of one selection a block, the rates stated so
// the host is the cheaper and the bar is 2 (an upload at 1 GB/s, the host at
// 2), the tokens a cycle of three teacher-forced ids so some experts run
// hot: with admission, decode steps upload pages over other experts' pages
// (Stats.Admitted), each counted as a miss uploaded, and the share of the
// selections the card runs from its space is higher than without, where no
// page is admitted. Both arms' logits are within the card's band of the
// CPU's and their greedy ids equal.
//
// VIOLATION SIGNATURE. Admission off in the admitting arm
// (JITLLM_ADMIT_VIOLATION=1): "0 pages admitted".
func TestExpertsAreAdmittedByHeat(t *testing.T) {
	path := jlmOf(t, testmodels.Path("synth-hf-ergo"))
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) { admittedByHeat(t, path, spec) })
	}
}

func admittedByHeat(t *testing.T, path, spec string) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	k, e, mix := m.Cfg.NExpertUsed, m.Cfg.NExpert, mixtureBlocks(m)
	if k < 2 || e <= 2*k || mix < 2 {
		t.Fatalf("the fixture routes %d of %d experts over %d mixture blocks; the gate needs a selection of two or more, under half the experts, over two blocks", k, e, mix)
	}
	cycle := []int32{5, 17, 29}
	ids := make([]int32, 48)
	for i := range ids {
		ids[i] = cycle[i%len(cycle)]
	}
	cpu := func() [][]float32 {
		s := testInstance(t, m, len(ids)+8, WithKVF16(false))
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
	type result struct{ admitted, uploads, hits, misses int }
	run := func(admit bool) result {
		opts := append([]gpu.Option{gpu.WithDevices(spec), gpu.WithMissRates(1e9, 2e9), gpu.WithExpertAdmission(admit, 0)}, streamedSpace(splitSlots(m))...)
		g, err := openGPU(t, opts...)
		if err != nil || g == nil {
			noDevice(t, spec, err)
		}
		defer g.Close()
		s := testInstance(t, m, len(ids)+8, WithKVF16(false))
		defer s.Close()
		if err := s.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		if st := g.Stats(); s.GPULayers() != m.Cfg.NLayer || st.Streaming != mix || st.SpaceBlocks != mix || st.StreamCacheSize != splitSlots(m) {
			t.Fatalf("%d of %d blocks on %s, %d of %d mixture blocks streaming, %d in a space of %d sheets (want %d): the configuration under test was not selected (%s)",
				s.GPULayers(), m.Cfg.NLayer, spec, st.Streaming, mix, st.SpaceBlocks, st.StreamCacheSize, splitSlots(m), declinesOf(st))
		}
		var r result
		for p, id := range ids {
			b := g.Stats()
			l, err := s.Forward(id)
			if err != nil {
				t.Fatalf("pos %d: %v (%s)", p, err, g.Err())
			}
			a := g.Stats()
			adm, up, fills := a.Admitted-b.Admitted, a.StreamCacheMisses-b.StreamCacheMisses, a.SplitFills-b.SplitFills
			if up != adm+k*fills {
				t.Fatalf("pos %d: %d pages uploaded, %d admitted and %d filled at %d a block: an upload neither admitted nor filled", p, up, adm, fills, k)
			}
			r.admitted += adm
			r.uploads += up
			// The first token fills each block's selection: the space holds
			// none of its pages to split by.
			if p > 0 {
				r.hits += a.SplitHits - b.SplitHits
				r.misses += a.SplitMisses - b.SplitMisses
			}
			if gid, cid := Greedy(l), Greedy(cpu[p]); gid != cid {
				t.Fatalf("pos %d: the card's greedy id %d, the CPU's %d", p, gid, cid)
			}
			if e := logitNMSE(l, cpu[p]); !(e <= cardBand) {
				t.Fatalf("pos %d: the card's logits %.3e NMSE from the CPU's (bound %.0e)", p, e, cardBand)
			}
		}
		t.Logf("admission %v: %d pages admitted, %d uploaded; %d selections on the card, %d on the host (%.1f%% on the card)",
			admit, r.admitted, r.uploads, r.hits, r.misses, 100*float64(r.hits)/float64(max(r.hits+r.misses, 1)))
		return r
	}
	on := os.Getenv("JITLLM_ADMIT_VIOLATION") != "1"
	with, without := run(on), run(false)
	switch {
	case without.admitted != 0:
		t.Fatalf("%d pages admitted with admission off", without.admitted)
	case with.admitted == 0:
		t.Fatalf("0 pages admitted over %d tokens with admission on", len(ids))
	case with.hits*(without.hits+without.misses) <= without.hits*(with.hits+with.misses):
		t.Fatalf("the card ran %d of %d selections with admission and %d of %d without: admission raised no hit rate",
			with.hits, with.hits+with.misses, without.hits, without.hits+without.misses)
	}
}
