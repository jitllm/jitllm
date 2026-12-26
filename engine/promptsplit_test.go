package engine

import (
	"os"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestAPromptSplitsWhereItsPagesAre: a prompt step of several rows of a
// mixture block streaming its experts through the card's page space runs
// where each row's pages are -- the selected experts the space holds on
// the card, each row's others on the CPU device from the host's pages,
// each row's sum added to that row's on the card (device.SplitOut,
// graph.SplitAdd's input, a row each). synth-hf-ergo, every block on the
// card, its experts in a space of one selection a block, so a prompt call
// holds as many rows as there are mixture blocks, the miss rates set so the
// host is the cheaper (hostMisses): the prompt's calls split with several
// rows (Stats.SplitRowSteps), both sides run experts of them, and none of
// its misses is uploaded but where the step was not offered the host. The
// prompt's logits, and each teacher-forced token's after it reading the
// history the split rows wrote, are within the card's band of the same
// card holding every bank whole, and both of the CPU's, their greedy ids
// equal.
//
// VIOLATION SIGNATURE. The split off (JITLLM_PROMPT_SPLIT_VIOLATION=1,
// WithSplitSelection(false)): no call of several rows splits and the
// counts fail. Every row given the first row's host sum (a code mutation
// in splitIn): the logits leave the band.
func TestAPromptSplitsWhereItsPagesAre(t *testing.T) {
	path := jlmOf(t, testmodels.Path("synth-hf-ergo"))
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) { promptSplits(t, path, spec) })
	}
}

func promptSplits(t *testing.T, path, spec string) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	k, e, mix := m.Cfg.NExpertUsed, m.Cfg.NExpert, mixtureBlocks(m)
	if k < 2 || e <= k || mix < 2 {
		t.Fatalf("the fixture routes %d of %d experts over %d mixture blocks; the gate needs a selection of two or more, fewer than the experts, over two blocks", k, e, mix)
	}
	prompt := []int32{2, 7, 11, 19, 23, 31, 37, 43, 47, 53, 59, 61, 67, 71, 73, 79}
	ids := []int32{1, 5, 9, 13, 17, 21}
	maxSeq := len(prompt) + len(ids) + 8
	run := func(t *testing.T, opts []gpu.Option, io ...Option) (costLogits, gpu.Stats, gpu.Stats) {
		t.Helper()
		g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec)}, opts...)...)
		if err != nil || g == nil {
			noDevice(t, spec, err)
		}
		defer g.Close()
		s := testInstance(t, m, maxSeq, append([]Option{WithKVF16(false)}, io...)...)
		defer s.Close()
		if err := s.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		if s.GPULayers() != m.Cfg.NLayer {
			t.Fatalf("%d of %d blocks on %s (%s)", s.GPULayers(), m.Cfg.NLayer, spec, declinesOf(g.Stats()))
		}
		var at [3]gpu.Stats
		at[0] = g.Stats()
		got := costRun(t, s, prompt, ids, func(p int) { at[p] = g.Stats() })
		return got, at[0], at[1]
	}
	cpu := func() costLogits {
		s := testInstance(t, m, maxSeq, WithKVF16(false))
		defer s.Close()
		return costRun(t, s, prompt, ids, nil)
	}()
	want, whole, _ := run(t, nil)
	if whole.Streaming != 0 {
		t.Fatalf("the reference streams %d blocks: it does not hold every bank whole", whole.Streaming)
	}
	var io []Option
	if os.Getenv("JITLLM_PROMPT_SPLIT_VIOLATION") == "1" {
		io = append(io, WithSplitSelection(false))
	}
	got, b, a := run(t, append([]gpu.Option{hostMisses()}, streamedSpace(splitSlots(m))...), io...)
	if b.Streaming != mix || b.SpaceBlocks != mix {
		t.Fatalf("%d of %d mixture blocks streaming, %d in the space: the configuration under test was not selected", b.Streaming, mix, b.SpaceBlocks)
	}
	rowSteps, hits, misses := a.SplitRowSteps-b.SplitRowSteps, a.SplitHits-b.SplitHits, a.SplitMisses-b.SplitMisses
	ups, hosted, unoff := a.MissUploads[1]-b.MissUploads[1], a.MissHosted[1]-b.MissHosted[1], a.MissUnoffered[1]-b.MissUnoffered[1]
	t.Logf("the prompt: %d steps of several rows split, %d experts on the card and %d on the host; %d steps ran their misses on the host, %d uploaded (%d not offered the host, %d of the steps offered handed back)",
		rowSteps, hits, misses, hosted, ups, unoff, a.SplitFills-b.SplitFills)
	switch {
	case rowSteps == 0 || hosted == 0:
		t.Fatalf("the prompt: %d steps of several rows split, %d ran misses on the host: no call of several rows split", rowSteps, hosted)
	case hits == 0 || misses == 0:
		t.Fatalf("the prompt: %d experts on the card and %d on the host: its selections never split both ways", hits, misses)
	case ups != unoff:
		t.Fatalf("the prompt: %d steps uploaded their misses, %d of them not offered the host: the cheaper host was passed over", ups, unoff)
	}
	for _, c := range []struct {
		name string
		a, b costLogits
	}{{"the split card against the whole banks", got, want}, {"the split card against the CPU", got, cpu}, {"the whole banks against the CPU", want, cpu}} {
		if ga, gb := Greedy(c.a.pre), Greedy(c.b.pre); ga != gb {
			t.Fatalf("%s: the prompt's greedy ids %d and %d", c.name, ga, gb)
		}
		worst := logitNMSE(c.a.pre, c.b.pre)
		for p := range ids {
			if ga, gb := Greedy(c.a.toks[p]), Greedy(c.b.toks[p]); ga != gb {
				t.Fatalf("%s: token %d's greedy ids %d and %d", c.name, p, ga, gb)
			}
			worst = max(worst, logitNMSE(c.a.toks[p], c.b.toks[p]))
		}
		t.Logf("%s: the prompt's and its tokens' logits at worst %.3e NMSE apart", c.name, worst)
		if !(worst <= cardBand) {
			t.Fatalf("%s: logits %.3e NMSE apart (bound %.0e)", c.name, worst, cardBand)
		}
	}
}
