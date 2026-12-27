package engine

import (
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestHeadNormOverJoinedStreamsHoldsTheBand decodes teacher-forced with every
// block and the head the composer's on a model whose blocks norm the join of
// their residual streams head by head (JITLLM_JOIN_MODEL, a converted
// container: Qwen4-35B-A3B), with the join made as before (gpu.WithKeptJoins)
// and with it never made. Each arm's distance from the float reference, formed
// unsplit with the join made, is held to the band TestComposedBlocksServe holds
// a tier to: the join never made is the made one's distance at the median
// step within 1.5x, and at its worst within 4x. The sums are added in another
// order, so the arms differ: they must, or the join was made in both. The
// violation, every split's last segment dropped, must leave the band.
func TestHeadNormOverJoinedStreamsHoldsTheBand(t *testing.T) {
	const bandRatio, bandWorst = 1.5, 4.0
	v := os.Getenv("JITLLM_JOIN_MODEL")
	if v == "" {
		t.Skip("JITLLM_JOIN_MODEL names no container: no model in the default list norms a join of streams")
	}
	path := v
	if !strings.Contains(v, "/") {
		path = testmodels.Path(v)
	}
	if _, err := os.Stat(path); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS)", path)
	}
	if !strings.HasSuffix(path, jlm.Ext) {
		path = jlmOf(t, path)
	}
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	parts := device.ComposedBlock | device.ComposedHead
	ids := m.Vocab.Encode("The capital of France is", true)
	toks := make([]int32, 24)
	for i := range toks {
		toks[i] = int32((int(ids[i%len(ids)])*7 + i) % m.Vocab.Size())
	}
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			ref, _, _ := composedDecode(t, m, nil, dev, ids, toks, parts, true, true, unsplit(), gpu.WithKeptJoins(true))
			made, _, _ := composedDecode(t, m, nil, dev, ids, toks, parts, true, false, gpu.WithKeptJoins(true))
			never, _, _ := composedDecode(t, m, nil, dev, ids, toks, parts, true, false)
			cut, _, _ := composedDecode(t, m, nil, dev, ids, toks, parts, true, false, gpu.WithSplitFault(true))
			// A reorder of the made join's sums that is not the change under
			// test (the whole tier at one lane): how far two benign orders of
			// the same sums sit from one another through the int8 forms.
			lane, _, _ := composedDecode(t, m, nil, dev, ids, toks, parts, true, false, gpu.WithKeptJoins(true), gpu.WithLanes(1))
			// The same two arms with the int8 forms out of the way (ComposedFloat):
			// what separates a benign reordering of the sums from a decomposition
			// that does not compute the norm.
			madeF, _, _ := composedDecode(t, m, nil, dev, ids, toks, parts, true, true, gpu.WithKeptJoins(true))
			neverF, _, _ := composedDecode(t, m, nil, dev, ids, toks, parts, true, true)
			laneF, _, _ := composedDecode(t, m, nil, dev, ids, toks, parts, true, true, gpu.WithKeptJoins(true), gpu.WithLanes(1))
			floatDist := func(arm [][]float32) (med, worst float64) {
				var ds []float64
				for i := 1; i < len(ref); i++ {
					ds = append(ds, logitNMSE(arm[i], ref[i]))
				}
				slices.Sort(ds)
				return ds[len(ds)/2], ds[len(ds)-1]
			}
			fm, fw := floatDist(madeF)
			nfm, nfw := floatDist(neverF)
			lfm, lfw := floatDist(laneF)
			t.Logf("float arms, distance from the float reference (median, worst): made %.3g %.3g, never made %.3g %.3g, one lane %.3g %.3g", fm, fw, nfm, nfw, lfm, lfw)
			if !(fw > 0) || math.IsNaN(nfw) || nfm > bandRatio*max(fm, lfm) || nfw > bandWorst*max(fw, lfw) {
				t.Fatalf("with the int8 forms out of the way the join never made sits %.3g and %.3g from the float reference where the made one sits %.3g and %.3g and a reorder %.3g and %.3g", nfm, nfw, fm, fw, lfm, lfw)
			}
			ratios := func(arm [][]float32) (med, worst float64) {
				var rs []float64
				for i := 1; i < len(ref); i++ {
					e, base := logitNMSE(arm[i], ref[i]), logitNMSE(made[i], ref[i])
					if math.IsNaN(e) || !(base > 0) {
						t.Fatalf("step %d: distances %.3g and %.3g: a degenerate reference proves nothing", i, e, base)
					}
					rs = append(rs, e/base)
				}
				slices.Sort(rs)
				return rs[len(rs)/2], rs[len(rs)-1]
			}
			moved := 0
			for i := range never {
				if !slices.Equal(never[i], made[i]) {
					moved++
				}
			}
			if moved == 0 {
				t.Fatal("the join never made reads the made one's logits at every step: the arm formed the join")
			}
			med, worst := ratios(never)
			lm, lw := ratios(lane)
			// apart is how far an arm sits from the made join's logits, at the
			// median step and at the worst: the same sums through the int8
			// forms, so what any reordering of them reads.
			apart := func(arm [][]float32) (med, worst float64) {
				var ds []float64
				for i := 1; i < len(made); i++ {
					ds = append(ds, logitNMSE(arm[i], made[i]))
				}
				slices.Sort(ds)
				return ds[len(ds)/2], ds[len(ds)-1]
			}
			nm, nw := apart(never)
			bm, bw := apart(lane)
			cm, cw := apart(cut)
			t.Logf("distance from the float reference against the made join's: never made %.3g median and %.3g worst, one lane %.3g and %.3g; "+
				"distance from the made join's logits: never made %.3g and %.3g, one lane %.3g and %.3g, last segments dropped %.3g and %.3g; %d of %d steps differ",
				med, worst, lm, lw, nm, nw, bm, bw, cm, cw, moved, len(never))
			if med > bandRatio {
				t.Fatalf("the join never made is %.3g of the made one's distance from the float reference at the median step, past the band's %.1f", med, bandRatio)
			}
			if nm > bandWorst*bm || nw > bandWorst*bw {
				t.Fatalf("the join never made sits %.3g and %.3g from the made one's logits where a reorder of its sums sits %.3g and %.3g: past %.1fx", nm, nw, bm, bw, bandWorst)
			}
			if cm <= bandWorst*bm && cw <= bandWorst*bw {
				t.Fatalf("with every split's last segment dropped the arm sits %.3g and %.3g from the made one's logits, inside the band: the gate cannot see it", cm, cw)
			}
		})
	}
}
