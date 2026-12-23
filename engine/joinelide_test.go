package engine

import (
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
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
	parts := nn.ComposedBlock | nn.ComposedHead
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
			t.Logf("the join never made: median %.3g and worst %.3g of the made one's distance from the float reference; %d of %d steps differ; one lane, the made join reordered: %.3g and %.3g", med, worst, moved, len(never), lm, lw)
			if med > bandRatio || worst > max(bandWorst, 1.5*lw) {
				t.Fatalf("the join never made is %.3g (median) and %.3g (worst) of the made one's distance, past the band's %.1f and %.1f (a benign reorder reads %.3g)", med, worst, bandRatio, bandWorst, lw)
			}
			if cm, cw := ratios(cut); cm <= bandRatio && cw <= bandWorst {
				t.Fatalf("with every split's last segment dropped the arm is %.3g and %.3g of the made one's distance, inside the band: the gate cannot see it", cm, cw)
			}
		})
	}
}
