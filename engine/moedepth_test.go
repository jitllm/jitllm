package engine

import (
	"fmt"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestMixtureDeviceErrorIsAmplification decides by RULE 11c's method whether
// a mixture's card logits, which reach past 2 of a logit from the CPU's when
// every block moves (TestRelocationHasNoDowntime's olmoe arm), are a device
// defect or the model amplifying the reduction-order difference every device
// has, teacher-forced over one chunk of text against the CPU:
//
//   - ONE block on the card, moved in depth: a defect in the block reads the
//     same at every depth, amplification tracks the blocks below it. The last
//     block, with nothing below it, must sit inside mixtureLastBand, and the first
//     must read several times the last.
//   - each depth, and every block on the card, must sit inside moveBand of the
//     blocks from the first one on the card to the last: the band a move of
//     that many blocks is held to.
//
// The violation scales the last block's FFN norm by 1.05 on the CPU arm
// alone, a defect in that block's device wiring at the depth where nothing
// amplifies it, and the last-block bound must catch it.
func TestMixtureDeviceErrorIsAmplification(t *testing.T) {
	models := []string{"olmoe-1b-7b-0924-instruct-Q4_K_M.gguf"}
	if v := os.Getenv("JITLLM_MOEDEPTH_MODELS"); v != "" {
		models = strings.Split(v, ",")
	}
	specs := testdevices.Specs("cuda:0", "vulkan:0", "metal")
	const nctx = 128
	for _, name := range models {
		t.Run(name, func(t *testing.T) {
			path, ok := existingModel(testmodels.Path(name))
			if !ok {
				testmodels.Missing(t, "MODEL MISSING: %s -- this gate proved nothing", name)
			}
			path = jlmOf(t, path)
			c, err := model.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			nl := c.Cfg.NLayer
			toks := c.Vocab.Encode(postNormText, true)
			if c.Layers[nl-1].Vector(jlm.RoleFFNNorm) == nil {
				c.Close()
				t.Fatalf("%s's last block has no FFN norm for the violation to bend", name)
			}
			c.Close()
			if len(toks) < nctx {
				t.Fatalf("the text is %d tokens, under the %d the gate scores", len(toks), nctx)
			}
			// decode runs the chunk teacher-forced on g when it is set, the
			// last block's FFN norm scaled by bend, and returns every
			// position's logits.
			decode := func(g *gpu.GPU, bend float32, opts ...Option) [][]float32 {
				m, err := model.Open(path)
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()
				s := testInstance(t, m, nctx, opts...)
				defer s.Close()
				if g != nil {
					if err := s.SetDevice(g); err != nil {
						t.Fatalf("%v (%s)", err, g.Err())
					}
				}
				if bend != 1 {
					w := m.Layers[nl-1].Vector(jlm.RoleFFNNorm)
					orig := append([]float32(nil), w...)
					for i := range w {
						w[i] *= bend
					}
					defer copy(w, orig)
				}
				var out [][]float32
				for i := range nctx - 1 {
					lg, err := s.Forward(toks[i])
					if err != nil {
						t.Fatal(err)
					}
					out = append(out, append([]float32(nil), lg...))
				}
				return out
			}
			report := func(what string, a, b [][]float32) float64 {
				worst, flips := 0.0, 0
				for i := range b {
					for j := range b[i] {
						d := math.Abs(float64(a[i][j] - b[i][j]))
						if math.IsNaN(d) {
							t.Fatalf("%s: position %d logit %d is %g against %g, not finite", what, i, j, a[i][j], b[i][j])
						}
						worst = max(worst, d)
					}
					if Greedy(a[i]) != Greedy(b[i]) {
						flips++
					}
				}
				t.Logf("%-40s max|dlogit| %.3f, %d of %d argmax(es) differ", what, worst, flips, len(b))
				return worst
			}
			host := decode(nil, 1)
			bent := decode(nil, 1.05)
			onHost := &Place{On: device.CPU}
			for _, spec := range specs {
				t.Run(spec, func(t *testing.T) {
					g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec),
						gpu.WithDeviceTune(gpu.TuneOff)}, testTierOpts(t)...)...)
					if err != nil || g == nil {
						noDevice(t, spec, err)
					}
					defer g.Close()
					one := func(d int) [][]float32 {
						pl := Placement{Strict: true, Blocks: map[int]Place{d: {On: spec}}, Rest: onHost, Head: onHost}
						return decode(g, 1, WithPlacement(pl))
					}
					var at []float64
					depths := []int{0, nl / 4, nl / 2, 3 * nl / 4, nl - 3, nl - 2, nl - 1}
					for _, d := range depths {
						v := report(fmt.Sprintf("%s block %d of %d alone vs CPU", spec, d, nl), one(d), host)
						if b := moveBand(nl - d); v > b {
							t.Errorf("block %d alone reads %.3f from the CPU, past the %.2f band of %d blocks", d, v, b, nl-d)
						}
						at = append(at, v)
					}
					every := Placement{Strict: true, Rest: &Place{On: spec}, Head: onHost}
					whole := report(fmt.Sprintf("%s every block vs CPU", spec), decode(g, 1, WithPlacement(every)), host)
					last, first := at[len(at)-1], at[0]
					if last > mixtureLastBand {
						t.Errorf("the last block alone moves the logits by %.3f, past the %.2f band: with nothing "+
							"below it to amplify, that is the block", last, mixtureLastBand)
					}
					if first < 4*last {
						t.Errorf("block 0 alone reads %.3f against the last block's %.3f: the error does not track "+
							"the depth below the seam, so it is not amplification", first, last)
					}
					if b := moveBand(nl); whole > b {
						t.Errorf("every block on the card reads %.3f from the CPU, past the %.2f band of %d blocks", whole, b, nl)
					}
					v := report(spec+" last block alone vs a bent CPU", one(nl-1), bent)
					if v <= mixtureLastBand {
						t.Errorf("a 5%% error in the last block's FFN norm reads %.3f, inside the %.2f band: "+
							"the gate cannot see a defect in one block", v, mixtureLastBand)
					}
				})
			}
		})
	}
}

// mixtureLastBand is the most one block's reduction order on a card moves a
// mixture's logits by with nothing below it to amplify.
const mixtureLastBand = 0.25

// moveBand is the logit band a card and the CPU are held to when they differ
// from one block to the last, n blocks. A block with nothing below it moves
// a mixture's logits by its reduction order alone; each block below
// amplifies that about threefold until it saturates, within four blocks
// (TestMixtureDeviceErrorIsAmplification).
func moveBand(n int) float64 {
	return min(2.5, mixtureLastBand*math.Pow(3, float64(n-1)))
}
