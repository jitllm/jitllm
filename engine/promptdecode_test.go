package engine

import (
	"fmt"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestDecodeFollowsACardPrompt: a decode after a prompt the card ran
// through its page space reads the history and the pages that prompt left
// as the CPU does. synth-hf-ergo, every block on the card, a space of one
// selection a block, the rates stated so the host runs the decode's misses:
// a 64-token prompt through Prefill, then 48 tokens against the CPU's.
//
//   - exact: the card's matrix-unit kernels off (Config.NoMMA), so the
//     prompt's history is the CPU's to f32 rounding: every position within
//     the card's band and the same greedy id.
//   - matrix: the shipping kernels. Their binary16 operands leave the
//     history about 1e-4 NMSE from the CPU's, which on this fixture flips a
//     mixture selection at one decode step (0.22 NMSE there on a V100's
//     CUDA, 5e-4 at the next; the CPU flips the same way under an f16
//     history; positions 9 and 27 on a V100). Every position holds the
//     band except where the card's own selection (gpu.WithSelectionTrace,
//     every block of every step) differs from the CPU's; each such step
//     is counted and named, and at most one in eight may be one.
//
// VIOLATION SIGNATURE. TestDecodeFollowsACardPromptDiscriminates (the
// jitllmfault build): a prompt chunk writing its last row's key at another
// position (gpu.Faults "promptpos") leaves both arms' bars.
func TestDecodeFollowsACardPrompt(t *testing.T) {
	path := jlmOf(t, testmodels.Path("synth-hf-ergo"))
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) {
			m, err := model.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			t.Run("exact", func(t *testing.T) {
				for _, r := range decodeAfterACardPrompt(t, m, spec, true, nil) {
					if !r.agrees() {
						t.Fatalf("pos %d: the card's greedy id %d, the CPU's %d; logits %.3e NMSE from the CPU's (bound %.0e)", r.pos, r.card, r.cpu, r.nmse, cardBand)
					}
				}
			})
			t.Run("matrix", func(t *testing.T) {
				if err := coherentBesideFlips(t, decodeAfterACardPrompt(t, m, spec, false, nil)); err != nil {
					t.Fatal(err)
				}
			})
		})
	}
}

// promptDecodeStep is one decode position's comparison with the CPU: the
// logits' NMSE, both greedy ids, and the blocks whose selection the card
// read back differently from the CPU's ("" for none).
type promptDecodeStep struct {
	pos       int
	nmse      float64
	card, cpu int32
	flip      string
}

// coherentBesideFlips is nil where every position holds the card's band
// but those where the card selected other experts than the CPU, each
// counted and named, and those are at most one in eight.
func coherentBesideFlips(t *testing.T, rs []promptDecodeStep) error {
	flips := 0
	for _, r := range rs {
		switch {
		case r.agrees():
		case r.flip != "":
			flips++
			t.Logf("pos %d: %.3e NMSE, greedy %d against %d, where the card's selection differs from the CPU's:%s", r.pos, r.nmse, r.card, r.cpu, r.flip)
		default:
			return fmt.Errorf("pos %d: the card's greedy id %d, the CPU's %d; logits %.3e NMSE from the CPU's (bound %.0e), and the card selected the CPU's experts at every block", r.pos, r.card, r.cpu, r.nmse, cardBand)
		}
	}
	t.Logf("%d of %d positions outside the band, each at a selection the card made differently", flips, len(rs))
	if flips > len(rs)/8 {
		return fmt.Errorf("%d of %d positions left the band at a different selection: more than the history's rounding flips", flips, len(rs))
	}
	return nil
}

func (r promptDecodeStep) agrees() bool { return r.card == r.cpu && r.nmse <= cardBand }

// decodeAfterACardPrompt runs TestDecodeFollowsACardPrompt's prompt and
// decode on the CPU and on spec, the matrix-unit kernels off where exact,
// arm called once the card holds the blocks.
func decodeAfterACardPrompt(t *testing.T, m *model.Model, spec string, exact bool, arm func(), opts ...gpu.Option) []promptDecodeStep {
	mix := mixtureBlocks(m)
	if k, e := m.Cfg.NExpertUsed, m.Cfg.NExpert; k < 2 || e <= k || mix < 2 {
		t.Fatalf("the fixture routes %d of %d experts over %d mixture blocks; the gate needs a selection of two or more, fewer than the experts, over two blocks", k, e, mix)
	}
	prompt := make([]int32, 64)
	for i := range prompt {
		prompt[i] = []int32{3, 11}[i%2]
	}
	ids := make([]int32, 48)
	for i := range ids {
		ids[i] = []int32{5, 17, 29}[i%3]
	}
	maxSeq := len(prompt) + len(ids) + 8
	cpuSel := map[[2]int][]uint32{}
	route := func(r *device.Routed) {
		for row := range r.N {
			if r.Step {
				cpuSel[[2]int{int(r.Pos[row]) - len(prompt), r.Li}] = sortedPicks(r.Picks[row*r.K : (row+1)*r.K])
			}
		}
	}
	cpu := func() [][]float32 {
		s := testInstance(t, m, maxSeq, WithKVF16(false), WithRouteTrace(route))
		defer s.Close()
		if _, err := s.Prefill(prompt); err != nil {
			t.Fatal(err)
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
	slots := splitSlots(m)
	step := -1
	cardSel := map[[2]int][]uint32{}
	trace := func(li, rows int, sel []uint32) {
		if step >= 0 && rows == 1 {
			cardSel[[2]int{step, li}] = sortedPicks(sel)
		}
	}
	opts = append(append([]gpu.Option{gpu.WithDevices(spec), gpu.WithMissRates(1e9, 2e9), gpu.WithDeviceTune(gpu.TuneOff), gpu.WithSelectionTrace(trace)},
		streamedSpace(slots)...), opts...)
	if exact {
		opts = append(opts, gpu.WithConfig(func(c *gpu.Config) { c.NoMMA = true }))
	}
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
	if st := g.Stats(); s.GPULayers() != m.Cfg.NLayer || st.Streaming != mix || st.SpaceBlocks != mix || st.StreamCacheSize != slots {
		t.Fatalf("%d of %d blocks on %s, %d of %d mixture blocks streaming, %d in a space of %d sheets (want %d): the configuration under test was not selected (%s)",
			s.GPULayers(), m.Cfg.NLayer, spec, st.Streaming, mix, st.SpaceBlocks, st.StreamCacheSize, slots, declinesOf(st))
	}
	if arm != nil {
		arm()
	}
	if _, err := s.Prefill(prompt); err != nil {
		t.Fatalf("the prompt: %v (%s)", err, g.Err())
	}
	pr := g.Stats()
	out := make([]promptDecodeStep, len(ids))
	for p, id := range ids {
		step = p
		l, err := s.Forward(id)
		if err != nil {
			t.Fatalf("pos %d: %v (%s)", p, err, g.Err())
		}
		out[p] = promptDecodeStep{pos: p, nmse: logitNMSE(l, cpu[p]), card: Greedy(l), cpu: Greedy(cpu[p])}
	}
	read, differ := 0, 0
	for k, c := range cardSel {
		read++
		if w := cpuSel[k]; !slices.Equal(c, w) {
			differ++
			out[k[0]].flip += fmt.Sprintf(" block %d %v against %v", k[1], c, w)
		}
	}
	st := g.Stats()
	hits, hosted := st.SplitHits-pr.SplitHits, st.MissHosted[0]-pr.MissHosted[0]
	t.Logf("the prompt: %d steps missed the space; the decode: %d selections on the card, %d steps' misses on the host; %d block selections read back, %d differ from the CPU's",
		pr.MissUploads[1]+pr.MissHosted[1], hits, hosted, read, differ)
	if pr.MissUploads[1]+pr.MissHosted[1] == 0 || hits == 0 || hosted == 0 || read != len(ids)*mix {
		t.Fatalf("the prompt missed the space in %d steps; the decode ran %d selections on the card and %d steps' misses on the host, and read back %d of its %d block selections: the paths under test did not run",
			pr.MissUploads[1]+pr.MissHosted[1], hits, hosted, read, len(ids)*mix)
	}
	return out
}

func sortedPicks(p []uint32) []uint32 {
	s := slices.Clone(p)
	slices.Sort(s)
	return s
}
