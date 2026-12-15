package engine

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestDecodeTokenIsOneSubmission holds a warm decode token, every block and
// the head on one CUDA card, to one submission: one recording replayed, no
// kernel launched outside it, and nothing read back but the answer -- the
// logits where the caller asks for them, the token alone where it asks for
// that. Each driver call is a crossing a sandbox charges for (an ioctl each),
// so a token cut into submissions pays per cut even where the card would not
// notice; and a count does not depend on the clock (RULE 1).
//
// A token is stepped as Forward and ForwardGreedy step it, and as the
// server's decode group of one steps it (StepJoint), a ragged step of one
// row; the joint step's logits are held to Forward's.
//
// The models cover a dense model, mixtures whose routing stays on the card,
// and blocks at more than one geometry -- a hybrid's linear and attention
// blocks, and models whose sliding and global blocks attend at their own
// widths, one with per-layer inputs and one a mixture -- which each run in a
// scratch set of their own (geomsets.go).
func TestDecodeTokenIsOneSubmission(t *testing.T) {
	names := []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "olmoe-1b-7b-0924-instruct-Q4_K_M.gguf",
		"qwen35/Qwen3.5-0.8B-Q4_K_M.gguf", "synth-qwen35moe-hybrid-mtp.gguf", "synth-gemma4.gguf", "synth-gemma4-e.gguf",
		"synth-gemma4-moe.gguf"}
	resident := WithPageBudget(sched.Bytes(1 << 40))
	for _, name := range names {
		t.Run(name, func(t *testing.T) {
			p := testmodels.Path(name)
			m, err := model.Open(jlmOf(t, p))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			for _, spec := range testdevices.Specs("cuda") {
				if !strings.HasPrefix(spec, "cuda") {
					continue
				}
				t.Run(spec, func(t *testing.T) {
					g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec)}, testTierOpts(t)...)...)
					if err != nil || g == nil {
						noDevice(t, spec, err)
					}
					defer g.Close()
					var ref []float32
					for _, joint := range []bool{false, true} {
						for _, greedy := range []bool{false, true} {
							t.Run(fmt.Sprintf("joint-%t/greedy-%t", joint, greedy), func(t *testing.T) {
								lg := tokenSubmits(t, m, g, joint, greedy, resident)
								switch {
								case greedy:
								case !joint:
									ref = lg
								case ref == nil:
									t.Fatal("Forward's arm left no logits to hold the joint step's to")
								default:
									// The ragged step's forms are not decode's, so the two
									// agree within the reduction-order band, not to the bit.
									if n, worst := nmseOf(lg, ref); math.IsNaN(n) || n > 1e-2 {
										t.Errorf("the joint step's logits against Forward's: NMSE %.3g, worst %.3g", n, worst)
									}
								}
							})
						}
					}
				})
			}
		})
	}
}

// tokenSubmits runs a warm window of decode tokens on g and fails a token
// that is more than one submission, launches outside its recording, or reads
// back more than its answer. joint steps the token as the server's decode
// group of one does (StepJoint), and Forward or ForwardGreedy otherwise. It
// returns the window's last logits, nil for a greedy arm.
func tokenSubmits(t *testing.T, m *model.Model, g *gpu.GPU, joint, greedy bool, opts ...Option) []float32 {
	t.Helper()
	// Inside one score grain past the first, as decodeAllocs' window: the
	// recording is the one the warm-up captured.
	const warm, n = 160, 32
	s := testInstance(t, m, warm+n+8, opts...)
	defer s.Close()
	if err := s.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if s.GPULayers() != m.Cfg.NLayer {
		t.Skipf("%d of %d blocks on the card (%s): the gate measures a token every block of which is there",
			s.GPULayers(), m.Cfg.NLayer, declinesOf(g.Stats()))
	}
	runs, tok := make([]Run, 1), make([]int32, 1)
	out := make([][]float32, 0, 1)
	var last []float32
	step := func(i int) {
		var err error
		switch {
		case joint:
			tok[0] = int32(5 + i%64)
			runs[0] = Run{Instance: s, Tokens: tok, Logits: true, Argmax: greedy}
			var lg [][]float32
			if lg, err = StepJoint(runs, out); err == nil {
				last = lg[0]
			}
		case greedy:
			_, err = s.ForwardGreedy(int32(5 + i%64))
		default:
			last, err = s.Forward(int32(5 + i%64))
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	for i := range warm {
		step(i)
	}
	if err := prefaultExperts(s); err != nil {
		t.Fatal(err)
	}
	ctr := g.Counters()
	st0, d0 := g.Stats(), ctr.DriverCalls()
	r0, b0 := ctr.HostReads()
	for i := range n {
		step(warm + i)
	}
	st1, d1 := g.Stats(), ctr.DriverCalls()
	r1, b1 := ctr.HostReads()
	// A joint step's head is its rows' (RowsSteps), a token's its own.
	if on := st1.Heads - st0.Heads + st1.RowsSteps - st0.RowsSteps; s.GPULayers() != m.Cfg.NLayer || on == 0 {
		t.Fatalf("%d of %d blocks on the card after the window, %d steps on it (%s): the window measured the host",
			s.GPULayers(), m.Cfg.NLayer, on, declinesOf(st1))
	}
	per := func(a, b int64) float64 { return float64(b-a) / n }
	subs := per(int64(st0.Submits), int64(st1.Submits))
	reads := per(int64(r0), int64(r1))
	bytes := per(int64(b0), int64(b1))
	t.Logf("a warm token on %s: %.2f submission(s), %.2f replay(s), %.2f launch(es) outside one, %.2f write(s) in %.2f copies, %.2f sync(s), "+
		"%.2f read(s) of %.0f bytes, %d capture(s) over %d tokens",
		g.Name(), subs, per(d0.Replays, d1.Replays), per(d0.Launches, d1.Launches), per(d0.Writes, d1.Writes),
		per(d0.Copies, d1.Copies), per(d0.Syncs, d1.Syncs), reads, bytes, st1.Captures-st0.Captures, n)
	if subs != 1 {
		t.Errorf("%.2f submissions a token: the token is cut", subs)
	}
	// A queue that batches sends a token's writes as one copy, unless one
	// meets a place the token wrote already.
	if w, c := per(d0.Writes, d1.Writes), per(d0.Copies, d1.Copies); c > 1 && c != w {
		t.Errorf("%.2f writes a token in %.2f copies: a write met one the token made before it", w, c)
	}
	if r := per(d0.Replays, d1.Replays); r != 1 {
		t.Errorf("%.2f recordings replayed a token, want one", r)
	}
	if l := d1.Launches - d0.Launches; l != 0 {
		t.Errorf("%d kernel(s) launched outside the recording over %d tokens", l, n)
	}
	if s := per(d0.Syncs, d1.Syncs); s != 0 {
		t.Errorf("%.2f syncs a token beside its read", s)
	}
	// The answer: the logits, or the token where the caller takes the
	// largest; a joint step reads its rows' tokens beside their logits,
	// since a step's other rows may take theirs alone.
	wantReads, want := 1.0, float64(4*m.Cfg.NVocab)
	switch {
	case greedy:
		want = 4
	case joint:
		wantReads, want = 2, want+4
	}
	if reads != wantReads {
		t.Errorf("%.2f reads a token, want %.0f: the answer", reads, wantReads)
	}
	if bytes != want {
		t.Errorf("%.0f bytes read a token, want %.0f", bytes, want)
	}
	if c := st1.Captures - st0.Captures; c != 0 {
		t.Errorf("%d capture(s) in the window: it measured a re-recording", c)
	}
	if greedy {
		return nil
	}
	return slices.Clone(last)
}
