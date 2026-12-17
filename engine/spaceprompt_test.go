package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestAPromptThroughTheSpaceKeepsTheAnswer: a prompt prefilled on a card
// whose streamed blocks read their experts out of the page space, the CPU
// unlisted, gives the logits the plain banks give, each within the card's
// band of the CPU's, and so do the tokens teacher-forced after it. The
// space's prompt is a call of several rows, every row's selection filled
// into the space at once (cutRun's live rows), where a token is one row.
// synth-hf-ergo and the mixed Qwen3 mixture stream through a space of two
// selections a block; olmoe runs as `jitllm run -devices cuda:0 -vram
// 1200M` does, its space sized by what the budget leaves.
//
// VIOLATION SIGNATURE. A call cut before the first code that reads the
// bank whatever its rows (partForm.split before cutAt), where the form's
// codes alternate by rows (composer.Band: the matrix unit's forms past two
// rows on CUDA): the selection is read back before the codes the call
// launches have written it, and olmoe's prompt of three rows or more comes
// back zero, every logit 0, the tokens after it reading a history the
// prompt never wrote (`jitllm run -devices cuda:0 -vram 1200M`: median 1.4
// of a logit from the CPU's over 154 tokens, the plain banks' 0.29).
func TestAPromptThroughTheSpaceKeepsTheAnswer(t *testing.T) {
	prompt := []int32{2, 7, 11, 19, 23, 31, 37, 43, 47, 53, 59, 61}
	forced := []int32{3, 5, 8, 13, 21, 34, 55, 89}
	for _, name := range append(oneSpaceModels(), "olmoe-1b-7b-0924-instruct-Q4_K_M.gguf") {
		t.Run(name, func(t *testing.T) {
			if _, ok := existingModel(testmodels.Path(name)); !ok {
				testmodels.Missing(t, "MODEL MISSING: %s", name)
			}
			path := jlmOf(t, testmodels.Path(name))
			m, err := model.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			olmoe := m.Cfg.NExpert > 32
			cpu := spacePromptArm(t, m, "", prompt, forced, nil, false)
			for _, spec := range testdevices.Specs("cuda:0") {
				t.Run(spec, func(t *testing.T) {
					space, plain := streamedSpace(2*splitSlots(m)), streamedSpace(-1)
					if olmoe {
						b := gpu.WithBudget(sched.Bytes(1200 << 20))
						space = []gpu.Option{b}
						plain = []gpu.Option{b, gpu.WithConfig(func(c *gpu.Config) { c.SpacePages = -1 })}
					}
					p := spacePromptArm(t, m, spec, prompt, forced, plain, false)
					s := spacePromptArm(t, m, spec, prompt, forced, space, true)
					for i := range cpu {
						ep, es := logitNMSE(p[i], cpu[i]), logitNMSE(s[i], cpu[i])
						t.Logf("row %d: plain banks %.3e from the CPU, the space %.3e", i, ep, es)
						switch {
						case !(ep <= cardBand):
							t.Fatalf("row %d: the plain banks' logits %.3e NMSE from the CPU's (bound %.0e)", i, ep, cardBand)
						case !(es <= cardBand):
							t.Fatalf("row %d (0 the prompt's): the space's logits %.3e NMSE from the CPU's, the plain banks' %.3e (bound %.0e)", i, es, ep, cardBand)
						}
					}
				})
			}
		})
	}
}

// spacePromptArm is the prompt's last logits and each forced token's, on
// spec with every block on the card and its mixture blocks streamed (opts),
// or on the CPU for spec "". inSpace says every streamed block must be in
// the page space, and none for false.
func spacePromptArm(t *testing.T, m *model.Model, spec string, prompt, forced []int32, opts []gpu.Option, inSpace bool) [][]float32 {
	t.Helper()
	n := len(prompt) + len(forced) + 8
	io := []Option{WithKVF16(false)}
	var g *gpu.GPU
	if spec != "" {
		var err error
		if g, err = openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff)}, opts...)...); err != nil || g == nil {
			noDevice(t, spec, err)
		}
		defer g.Close()
		io = append(io, WithDevices(spec))
	}
	s := testInstance(t, m, n, io...)
	defer s.Close()
	if g != nil {
		if err := s.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		st := g.Stats()
		if s.GPULayers() != m.Cfg.NLayer || st.Streaming != mixtureBlocks(m) {
			t.Fatalf("%d of %d blocks on %s, %d of %d mixture blocks streaming (%s)",
				s.GPULayers(), m.Cfg.NLayer, spec, st.Streaming, mixtureBlocks(m), declinesOf(st))
		}
		t.Logf("%s: %d streaming block(s), %d in the space of %d sheet(s)", spec, st.Streaming, st.SpaceBlocks, st.StreamCacheSize)
		want := 0
		if inSpace {
			want = st.Streaming
		}
		if st.SpaceBlocks != want {
			t.Fatalf("%d of %d streaming blocks in the page space, want %d: the arm under test was not selected", st.SpaceBlocks, st.Streaming, want)
		}
	}
	l, err := s.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	finite(t, "Prefill", l)
	out := [][]float32{append([]float32(nil), l...)}
	for _, id := range forced {
		if l, err = s.Forward(id); err != nil {
			t.Fatal(err)
		}
		finite(t, "Forward", l)
		out = append(out, append([]float32(nil), l...))
	}
	return out
}
