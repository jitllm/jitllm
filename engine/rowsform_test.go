//go:build amd64 || arm64

package engine

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestAPromptRunARowAtATimeIsNamed holds the CPU device to saying which of
// its blocks ran a prompt a row at a time. A linear block whose form of
// several rows the composer refused runs its prompt rows through the form of
// one (Lanes.recRows), which no rate shows; the refusal is the account's
// RowsDeclined, so every linear block stepped is one it names, with what
// refused it, and every one it does not name ran whole.
func TestAPromptRunARowAtATimeIsNamed(t *testing.T) {
	const prompt = "The capital of France is Paris and the history of Europe is long. In 1789 the revolution began."
	for _, name := range []string{"synth-qwen4exp.gguf", "synth-qwen35moe-hybrid-mtp-q8_0.gguf", "qwen35/Qwen3.5-0.8B-Q4_K_M.gguf"} {
		t.Run(name, func(t *testing.T) {
			m, err := model.Open(jlmOf(t, testmodels.Path(name)))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			linear := 0
			for li := range m.Cfg.NLayer {
				if m.Cfg.LayerKind(li).Recurrent() {
					linear++
				}
			}
			if linear == 0 {
				t.Fatalf("%s has no linear block", name)
			}
			toks := m.Vocab.Encode(prompt, true)
			s := testInstance(t, m, len(toks)+1, WithDevices("cpu"))
			defer s.Close()
			if _, err := s.Prefill(toks); err != nil {
				t.Fatal(err)
			}
			a := s.Account(device.CPU)
			declined := 0
			for _, d := range a.RowsDeclined {
				if !m.Cfg.LayerKind(d.Block).Recurrent() {
					continue
				}
				declined++
				t.Logf("block %d: %v: %v", d.Block, d.Why, d.Err)
				if d.Why == device.DeclineServes || d.Err == nil {
					t.Errorf("block %d has no form of several rows and says nothing of why: %v, %v", d.Block, d.Why, d.Err)
				}
			}
			if a.Steps.Stepped != declined || a.Steps.Whole != linear-declined {
				t.Fatalf("%d linear blocks stepped a row at a time and %d ran whole, with %d of %d named as having no form of several rows",
					a.Steps.Stepped, a.Steps.Whole, declined, linear)
			}
			t.Logf("%d of %d linear blocks named as declined, %d whole", declined, linear, a.Steps.Whole)
		})
	}
}

// TestARoutedPromptRowRunAloneIsAPromptRow holds a routing trace's Step flag
// to its contract, a decode step's call rather than a prompt's: a prompt row
// a linear block runs alone (its recurrent state marked, which keeps its
// rows from running as one form) is traced as a prompt row at its position,
// and only the decode steps are flagged. The flag was the call's row count,
// which labelled such a prompt's rows decode steps.
func TestARoutedPromptRowRunAloneIsAPromptRow(t *testing.T) {
	const prompt = "The capital of France is Paris and the history of Europe is long. In 1789 the revolution began."
	const n = 4
	m, err := model.Open(jlmOf(t, testmodels.Path("synth-qwen35moe-hybrid-mtp-q8_0.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	toks := m.Vocab.Encode(prompt, true)
	var calls []routedCall
	s := testInstance(t, m, len(toks)+n+1, WithDevices("cpu"), WithRouteTrace(func(r *cpudev.Routed) {
		calls = append(calls, routedCall{li: r.Li, k: r.K, step: r.Step, pos: slices.Clone(r.Pos), picks: slices.Clone(r.Picks[:r.N*r.K])})
	}))
	defer s.Close()
	// A marked recurrent state keeps the linear blocks' rows from running as
	// one form: the prompt's rows run one at a time.
	s.recMarkAll()
	lg, err := s.Prefill(toks)
	if err != nil {
		t.Fatal(err)
	}
	if stepped := s.Account(device.CPU).Steps.Stepped; stepped == 0 {
		t.Fatal("no linear block ran its prompt a row at a time: the configuration this gate is about was not run")
	}
	for range n {
		if lg, err = s.Forward(Greedy(lg)); err != nil {
			t.Fatal(err)
		}
	}
	prompts, steps := map[int][]uint32{}, 0
	for _, c := range calls {
		switch {
		case c.step:
			steps++
			if len(c.pos) != 1 || int(c.pos[0]) < len(toks) {
				t.Fatalf("block %d: a call at positions %v is flagged a decode step, the prompt being %d rows", c.li, c.pos, len(toks))
			}
		default:
			prompts[c.li] = append(prompts[c.li], c.pos...)
		}
	}
	if len(prompts) == 0 || steps != n*len(prompts) {
		t.Fatalf("%d decode calls traced over %d mixture blocks, want %d steps of each", steps, len(prompts), n)
	}
	want := make([]uint32, len(toks))
	for i := range want {
		want[i] = uint32(i)
	}
	for li, p := range prompts {
		slices.Sort(p)
		if !slices.Equal(p, want) {
			t.Fatalf("block %d's prompt rows traced at %v, not 0..%d", li, p, len(toks)-1)
		}
	}
}
