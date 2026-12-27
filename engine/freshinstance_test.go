package engine

import (
	"math"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// TestAFreshInstanceAnswersAlike holds an answer to its placement and its
// input alone: one prompt and one teacher-forced token sequence in a fresh
// instance, twenty times over, every logit the first instance's bit for bit --
// on the CPU, and with every block and the head on a card, the split tuner
// pinned (RULE 11c). A launch whose workgroups read a buffer others of the
// same launch write answers by the order they ran in, which a gate holding a
// run to a band does not see: mamba-130m's head on a card read its split
// combine's planes while writing them, and TestBlocksMoveBetweenDevices's
// control and its moved run parted at the fourth token, before any move.
//
// The violation: one instance whose recurrent blocks all step the first's
// state on the CPU (cpuFaultRec), which must part from the first.
func TestAFreshInstanceAnswersAlike(t *testing.T) {
	const fresh, ntok = 20, 12
	for _, name := range []string{"mamba/mamba-130m-hf.Q8_0.gguf", "falconh1/Falcon-H1-0.5B-Instruct-Q4_K_M.gguf"} {
		t.Run(name+"/cpu", func(t *testing.T) {
			m := openFresh(t, name)
			inst := func() *Instance { return testInstance(t, m, freshSeq(m, ntok)) }
			ran := func(st *Instance) {
				served, declined := st.Account(nn.CPU).Steps.Of(nn.ComposedBlock)
				for i, n := range declined {
					if n > 0 {
						t.Fatalf("%d block steps declined: %s", n, nn.DeclineName(i))
					}
				}
				if want := ntok * m.Cfg.NLayer; served < want {
					t.Fatalf("the CPU served %d block steps, want at least %d", served, want)
				}
			}
			if n := freshParts(t, m, ntok, fresh, inst, ran, cpuFaultNone); n != 0 {
				t.Fatalf("%d of %d fresh instances on the CPU part from the first", n, fresh)
			}
			if n := freshParts(t, m, ntok, 1, inst, ran, cpuFaultRec); n != 1 {
				t.Fatal("an instance whose recurrent blocks step the first's state answers as the first: the gate cannot see an instance part")
			}
		})
		t.Run(name+"/card", func(t *testing.T) {
			a := testdevices.Take(t, 1, "cuda:0")[0]
			g, err := openGPU(t, gpu.WithDevices(a), gpu.WithDeviceTune(gpu.TuneOff))
			if err != nil || g == nil {
				noDevice(t, a, err)
			}
			defer g.Close()
			m := openFresh(t, name)
			inst := func() *Instance {
				st := testInstance(t, m, freshSeq(m, ntok), WithPlacement(Placement{Rest: &Place{On: a}, Head: &Place{On: a}}))
				if err := st.SetDevice(g); err != nil {
					t.Fatal(err)
				}
				if got := len(st.placedOn(a)); got != m.Cfg.NLayer {
					t.Fatalf("%s took %d of %d blocks", a, got, m.Cfg.NLayer)
				}
				return st
			}
			if n := freshParts(t, m, ntok, fresh, inst, nil, cpuFaultNone); n != 0 {
				t.Fatalf("%d of %d fresh instances on %s part from the first", n, fresh, a)
			}
			composedRan(t, composedParts, nil, g)
			if n, d := g.Stats().ServedPart(nn.ComposedHead); n == 0 || d != 0 {
				t.Fatalf("the composer served %d head steps and declined %d: the head was not the composer's", n, d)
			}
		})
	}
}

func openFresh(t *testing.T, name string) *model.Model {
	t.Helper()
	m, err := model.Open(jlmOf(t, testmodels.Path(name)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

func freshPrompt(m *model.Model) []int32 {
	return m.Vocab.Encode("The capital of France is a city that", true)
}

func freshSeq(m *model.Model, ntok int) int { return len(freshPrompt(m)) + ntok + 1 }

// freshRun prefills the prompt in a new instance, its CPU device running
// fault f, and feeds ids (nil: its own greedy picks); it returns the tokens
// fed and the logits before each. after, when set, reads the instance once
// it has run.
func freshRun(t *testing.T, m *model.Model, ntok int, inst func() *Instance, after func(*Instance), f cpuFault, ids []int32) ([]int32, [][]float32) {
	t.Helper()
	st := inst()
	defer st.Close()
	if f != cpuFaultNone {
		setFault(st, f)
	}
	logits, err := st.Prefill(freshPrompt(m))
	if err != nil {
		t.Fatal(err)
	}
	var out []int32
	var lg [][]float32
	for i := range ntok {
		lg = append(lg, append([]float32(nil), logits...))
		next := Greedy(logits)
		if ids != nil {
			next = ids[i]
		}
		out = append(out, next)
		if logits, err = st.Forward(next); err != nil {
			t.Fatal(err)
		}
	}
	if after != nil {
		after(st)
	}
	return out, lg
}

// freshParts runs a first instance, then n more with fault f, and counts
// those whose logits differ from the first's anywhere.
func freshParts(t *testing.T, m *model.Model, ntok, n int, inst func() *Instance, after func(*Instance), f cpuFault) int {
	t.Helper()
	ids, first := freshRun(t, m, ntok, inst, after, cpuFaultNone, nil)
	parted := 0
	for r := range n {
		_, got := freshRun(t, m, ntok, inst, after, f, ids)
		for i := range first {
			var worst float64
			for j, v := range first[i] {
				worst = max(worst, math.Abs(float64(v-got[i][j])))
			}
			if worst != 0 || math.IsNaN(worst) {
				t.Logf("instance %d: token %d differs from the first by %g", r+1, i, worst)
				parted++
				break
			}
		}
	}
	return parted
}
