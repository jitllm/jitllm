package engine

import (
	"context"
	"fmt"
	"math"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestEmbedStepsMatchAlone holds a request's inputs embedded as rows of
// routed steps across sessions (Embedder.EmbedSteps) to each input embedded
// alone on the same instance: on a card with every block placed, within the
// band its Q8_0 file's device arms are held to (embedDevCosQuant: an input
// of a few rows alone and the same input among a step's reads 0.99955 on a
// V100, where its F16 file reads 0.9999993), the steps counted (RoutedStepRows) so a run that fell back
// to one input after another fails; on the CPU, where no step is taken,
// bit for bit. The violation is the step's rows pooled at another run's
// offset (embedRows.pool), which swaps the inputs' vectors.
func TestEmbedStepsMatchAlone(t *testing.T) {
	path := jlmOf(t, testmodels.Path("embed/qwen3-embedding-0.6b.gguf"))
	m := openEmbedding(t, path)
	defer m.Close()
	var ids [][]int32
	for k := range 3 {
		for _, s := range embedPrincipleTexts() {
			ids = append(ids, m.EmbedIDs(fmt.Sprintf("%d: %s", k, s)))
		}
	}
	arm := func(t *testing.T, g *gpu.GPU) (alone, steps [][]float32, rows int64, opens int) {
		in, err := NewInstance(m, min(m.Cfg.NCtx, model.EmbedMaxSeq), WithKVF16(false))
		if err != nil {
			t.Fatal(err)
		}
		if g != nil {
			if err := in.SetDeviceLayers(g, -1); err != nil {
				t.Fatal(err)
			}
			if in.GPULayers() != m.Cfg.NLayer {
				t.Fatalf("%d of %d blocks on the card", in.GPULayers(), m.Cfg.NLayer)
			}
		}
		pool := NewPool()
		defer pool.Close()
		if err := pool.Serve(in, 0); err != nil {
			in.Close()
			t.Fatal(err)
		}
		e, err := EmbedderFor(m)
		if err != nil {
			t.Fatal(err)
		}
		sess := make([]*Session, 4)
		for k := range sess {
			if sess[k], err = pool.NewSession(e.MaxTokens()); err != nil {
				t.Fatal(err)
			}
			defer sess[k].Close()
		}
		if err := sess[0].Run(context.Background(), PhasePrefill, func(in *Instance) error {
			e.Use(in)
			for _, x := range ids {
				alone = append(alone, embedOne(t, e, x))
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		for _, s := range sess {
			if err := s.Acquire(context.Background(), PhasePrefill); err != nil {
				t.Fatal(err)
			}
		}
		r0 := in.RoutedStepRows()
		steps = make([][]float32, len(ids))
		if err := e.EmbedSteps(sess, ids, NormUnit, steps); err != nil {
			t.Fatal(err)
		}
		return alone, steps, in.RoutedStepRows() - r0, e.StepSessions(in, ids)
	}
	t.Run("cpu", func(t *testing.T) {
		alone, steps, rows, opens := arm(t, nil)
		if rows != 0 {
			t.Fatalf("%d rows stepped across sessions on the CPU, which saves no pass there", rows)
		}
		if opens != 1 {
			t.Fatalf("StepSessions asks %d sessions on the CPU, where every input runs alone", opens)
		}
		sameVectors(t, "embedded on the CPU", alone, steps)
	})
	ran := 0
	for _, spec := range stepDevices() {
		g, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil || g == nil {
			t.Logf("%s: not present (%v)", spec, err)
			continue
		}
		ran++
		t.Run(spec, func(t *testing.T) {
			defer g.Close()
			alone, steps, rows, opens := arm(t, g)
			if rows == 0 {
				t.Fatal("no rows stepped across sessions: every input ran alone, so nothing was compared")
			}
			if n := StepSequences(ids); opens != n || n < 2 {
				t.Fatalf("StepSessions asks %d sessions on the card, where a step holds %d inputs", opens, n)
			}
			worst := 1.0
			for i := range alone {
				c := cos32(alone[i], steps[i])
				worst = min(worst, c)
				if c < embedDevCosQuant {
					t.Errorf("input %d: cosine %.8f to its vector alone, below %.8f", i, c, embedDevCosQuant)
				}
			}
			t.Logf("%d inputs, %d rows stepped across sessions, worst cosine %.8f", len(ids), rows, worst)
		})
	}
	if ran == 0 {
		t.Log("no card present: the CPU arm alone ran")
	}
}

// cos32 is the cosine of a and b.
func cos32(a, b []float32) float64 {
	var ab, aa, bb float64
	for i := range a {
		ab += float64(a[i]) * float64(b[i])
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
	}
	return ab / math.Sqrt(aa*bb)
}

// TestStepSequencesFollowsTheStepRows: the sessions a request's inputs use
// are as many as a step's rows hold, the grouping EmbedSteps takes.
func TestStepSequencesFollowsTheStepRows(t *testing.T) {
	ones := func(n, w int) [][]int32 {
		s := make([][]int32, n)
		for i := range s {
			s[i] = make([]int32, w)
		}
		return s
	}
	for _, c := range []struct {
		name string
		seqs [][]int32
		want int
	}{
		{"none", nil, 0},
		{"one", ones(1, 3), 1},
		{"forty single tokens", ones(40, 1), 40},
		{"past a step of single tokens", ones(MaxStepRows+3, 1), MaxStepRows},
		{"each past half a step", ones(4, MaxStepRows/2+1), 1},
		{"a step's quarters", ones(9, MaxStepRows/4), 4},
		{"one wider than a step leads", append(ones(1, MaxStepRows+1), ones(2, 1)...), 2},
	} {
		if got := StepSequences(c.seqs); got != c.want {
			t.Errorf("%s: %d sequences a step, want %d", c.name, got, c.want)
		}
	}
}
