package engine

import (
	"context"
	"fmt"
	"math"
	"runtime"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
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
			if k == 0 {
				sess[k], err = pool.NewSession(e.MaxTokens())
			} else {
				sess[k], err = pool.NewRowSession(min(e.MaxTokens(), nn.MaxDevicePrefillChunk))
			}
			if err != nil {
				t.Fatal(err)
			}
			defer sess[k].Close()
		}
		if err := sess[1].Run(context.Background(), PhasePrefill, func(*Instance) error { return nil }); err == nil {
			t.Fatal("a session holding no logits ran as a session that leaves them")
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

// TestEmbedRowSessionsHoldNoLogits: the sessions a request's one-token
// inputs take as rows of a step (NewRowSession) hold no logits, so their
// heap is less than a vocabulary's logits each where a session opened by
// NewSession holds them, and a step's run refuses one. On each card a step
// holds no more sessions than the card has room for a page of history each
// (StepSessions), and the device ledger is logged after the inputs are
// embedded through 32 sessions. The violation, row sessions opened with
// logits, fails the heap bound.
func TestEmbedRowSessionsHoldNoLogits(t *testing.T) {
	path := jlmOf(t, testmodels.Path("embed/qwen3-embedding-0.6b.gguf"))
	m := openEmbedding(t, path)
	defer m.Close()
	e, err := EmbedderFor(m)
	if err != nil {
		t.Fatal(err)
	}
	tok := m.EmbedIDs("salt")
	seqs := make([][]int32, nn.MaxDevicePrefillChunk)
	for i := range seqs {
		seqs[i] = tok[len(tok)-1:]
	}
	n := StepSequences(seqs)
	if n != nn.MaxDevicePrefillChunk {
		t.Fatalf("%d one-token inputs a step, want %d", n, nn.MaxDevicePrefillChunk)
	}
	serve := func(t *testing.T, g *gpu.GPU) (*Instance, *Pool) {
		in, err := NewInstance(m, min(m.Cfg.NCtx, model.EmbedMaxSeq), WithKVF16(false))
		if err != nil {
			t.Fatal(err)
		}
		if g != nil {
			if err := in.SetDeviceLayers(g, -1); err != nil {
				t.Fatal(err)
			}
		}
		pool := NewPool()
		if err := pool.Serve(in, 0); err != nil {
			in.Close()
			t.Fatal(err)
		}
		return in, pool
	}
	open := func(t *testing.T, pool *Pool, k, maxSeq int, logits bool) ([]*Session, uint64) {
		live := func() uint64 {
			var ms runtime.MemStats
			runtime.GC()
			runtime.GC()
			runtime.ReadMemStats(&ms)
			return ms.HeapAlloc
		}
		h0 := live()
		ss := make([]*Session, k)
		for i := range ss {
			var err error
			if logits {
				ss[i], err = pool.NewSession(maxSeq)
			} else {
				ss[i], err = pool.NewRowSession(maxSeq)
			}
			if err != nil {
				t.Fatal(err)
			}
		}
		h1 := live()
		return ss, (max(h1, h0) - h0) / uint64(k)
	}
	closeAll := func(ss []*Session) {
		for _, s := range ss {
			s.Close()
		}
	}
	t.Run("heap", func(t *testing.T) {
		_, pool := serve(t, nil)
		defer pool.Close()
		step := min(e.MaxTokens(), nn.MaxDevicePrefillChunk)
		wide, perWide := open(t, pool, n-1, e.MaxTokens(), true)
		closeAll(wide)
		full, perFull := open(t, pool, n-1, step, true)
		closeAll(full)
		rows, perRow := open(t, pool, n-1, step, false)
		defer closeAll(rows)
		logits := uint64(4 * m.Cfg.NVocab)
		t.Logf("%d sessions: %d heap bytes each with logits at %d positions, %d with logits at %d, %d without at %d; "+
			"a vocabulary's logits %d", n-1, perWide, e.MaxTokens(), perFull, step, perRow, step, logits)
		if perRow >= logits {
			t.Fatalf("a row session holds %d bytes of heap, no fewer than a vocabulary's logits (%d)", perRow, logits)
		}
		if err := rows[0].Acquire(context.Background(), PhasePrefill); err != nil {
			t.Fatal(err)
		}
		_, err := StepRuns([]Run{{Session: rows[0], Tokens: tok}})
		if err == nil || !strings.Contains(err.Error(), "holds no logits") {
			t.Fatalf("a step's run of a session holding no logits: %v, want it refused", err)
		}
	})
	for _, spec := range stepDevices() {
		g, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil || g == nil {
			t.Logf("%s: not present (%v)", spec, err)
			continue
		}
		t.Run(spec, func(t *testing.T) {
			defer g.Close()
			in, pool := serve(t, g)
			defer pool.Close()
			in.mu.Lock()
			room, page := in.histRoom()
			in.mu.Unlock()
			bounded := e.StepSessions(in, seqs)
			t.Logf("the card takes %d positions of history in pages of %d: %d of %d one-token inputs a step",
				room, page, bounded, n)
			if page <= 0 || bounded > max(room/page, 1) || bounded < 2 {
				t.Fatalf("%d sessions a step, where the card has room for %d pages of %d positions", bounded, room/max(page, 1), page)
			}
			const k = 32
			first, err := pool.NewSession(e.MaxTokens())
			if err != nil {
				t.Fatal(err)
			}
			rows, per := open(t, pool, k-1, min(e.MaxTokens(), nn.MaxDevicePrefillChunk), false)
			sess := append([]*Session{first}, rows...)
			defer closeAll(sess)
			for _, s := range sess {
				if err := s.Acquire(context.Background(), PhasePrefill); err != nil {
					t.Fatal(err)
				}
			}
			s0 := g.Stats()
			r0 := in.RoutedStepRows()
			out := make([][]float32, len(seqs))
			if err := e.EmbedSteps(sess, seqs, NormUnit, out); err != nil {
				t.Fatal(err)
			}
			s1 := g.Stats()
			t.Logf("%d sessions: %d heap bytes each, %d rows stepped; device budget used %d -> %d, KV held %d -> %d, "+
				"KV pool %d -> %d, scratch %d -> %d", k, per, in.RoutedStepRows()-r0, s0.BudgetUsed, s1.BudgetUsed,
				s0.KVBytes, s1.KVBytes, s0.KVPoolBytes, s1.KVPoolBytes, s0.ScratchBytes, s1.ScratchBytes)
		})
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
		{"past a step of single tokens", ones(nn.MaxDevicePrefillChunk+3, 1), nn.MaxDevicePrefillChunk},
		{"each past half a step", ones(4, nn.MaxDevicePrefillChunk/2+1), 1},
		{"a step's quarters", ones(9, nn.MaxDevicePrefillChunk/4), 4},
		{"one wider than a step leads", append(ones(1, nn.MaxDevicePrefillChunk+1), ones(2, 1)...), 2},
	} {
		if got := StepSequences(c.seqs); got != c.want {
			t.Errorf("%s: %d sequences a step, want %d", c.name, got, c.want)
		}
	}
}
