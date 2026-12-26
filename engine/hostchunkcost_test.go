package engine

import (
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/dev/bench"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// The host prefill chunk's cost, measured.
//
// A prompt runs on the CPU device in chunks of nn.MaxHostPrefillChunk rows
// (engine.MaxPrefillChunk, cpudev.BlockRows). Every chunk reads each weight
// once, so a prompt of P positions reads the weights P/chunk times, while a
// row's attention reads the history its own position reaches. The two terms
// are separable: at a fixed prompt length the attention work is the same
// whatever the chunk partition is, so the time against the chunk count is a
// straight line whose slope is what one chunk costs beyond its rows'
// attention.
//
// JITLLM_CHUNK_MODEL names the container. JITLLM_CHUNK_PROMPT is the prompt
// the sweep and the paired arm prefill, JITLLM_CHUNK_DEPTH how far the decay
// arm walks, and JITLLM_CHUNK_LIST the widths the sweep takes.

func chunkEnvInt(name string, def int) int {
	if n, err := strconv.Atoi(os.Getenv(name)); err == nil && n > 0 {
		return n
	}
	return def
}

// chunkPrompt is n token ids of m's own vocabulary, a sentence repeated as
// -depth pads a prompt: only the length matters.
func chunkPrompt(m *model.Model, n int) []int32 {
	ids := m.Vocab.Encode("The quick brown fox jumps over the lazy dog, and the dog does not mind at all.", true)
	base := len(ids)
	for i := 0; len(ids) < n; i++ {
		ids = append(ids, ids[i%base])
	}
	return ids[:n]
}

// chunkInstance is an instance of m whose prompt chunks carry chunk rows.
func chunkInstance(t *testing.T, m *model.Model, maxSeq, chunk int, opts ...Option) *Instance {
	t.Helper()
	o := append([]Option{WithPrefillChunk(chunk)}, opts...)
	s, err := NewInstance(m, maxSeq, o...)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// chunkRowsOf is the rows the instance's CPU device says a chunk carries: the
// arm actually selected, not the one asked for (RULE 10).
func chunkRowsOf(s *Instance) int { return s.chunkOn(routeLanes) }

// ownReport is the bytes the instance's composed forms hold in their own
// buffers on the CPU device: an attention's scores are rows by heads by the
// context's keys (cpudev.ownOffHeap), so a chunk's width multiplies a buffer
// that already grows with the context.
func ownReport(s *Instance, m *model.Model) string {
	var words, forms int
	for _, f := range cpuOf(s).Forms(m.Id).All() {
		forms++
		for _, n := range f.Own {
			words += n
		}
	}
	return fmt.Sprintf("own buffers %.3f GiB over %d form(s), a position's history %d B",
		float64(4*words)/(1<<30), forms, s.PositionBytes())
}

func TestHostPrefillChunkCost(t *testing.T) {
	path := os.Getenv("JITLLM_CHUNK_MODEL")
	if path == "" {
		t.Skip("JITLLM_CHUNK_MODEL names the container this probe measures; it is a measurement, not a gate")
	}
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	fmt.Printf("%s: %d blocks, %d wide, %d/%d heads of %d, %d of %d experts, host chunk %d, %.2f GiB a decode token\n",
		path, m.Cfg.NLayer, m.Cfg.NEmbd, m.Cfg.NHead, m.Cfg.NKVHead, m.Cfg.HeadDim, m.Cfg.NExpertUsed, m.Cfg.NExpert,
		nn.MaxHostPrefillChunk, float64(m.BytesPerToken())/(1<<30))

	kinds := map[string]int{}
	for i := 0; i < m.Cfg.NLayer; i++ {
		kinds[fmt.Sprintf("%s/window=%d", m.Cfg.LayerKind(i), m.Container.Config().WindowAt(i))]++
	}
	fmt.Printf("layer kinds %v, int8 activation window %d\n", kinds, m.ActWindowOf())

	total := chunkEnvInt("JITLLM_CHUNK_PROMPT", 4096)
	depth := chunkEnvInt("JITLLM_CHUNK_DEPTH", 16384)

	// The decay: successive chunks of one prompt, each timed, so the cost of a
	// chunk is read against the position it starts at.
	t.Run("decay", func(t *testing.T) {
		s := chunkInstance(t, m, depth+2, 0)
		defer s.Close()
		w := chunkRowsOf(s)
		ids := chunkPrompt(m, w)
		fmt.Printf("decay: chunks of %d rows, each timed, at the position it starts\n", w)
		for pos := 0; pos+w <= depth; pos += w {
			t0 := time.Now()
			if _, err := s.Prefill(ids); err != nil {
				t.Fatal(err)
			}
			d := time.Since(t0)
			fmt.Printf("  pos %7d  %8.3f s  %7.2f pos/s  %8.3f ms a position\n",
				pos, d.Seconds(), float64(w)/d.Seconds(), 1e3*d.Seconds()/float64(w))
			if pos == 0 {
				fmt.Printf("  %s\n", ownReport(s, m))
			}
		}
	})

	// The sweep: one prompt, prefilled whole, at each chunk width. The widths
	// above the engine's ceiling are clamped and say so.
	t.Run("sweep", func(t *testing.T) {
		list := []int{64, 128, 256, 512}
		if v := os.Getenv("JITLLM_CHUNK_LIST"); v != "" {
			list = nil
			for _, f := range strings.Split(v, ",") {
				if n, err := strconv.Atoi(strings.TrimSpace(f)); err == nil && n > 0 {
					list = append(list, n)
				}
			}
		}
		ids := chunkPrompt(m, total)
		fmt.Printf("sweep: a %d-token prompt, prefilled whole\n", total)
		for _, c := range list {
			s := chunkInstance(t, m, total+2, c)
			w := chunkRowsOf(s)
			t0 := time.Now()
			_, err := s.Prefill(ids)
			d := time.Since(t0)
			if err != nil {
				s.Close()
				t.Fatal(err)
			}
			n := (total + w - 1) / w
			fmt.Printf("  asked %5d  ran %5d  %4d chunk(s)  %8.3f s  %7.2f pos/s  %8.3f s a chunk  %s\n",
				c, w, n, d.Seconds(), float64(total)/d.Seconds(), d.Seconds()/float64(n), ownReport(s, m))
			s.Close()
		}
	})

	// The paired arm: two instances of one model, one chunk each, A/B/A/B
	// within this process (RULE 2). The A/A self-control runs first, on this
	// same harness, and the comparison runs TWICE: a bias common to both arms
	// is invisible to the dispersion gate, and on a two-socket host it moved
	// this very row across parity between two passes (1.0096 then 0.9799, each
	// at IQR/median under 0.7% behind an A/A of 1.0009 and 1.0004). A pass
	// here is one process, so where the two disagree the answer is parity and
	// the row is not quotable; RULE 5 takes this CPU's rows on one socket
	// under numactl --membind=0.
	t.Run("paired", func(t *testing.T) {
		rounds := chunkEnvInt("JITLLM_CHUNK_ROUNDS", 20)
		a, bb := chunkEnvInt("JITLLM_CHUNK_A", 256), chunkEnvInt("JITLLM_CHUNK_B", 512)
		ids := chunkPrompt(m, total)
		arm := func(chunk int) (*Instance, bench.Case) {
			s := chunkInstance(t, m, total+2, chunk)
			w := chunkRowsOf(s)
			return s, bench.Case{Name: fmt.Sprintf("chunk=%d", w), Threads: s.Workers(), Fn: func(iters int) {
				for i := 0; i < iters; i++ {
					s.Reset()
					if _, err := s.Prefill(ids); err != nil {
						t.Error(err)
						return
					}
				}
			}}
		}
		sa, ca := arm(a)
		defer sa.Close()
		sb, cb := arm(bb)
		defer sb.Close()
		// A/A: the same instance on both sides. A harness that cannot tell a
		// width from itself cannot tell two widths apart.
		aa := ca
		aa.Name = ca.Name + "'"
		self := bench.AB(ca, aa, rounds, 1)
		one := bench.AB(ca, cb, rounds, 1)
		two := bench.AB(ca, cb, rounds, 1)
		for _, r := range []bench.Result{self, one, two} {
			if r.Err != nil {
				t.Fatal(r.Err)
			}
		}
		fmt.Printf("A/A self-control: %v\n", self)
		fmt.Printf("A/B pass 1: %v\nA/B pass 2: %v\n", one, two)
		if d := one.Median - two.Median; d > 0.01 || d < -0.01 {
			fmt.Printf("A/B: the two passes differ by %.4f -- a bias common to both arms, "+
				"so this row is parity and is not quotable\n", d)
		}
	})

	// Where the time goes, kernel by kernel, on one chunk's width. Armed
	// separately so the timed arms above carry no profiling.
	t.Run("kernels", func(t *testing.T) {
		s := chunkInstance(t, m, depth+2, 0, WithProfile(true))
		defer s.Close()
		w := chunkRowsOf(s)
		ids := chunkPrompt(m, w)
		// Walk out to depth, then measure the chunk at that position alone.
		for pos := 0; pos+2*w <= depth; pos += w {
			if _, err := s.Prefill(ids); err != nil {
				t.Fatal(err)
			}
		}
		for _, f := range cpuOf(s).Forms(m.Id).All() {
			f.ResetProfile()
		}
		t0 := time.Now()
		if _, err := s.Prefill(ids); err != nil {
			t.Fatal(err)
		}
		d := time.Since(t0)
		type row struct {
			name  string
			nanos int64
			runs  int64
		}
		var rows []row
		var tot int64
		for _, f := range cpuOf(s).Forms(m.Id).All() {
			for i := range f.Codes {
				if p := f.Codes[i].Profile(); p.Runs > 0 {
					rows = append(rows, row{p.Name, p.Nanos, p.Runs})
					tot += p.Nanos
				}
			}
		}
		if uses, toks := s.ExpertUses(); len(uses) > 0 {
			zero := 0
			for _, u := range uses {
				if u == 0 {
					zero++
				}
			}
			fmt.Printf("experts: %d of %d (block, expert) pairs unused over %d token(s)\n", zero, len(uses), toks)
		}
		slices.SortFunc(rows, func(x, y row) int { return int(y.nanos - x.nanos) })
		var b strings.Builder
		fmt.Fprintf(&b, "one %d-row chunk at position %d took %v; its kernels %v (%.0f%%):\n",
			w, s.pos-w, d, time.Duration(tot), 100*float64(tot)/float64(d.Nanoseconds()))
		for _, r := range rows {
			if r.nanos*200 < tot {
				continue
			}
			fmt.Fprintf(&b, "  %-72.72s %8.1f ms %5.1f%%  %d launch(es)\n",
				r.name, float64(r.nanos)/1e6, 100*float64(r.nanos)/float64(tot), r.runs)
		}
		fmt.Print(b.String())
	})
}
