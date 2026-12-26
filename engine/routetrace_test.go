package engine

import (
	"math"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// routedCall is a copy of one traced call (cpudev.Routed).
type routedCall struct {
	li, k, width, e int
	step            bool
	pos, picks      []uint32
	in, out         []float32
}

// TestRouteTraceRecordsTheSelection holds WithRouteTrace to the selection
// each call's experts were paged in for: every routed call traced once, in
// order, its rows' picks taken in row order and each expert once exactly
// the experts the call made resident (moe_topk), the prompt's rows at their
// positions in every block and each decode step's at its own, and the
// router's input rows held where the mixture's form keeps them (a shared
// expert reads them after the routed experts). The trace changes nothing:
// the tokens and the selections match the untraced run.
func TestRouteTraceRecordsTheSelection(t *testing.T) {
	const prompt = "The capital of France is Paris and the history of Europe is long. In 1789 the revolution began."
	const n = 6
	for _, c := range []struct {
		name   string
		wantIn bool
	}{{"synth-qwen35moe-hybrid-mtp-q8_0.gguf", true}, {"olmoe-1b-7b-0924-instruct-Q4_K_M.gguf", true}} {
		t.Run(c.name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(c.name))
			var nEmbd, nPrompt int
			run := func(traced bool) (ids []int32, calls []routedCall, made []string) {
				m, err := model.Open(path)
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()
				if !m.Cfg.MoE() {
					t.Fatalf("%s is not a mixture", c.name)
				}
				nEmbd = m.Cfg.NEmbd
				toks := m.Vocab.Encode(prompt, true)
				nPrompt = len(toks)
				opts := []Option{WithDevices("cpu"), WithTrace(func(l int, name string, v []float32) {
					if name == "moe_topk" {
						made = append(made, routeKey(l, v))
					}
				})}
				if traced {
					opts = append(opts, WithRouteTrace(func(r *cpudev.Routed) {
						calls = append(calls, routedCall{li: r.Li, k: r.K, width: r.Width, e: r.E, step: r.Step,
							pos: slices.Clone(r.Pos), picks: slices.Clone(r.Picks[:r.N*r.K]), in: slices.Clone(r.In), out: slices.Clone(r.Out)})
					}))
				}
				s := testInstance(t, m, len(toks)+n+1, opts...)
				defer s.Close()
				lg, err := s.Prefill(toks)
				if err != nil {
					t.Fatal(err)
				}
				for range n {
					ids = append(ids, Greedy(lg))
					if lg, err = s.Forward(ids[len(ids)-1]); err != nil {
						t.Fatal(err)
					}
				}
				return ids, calls, made
			}
			offIDs, _, offMade := run(false)
			ids, calls, made := run(true)
			if !slices.Equal(ids, offIDs) {
				t.Fatalf("the traced run's tokens %v differ from the untraced %v", ids, offIDs)
			}
			if !slices.Equal(made, offMade) {
				t.Fatalf("the traced run's selections differ from the untraced run's")
			}
			if len(calls) == 0 || len(calls) != len(made) {
				t.Fatalf("%d calls traced for %d calls that made experts resident", len(calls), len(made))
			}
			prompts := map[int][]uint32{}
			steps, withIn := 0, 0
			for i, rc := range calls {
				rows := len(rc.picks) / rc.k
				if len(rc.pos) != rows {
					t.Fatalf("call %d of block %d: %d positions for %d rows", i, rc.li, len(rc.pos), rows)
				}
				var dedup []float32
				for _, e := range rc.picks {
					if !slices.Contains(dedup, float32(e)) {
						dedup = append(dedup, float32(e))
					}
				}
				if got := routeKey(rc.li, dedup); got != made[i] {
					t.Fatalf("call %d: the trace's selection %s is not what its experts were paged in for, %s", i, got, made[i])
				}
				if rc.step {
					steps++
					if rows != 1 || int(rc.pos[0]) < nPrompt || int(rc.pos[0]) >= nPrompt+n {
						t.Fatalf("call %d of block %d: a decode step's call over %d rows at %v", i, rc.li, rows, rc.pos)
					}
				} else {
					prompts[rc.li] = append(prompts[rc.li], rc.pos...)
				}
				if rc.in != nil {
					withIn++
					if rc.width != nEmbd || len(rc.in) != rows*rc.width {
						t.Fatalf("call %d: input rows of %d floats, width %d, for %d rows of %d", i, len(rc.in), rc.width, rows, nEmbd)
					}
					nz := 0
					for _, x := range rc.in {
						if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
							t.Fatalf("call %d: a non-finite router input", i)
						}
						if x != 0 {
							nz++
						}
					}
					if nz == 0 {
						t.Fatalf("call %d: the router's input rows are all zero", i)
					}
				}
			}
			withOut := 0
			for i, rc := range calls {
				if rc.out == nil {
					continue
				}
				withOut++
				rows := len(rc.picks) / rc.k
				if len(rc.out) != rows*rc.e {
					t.Fatalf("call %d: a product of %d floats for %d rows of %d", i, len(rc.out), rows, rc.e)
				}
				for r := range rows {
					if top := routeTop(rc.out[r*rc.e:(r+1)*rc.e], rc.k); !sameSet(top, rc.picks[r*rc.k:(r+1)*rc.k]) {
						t.Fatalf("call %d row %d of block %d: the router's product ranks %v first, the selection is %v", i, r, rc.li, top, rc.picks[r*rc.k:(r+1)*rc.k])
					}
				}
			}
			if c.wantIn && withOut != len(calls) {
				t.Fatalf("the router's product traced in %d of %d calls", withOut, len(calls))
			}
			want := make([]uint32, nPrompt)
			for i := range want {
				want[i] = uint32(i)
			}
			for li, p := range prompts {
				if !slices.Equal(p, want) {
					t.Fatalf("block %d's prompt calls traced positions %v, not 0..%d", li, p, nPrompt-1)
				}
			}
			if steps != n*len(prompts) {
				t.Fatalf("%d decode calls traced, %d steps over %d mixture blocks", steps, n, len(prompts))
			}
			if c.wantIn && withIn != len(calls) {
				t.Fatalf("the router's input rows traced in %d of %d calls", withIn, len(calls))
			}
			t.Logf("%d calls, %d decode, %d with the router's input, %d with its product", len(calls), steps, withIn, withOut)
		})
	}
}

// routeTop is the indices of v's k largest values.
func routeTop(v []float32, k int) []uint32 {
	idx := make([]uint32, len(v))
	for i := range idx {
		idx[i] = uint32(i)
	}
	slices.SortStableFunc(idx, func(a, b uint32) int {
		switch {
		case v[a] > v[b]:
			return -1
		case v[a] < v[b]:
			return 1
		}
		return 0
	})
	return idx[:k]
}

func sameSet(a, b []uint32) bool {
	return len(a) == len(b) && !slices.ContainsFunc(a, func(x uint32) bool { return !slices.Contains(b, x) })
}

func routeKey(li int, v []float32) string {
	b := []byte(model.Itoa(li) + ":")
	for _, x := range v {
		b = append(b, model.Itoa(int(x))...)
		b = append(b, ',')
	}
	return string(b)
}
