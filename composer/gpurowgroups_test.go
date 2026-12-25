package composer_test

import (
	"fmt"
	"github.com/jitllm/jitllm/internal/testdevices"
	"math"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testlock"
)

// TestComposedGPURowGroups is TestComposedCPURowGroupPool and
// TestComposedCPURowGroupSpread on every device backend: two ragged
// groupings -- a group of one, an empty one, a tail group, rows before the
// first group and past the last; 6 groups over 16 rows, which do not divide
// them, and 8, which do -- a sum and a mean, group bounds ragged against the
// lanes, every buffer poisoned and a guard past the output. The violation
// beside each: the same rows pooled in uniform groups, which the form must
// not match.
func TestComposedGPURowGroups(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the gate runs on one")
	}
	const N = 16
	for _, d := range devs {
		defer d.Close()
		for _, b := range [][]uint32{composer.RowGroupBounds(N), composer.RowGroupBoundsDividing(N)} {
			t.Run(fmt.Sprintf("%s/g%d", d.API(), len(b)-1), func(t *testing.T) {
				gpuRowGroupsOver(t, d, N, b)
			})
		}
	}
}

func gpuRowGroupsOver(t *testing.T, d backend.Device, N int, b []uint32) {
	const guard = 64
	G := len(b) - 1
	bw := make([]uint32, G+1)
	copy(bw, b)
	dev := gpuDevice(d)
	run := func(g *graph.Graph, in, bd, out graph.ValueID, x []float32, n int) []float32 {
		_, codes, err := composer.Default().Form(composer.Request{Graph: g,
			Step: composer.Step{Rows: N, Page: 64, Keys: 1, ActWindow: 32}, Device: dev})
		if err != nil {
			t.Fatalf("forming: %v", err)
		}
		op, err := compileLone(d, codes)
		if err != nil {
			t.Fatalf("compiling: %v", err)
		}
		defer op.close()
		res, tail, err := runGraphRowsWith(d, codes, op.kerns, in, out, x, n, guard, [3][]uint32{}, 0,
			map[graph.ValueID][]uint32{bd: bw})
		if err != nil {
			t.Fatalf("running: %v", err)
		}
		for _, v := range tail {
			if v != guardWord {
				t.Fatal("a word past the output was written")
			}
		}
		return res
	}
	pooled := 0
	for _, w := range []int{1, 3, 8, 9, 17, 33} {
		for _, mean := range []bool{false, true} {
			for _, span := range []int{0, 4, 5, 6, 8} {
				t.Run(fmt.Sprintf("pool/w%d/mean%v/span%d", w, mean, span), func(t *testing.T) {
					x := composer.RowGroupData(N, w)
					g, in, bd, out := composer.RowGroupPoolGraph(w, G, span, mean)
					got := run(g, in, bd, out, x, G*w)
					s := span
					if s <= 0 || s > N {
						s = N
					}
					if e := gpuRowGroupWorst(got, composer.RowGroupPoolRef(x, b, N, w, s, mean)); e > 1e-5 {
						t.Fatalf("worst %.3e against the reference", e)
					}
					uni := make([]uint32, G+1)
					for k := range uni {
						uni[k] = uint32(min(k*(N/G), N))
					}
					if e := gpuRowGroupWorst(got, composer.RowGroupPoolRef(x, uni, N, w, s, mean)); e <= 1e-5 {
						t.Fatal("uniform groups give the same answer: the bounds are not read")
					}
					pooled++
				})
			}
		}
		t.Run(fmt.Sprintf("spread/w%d", w), func(t *testing.T) {
			coarse := composer.RowGroupData(G, w)
			g, in, bd, out := composer.RowGroupSpreadGraph(w, G, N)
			got := run(g, in, bd, out, coarse, N*w)
			if e := gpuRowGroupWorst(got, composer.RowGroupSpreadRef(coarse, b, N, w)); e != 0 {
				t.Fatalf("worst %.3e against the reference", e)
			}
			bad := make([]float32, N*w)
			for r := range N {
				copy(bad[r*w:(r+1)*w], coarse[min(r, G-1)*w:])
			}
			if e := gpuRowGroupWorst(got, bad); e == 0 {
				t.Fatal("row r reads coarse row r: the bounds are not read")
			}
		})
	}
	t.Logf("%d pooled forms and 6 spreads held to the reference over %d ragged groups", pooled, G)
}

func gpuRowGroupWorst(got, want []float32) float64 {
	worst := 0.0
	for i := range want {
		d := math.Abs(float64(got[i]) - float64(want[i]))
		if math.IsNaN(d) {
			return math.Inf(1)
		}
		worst = max(worst, d)
	}
	return worst
}
