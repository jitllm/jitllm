package composer

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/oracle"
)

// UniformRef is OpUniform's definition: each key's Philox2x32-10 under the
// counter (key, pos) keyed by seed, its first word's top 24 bits over 2^24.
func UniformRef(keys []uint32, seed, pos uint32, rounds int) []float32 {
	out := make([]float32, len(keys))
	for i, key := range keys {
		w, _ := oracle.Philox2x32(key, pos, seed, rounds)
		out[i] = float32(w>>8) / (1 << 24)
	}
	return out
}

// UniformGraph is OpUniform over w keys: inputs the keys and the counter
// (seed, position), output the uniforms.
func UniformGraph(w int) (g *graph.Graph, keys, ctr, u graph.ValueID) {
	b := graph.New()
	keys, ctr = b.In("keys", w), b.In("counter", 2)
	b.G.Values[keys].Elem, b.G.Values[ctr].Elem = graph.ElemU32, graph.ElemU32
	u = b.Emit(graph.OpUniform, []graph.ValueID{keys, ctr}, []graph.Result{{Name: "u", Width: w}}, nil, graph.Attrs{}, nil, nil)[0]
	b.Out(u)
	return b.G, keys, ctr, u
}

// TestPhiloxRefMatchesRandom123 holds the reference to Random123's
// known-answer vectors for philox2x32-10.
func TestPhiloxRefMatchesRandom123(t *testing.T) {
	for _, v := range [][5]uint32{
		{0, 0, 0, 0xff1dae59, 0x6cd10df2},
		{0xffffffff, 0xffffffff, 0xffffffff, 0x2c3f628b, 0xab4fd7ad},
		{0x243f6a88, 0x85a308d3, 0x13198a2e, 0xdd7ce038, 0xf62a4c12},
	} {
		if a, b := oracle.Philox2x32(v[0], v[1], v[2], 10); a != v[3] || b != v[4] {
			t.Errorf("philox2x32-10 of counter %08x %08x key %08x is %08x %08x, want %08x %08x", v[0], v[1], v[2], a, b, v[3], v[4])
		}
	}
}

// TestComposedCPUUniform holds OpUniform on the CPU device to its
// definition, bit for bit, at ragged widths and several rows each under its
// own counter. The violation: nine rounds, which the comparison must tell
// apart.
func TestComposedCPUUniform(t *testing.T) {
	rng := rand.New(rand.NewSource(17))
	ran, nine := 0, 0
	for _, w := range []int{1, 3, 8, 40, 64, 129} {
		g, keys, ctr, u := UniformGraph(w)
		if err := graph.Verify(g, graph.Facts{}); err != nil {
			t.Fatal(err)
		}
		for _, R := range []int{1, 3} {
			_, codes, err := Default().Form(Request{Graph: g, Formats: map[jlm.Role]jlm.Type{}, Step: Step{Rows: R, Page: 64, Keys: 1}, Device: cpuDevice(hostArm())})
			if err != nil {
				t.Fatalf("%d keys at %d rows: %v", w, R, err)
			}
			ks, cs := make([]uint32, R*w), make([]uint32, 2*R)
			for i := range ks {
				ks[i] = rng.Uint32()
			}
			for i := range cs {
				cs[i] = rng.Uint32()
			}
			out := make([]uint32, R*w)
			vals := map[graph.ValueID][]uint32{keys: ks, ctr: cs, u: out}
			if err := runCPUGridValues(hostArm(), codes, g, vals, [3][]uint32{}, nil, func(graph.ValueID) int { return R }, nil); err != nil {
				t.Fatalf("%d keys at %d rows: %v", w, R, err)
			}
			for r := range R {
				want := UniformRef(ks[r*w:(r+1)*w], cs[2*r], cs[2*r+1], 10)
				got := make([]float32, w)
				for i := range got {
					got[i] = math.Float32frombits(vals[u][r*w+i])
				}
				if !slices.Equal(got, want) {
					t.Fatalf("%d keys, row %d of %d: %v, want %v", w, r, R, got[:min(4, w)], want[:min(4, w)])
				}
				for _, v := range got {
					if !(v >= 0 && v < 1) {
						t.Fatalf("%d keys, row %d: %v is not in [0, 1)", w, r, v)
					}
				}
				if !slices.Equal(got, UniformRef(ks[r*w:(r+1)*w], cs[2*r], cs[2*r+1], 9)) {
					nine++
				}
			}
			ran++
		}
	}
	if ran == 0 || nine == 0 {
		t.Fatalf("%d shapes, %d rows parted from nine rounds: the gate cannot see a round", ran, nine)
	}
	t.Logf("%d shapes held bit for bit; %d rows parted from nine rounds", ran, nine)
}

// GaussianGraph is OpGaussian into R rows of w: input the counter (one row,
// the seed then the draw), output the normals.
func GaussianGraph(R, w int) (g *graph.Graph, ctr, z graph.ValueID) {
	b := graph.New()
	ctr = b.In("counter", 2)
	b.G.Values[ctr].Elem, b.G.Values[ctr].Rows = graph.ElemU32, 1
	z = b.Emit(graph.OpGaussian, []graph.ValueID{ctr}, []graph.Result{{Name: "z", Width: w, Rows: R}}, nil, graph.Attrs{}, nil, nil)[0]
	b.Out(z)
	return b.G, ctr, z
}

// GaussianCounters is the counters the Gaussian gates draw under: the
// start's draw and a later one, under two seeds.
func GaussianCounters() [][2]uint32 { return [][2]uint32{{7, 0}, {0xdeadbeef, 3}} }

// GaussianAgainst holds got, drawn under counter c, to its definition
// within oracle.GaussianBand, reporting the worst distance and whether every
// element sits within the band of nine rounds' (a gate that cannot see a
// round), with the draw's mean and variance over at least 4096 normals.
func GaussianAgainst(t *testing.T, what string, got []float32, c [2]uint32) (worst float64, nine bool) {
	t.Helper()
	want, want9 := oracle.Gaussian(c[0], c[1], len(got), 10), oracle.Gaussian(c[0], c[1], len(got), 9)
	nine = true
	var sum, sq float64
	for i, g := range got {
		e := math.Abs(float64(g) - want[i])
		if !(e <= oracle.GaussianBand) {
			t.Fatalf("%s: normal %d is %v, its definition %v (band %.0e)", what, i, g, want[i], oracle.GaussianBand)
		}
		worst = max(worst, e)
		if math.Abs(float64(g)-want9[i]) > oracle.GaussianBand {
			nine = false
		}
		sum, sq = sum+float64(g), sq+float64(g)*float64(g)
	}
	if n := float64(len(got)); n >= 4096 {
		mean := sum / n
		if v := sq/n - mean*mean; math.Abs(mean) > 4/math.Sqrt(n) || math.Abs(v-1) > 8*math.Sqrt(2/n) {
			t.Fatalf("%s: %d normals of mean %.4f and variance %.4f", what, len(got), mean, v)
		}
	}
	return worst, nine
}

// TestComposedCPUGaussian holds OpGaussian on the CPU device to its
// definition (oracle.Gaussian) within oracle.GaussianBand at ragged widths and
// rows, under two counters, its mean and variance a normal's over a draw of
// 4096: the element's stream is its counter's, whatever rows it is drawn
// in. The violation: nine rounds, which the comparison must tell apart.
func TestComposedCPUGaussian(t *testing.T) {
	ran, nine := 0, 0
	worst := 0.0
	for _, sh := range [][2]int{{1, 1}, {1, 3}, {3, 8}, {1, 40}, {3, 64}, {2, 129}, {4, 1024}} {
		R, w := sh[0], sh[1]
		g, ctr, z := GaussianGraph(R, w)
		if err := graph.Verify(g, graph.Facts{}); err != nil {
			t.Fatal(err)
		}
		_, codes, err := Default().Form(Request{Graph: g, Formats: map[jlm.Role]jlm.Type{}, Step: Step{Rows: R, Page: 64, Keys: 1}, Device: cpuDevice(hostArm())})
		if err != nil {
			t.Fatalf("%d rows of %d: %v", R, w, err)
		}
		for _, c := range GaussianCounters() {
			vals := map[graph.ValueID][]uint32{ctr: {c[0], c[1]}, z: make([]uint32, R*w)}
			rows := func(v graph.ValueID) int {
				if v == ctr {
					return 1
				}
				return R
			}
			if err := runCPUGridValues(hostArm(), codes, g, vals, [3][]uint32{}, nil, rows, nil); err != nil {
				t.Fatalf("%d rows of %d: %v", R, w, err)
			}
			got := make([]float32, R*w)
			for i := range got {
				got[i] = math.Float32frombits(vals[z][i])
			}
			e, n := GaussianAgainst(t, "cpu", got, c)
			worst = max(worst, e)
			if !n {
				nine++
			}
			ran++
		}
	}
	if ran == 0 || nine < ran {
		t.Fatalf("%d draws, %d parted from nine rounds: the gate cannot see a round", ran, nine)
	}
	t.Logf("%d draws within %.2e of the definition (band %.0e); each parted from nine rounds", ran, worst, oracle.GaussianBand)
}
