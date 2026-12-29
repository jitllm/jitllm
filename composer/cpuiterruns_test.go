package composer

import (
	"fmt"
	"math"
	"testing"

	"github.com/jitllm/jitllm/graph"
)

// RunCase is an iteration whose N elements each own a run of Run elements
// of two float operands, carried Trips trips: each trip sums a term over
// the element's run -- two where Two is set -- and steps the element's two
// values from the sums and from an operand of the element's own.
type RunCase struct {
	Run, N, Trips int
	Two           bool
}

func (c RunCase) String() string {
	sums := 1
	if c.Two {
		sums = 2
	}
	return fmt.Sprintf("run_%dx%dx%d_%dsums", c.Run, c.N, c.Trips, sums)
}

// RunCases are the gate's iterations: runs of fewer elements than a
// vector, ragged against every vector and of many; one element, a few;
// one trip, a few and many; a sum a trip and two.
func RunCases() []RunCase {
	var cs []RunCase
	for _, run := range []int{2, 3, 7, 8, 9, 16, 31, 33, 64, 100, 257, 1000} {
		for _, n := range []int{1, 3} {
			for _, trips := range []int{1, 3, 40} {
				for _, two := range []bool{false, true} {
					cs = append(cs, RunCase{Run: run, N: n, Trips: trips, Two: two})
				}
			}
		}
	}
	return cs
}

// runUnit is one over the power of two at least c's run: the sums' scale,
// so the bound's steps are exact however the device rounds a product
// before a sum.
func runUnit(c RunCase) float64 {
	u := 1.0
	for u < float64(c.Run) {
		u *= 2
	}
	return 1 / u
}

// RunGraph is c's graph. Value 1 is a bound u, value 0 a float s: a trip
// sums the run's b where its a is below u (and, with Two, counts them); u
// becomes the sum (and the count) over the run's power of two, plus a
// quarter of the element's own c, less nothing, and s a quarter of itself
// plus the sum over twice the run's length -- no value grows, and the
// bound moves with what the run holds. b is in eighths, so every sum is
// exact in any order.
func RunGraph(c RunCase) *graph.Graph {
	in := func(i int) graph.Arg { return graph.Arg{Kind: graph.ArgIn, Index: i} }
	k := func(v float64) graph.Arg { return graph.Arg{Kind: graph.ArgConst, Const: v} }
	st := func(j int) graph.Arg { return graph.Arg{Kind: graph.ArgState, Index: j} }
	tm := func(j int) graph.Arg { return graph.Arg{Kind: graph.ArgTerm, Index: j} }
	sum := func(j int) graph.Arg { return graph.Arg{Kind: graph.ArgSum, Index: j} }
	b := graph.New()
	x := b.In("x", c.N)
	a := b.In("a", c.N*c.Run)
	w := b.In("b", c.N*c.Run)
	own := b.In("c", c.N)
	u := runUnit(c)
	terms := []graph.Term{
		{Fn: graph.MapAdd, Args: [3]graph.Arg{in(0), k(0)}},
		{Fn: graph.MapMul, Args: [3]graph.Arg{in(3), k(0.5)}},
		{Fn: graph.MapLess, Args: [3]graph.Arg{in(1), st(1)}},
		{Fn: graph.MapMul, Args: [3]graph.Arg{in(2), tm(2)}},
		{Fn: graph.MapF32, Args: [3]graph.Arg{sum(3)}},
		{Fn: graph.MapMul, Args: [3]graph.Arg{st(0), k(0.25)}},
		{Fn: graph.MapFma, Args: [3]graph.Arg{tm(4), k(0.5 / float64(c.Run)), tm(5)}},
		{Fn: graph.MapMul, Args: [3]graph.Arg{tm(4), k(u * 0.5)}},
	}
	if c.Two {
		terms = append(terms,
			graph.Term{Fn: graph.MapF32, Args: [3]graph.Arg{sum(2)}},
			graph.Term{Fn: graph.MapMul, Args: [3]graph.Arg{tm(8), k(u * 0.25)}},
			graph.Term{Fn: graph.MapAdd, Args: [3]graph.Arg{tm(7), tm(9)}})
	}
	terms = append(terms,
		graph.Term{Fn: graph.MapMul, Args: [3]graph.Arg{in(3), k(0.25)}},
		graph.Term{Fn: graph.MapAdd, Args: [3]graph.Arg{tm(len(terms) - 1), tm(len(terms))}})
	ys := b.Emit(graph.OpIterate, []graph.ValueID{x, a, w, own}, []graph.Result{{Name: "y0", Width: c.N}, {Name: "y1", Width: c.N}}, nil,
		graph.Attrs{Taps: 2, Span: c.Trips, Words: []uint64{6, uint64(len(terms) - 1)}, Expr: terms}, nil, nil)
	b.Out(ys[0])
	b.Out(ys[1])
	return b.G
}

// RunInputs are c's inputs by name.
func RunInputs(c RunCase) map[string][]uint32 {
	x, own := make([]uint32, c.N), make([]uint32, c.N)
	for i := range x {
		x[i] = math.Float32bits(float32(math.Sin(float64(i)*0.9+0.3)) * 1.5)
		own[i] = math.Float32bits(float32(math.Cos(float64(i) * 1.7)))
	}
	a, w := make([]uint32, c.N*c.Run), make([]uint32, c.N*c.Run)
	for i := range a {
		a[i] = math.Float32bits(float32(math.Sin(float64(i)*0.61 + 0.2)))
		w[i] = math.Float32bits(float32((i*5+i/7)%17-8) / 8)
	}
	return map[string][]uint32{"x": x, "a": a, "b": w, "c": own}
}

// RunWant is c's two values per element, the element's s then u, its
// trips taken in order, each step of the graph's rounded as f32 rounds it.
func RunWant(c RunCase, in map[string][]uint32) [][]float32 {
	f := func(w uint32) float32 { return math.Float32frombits(w) }
	unit := float32(runUnit(c))
	out := make([][]float32, c.N)
	for i := range c.N {
		own := f(in["c"][i])
		s, u := f(in["x"][i]), float32(own*0.5)
		for range c.Trips {
			var mass, count float32
			for e := range c.Run {
				if f(in["a"][i*c.Run+e]) < u {
					count++
					mass += f(in["b"][i*c.Run+e])
				}
			}
			s = float32(math.FMA(float64(mass), float64(float32(0.5/float64(c.Run))), float64(float32(s*0.25))))
			lift := float32(mass * (unit * 0.5))
			if c.Two {
				lift = float32(lift + float32(count*(unit*0.25)))
			}
			u = float32(lift + float32(own*0.25))
		}
		out[i] = []float32{s, u}
	}
	return out
}

// RunMismatch is the first value of got that is not want's: the bound
// exact, the float within 1e-5 of its size; "" for none.
func RunMismatch(got, want [][]float32) string {
	for i := range want {
		if got[i][1] != want[i][1] {
			return fmt.Sprintf("element %d's bound is %v, want %v", i, got[i][1], want[i][1])
		}
		g, w := float64(got[i][0]), float64(want[i][0])
		if math.IsNaN(g) || math.IsNaN(w) || math.Abs(g-w) > 1e-5*max(1, math.Abs(w)) {
			return fmt.Sprintf("element %d's value is %v, want %v", i, g, w)
		}
	}
	return ""
}

// RunVectors is how many of ks's loops run a run in vector lanes inside a
// serial loop.
func RunVectors(ks []*Kernel) int {
	n := 0
	for _, k := range ks {
		for _, l := range k.Loops {
			if l.Lanes > 0 && l.Parent >= 0 && k.Loops[l.Parent].Serial {
				n++
			}
		}
	}
	return n
}

// TestComposedCPUIterateRuns holds an iteration whose elements each own a
// run of wider operands on the CPU device to its trips taken in order:
// the bound, which reads the sums over the run, exact, the float within
// 1e-5, at runs of two elements to many and ragged against the vector,
// each output poisoned and guarded past its end. A run of a sum and at
// least a vector is asserted formed as a vector loop in the trips' loop,
// so a case that ran scalar does not pass for one that did not; two sums
// a trip take what form the registers leave them.
func TestComposedCPUIterateRuns(t *testing.T) { gateComposedCPUIterateRuns(t, hostArm()) }

func gateComposedCPUIterateRuns(t *testing.T, cpuOn cpuArm) {
	dev := Device{Kind: DeviceCPU, Slots: 6, Lanes: 8, ISA: uint64(cpuOn.tg.Features().ISA()), ExactDiv: true}
	L := 8
	if NarrowsCPU(dev) {
		L = 4
	}
	for _, c := range RunCases() {
		t.Run(c.String(), func(t *testing.T) {
			g := RunGraph(c)
			req := Request{Graph: g, Step: Step{Rows: 1, Page: 64, Keys: 1}, Device: dev, Apart: true}
			ks, codes, err := Default().FormKernels(req)
			if err != nil {
				t.Fatal(err)
			}
			if v := RunVectors(ks); !c.Two && c.Run >= L && v == 0 {
				t.Fatalf("runs of %d formed no vector loop in the trips' loop", c.Run)
			}
			bufs := RunInputs(c)
			var outs [][]uint32
			for _, v := range g.Out {
				o := make([]uint32, g.Values[v].Width+spanGuard)
				for i := range o {
					o[i] = 0x7fc0dead
				}
				outs = append(outs, o)
				bufs[g.Values[v].Name] = o
			}
			if err := runCPUCalls(cpuOn, codes, g, bufs); err != nil {
				t.Fatal(err)
			}
			got := make([][]float32, c.N)
			for i := range got {
				got[i] = []float32{math.Float32frombits(outs[0][i]), math.Float32frombits(outs[1][i])}
			}
			for j, o := range outs {
				for _, w := range o[c.N:] {
					if w != 0x7fc0dead {
						t.Fatalf("output %d was written past its end: %#x", j, w)
					}
				}
			}
			if bad := RunMismatch(got, RunWant(c, RunInputs(c))); bad != "" {
				t.Fatalf("%d code(s): %s", len(codes), bad)
			}
		})
	}
}
