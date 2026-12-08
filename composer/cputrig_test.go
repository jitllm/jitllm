package composer

import (
	"fmt"
	"math"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TrigCase is one of the circular functions over a ragged row: sin or cos
// of x, or atan2 of x's first half by its second.
type TrigCase struct {
	Fn graph.MapFn
	X  []float32
}

func (c TrigCase) String() string { return fmt.Sprintf("%v of %d", c.Fn, c.Width()) }

// Width is the elements the function writes.
func (c TrigCase) Width() int {
	if c.Fn == graph.MapAtan2 {
		return len(c.X) / 2
	}
	return len(c.X)
}

// TrigCases are sin and cos from -8192 to 8192, where a sinusoid's position
// or diffusion step reaches, its zeros, quadrant edges, tiny values,
// infinities and a NaN, and atan2 over every pair of signed zeros,
// infinities, a NaN and finite values across magnitudes: each at the widths
// a vector's tail takes apart. Subnormals are left out: a device flushing
// them is within its own contract.
func TrigCases() []TrigCase {
	inf := float32(math.Inf(1))
	nz := float32(math.Copysign(0, -1))
	edge := []float32{0, nz, 1e-30, -1e-20, 1e-7, 0.5, -0.785398, 0.7853982, 1.5707964, -1.5707964, 3.1415927, -3.1415927,
		4.712389, 6.2831855, 100, -355, 999, 1000.5, 8191.9, -8192, inf, -inf, float32(math.NaN())}
	var sweep []float32
	for i := range 2001 {
		sweep = append(sweep, float32(-8192+8.192*float64(i)+0.013*math.Sin(float64(i))))
	}
	vals := []float32{0, nz, 1, -1, 0.3, -2.5, 1e-20, -7e15, 3e30, inf, -inf, float32(math.NaN())}
	var ys, xs []float32
	for _, y := range vals {
		for _, x := range vals {
			ys, xs = append(ys, y), append(xs, x)
		}
	}
	for i := range 997 {
		a := 2 * math.Pi * float64(i) / 997
		m := math.Pow(10, float64(i%13)-6)
		ys, xs = append(ys, float32(m*math.Sin(a))), append(xs, float32(m*math.Cos(a)))
	}
	var cs []TrigCase
	for _, fn := range []graph.MapFn{graph.MapSin, graph.MapCos} {
		for _, n := range []int{1, 3, 7, 9, 17} {
			cs = append(cs, TrigCase{fn, edge[:min(n, len(edge))]})
		}
		cs = append(cs, TrigCase{fn, edge}, TrigCase{fn, sweep})
	}
	for _, n := range []int{1, 5, 8, 33, len(ys)} {
		cs = append(cs, TrigCase{graph.MapAtan2, append(append([]float32{}, ys[:n]...), xs[:n]...)})
	}
	return cs
}

// TrigGraph is the case's function as one map over the row, atan2's two
// operands the row's two halves.
func TrigGraph(c TrigCase) *graph.Graph {
	b := graph.New()
	x := b.In("x", len(c.X))
	in := []graph.ValueID{x}
	if c.Fn == graph.MapAtan2 {
		n := c.Width()
		y := b.Emit(graph.OpSlice, []graph.ValueID{x}, []graph.Result{{Name: "y", Width: n}}, nil, graph.Attrs{Width: n}, nil, nil)[0]
		xx := b.Emit(graph.OpSlice, []graph.ValueID{x}, []graph.Result{{Name: "xx", Width: n}}, nil, graph.Attrs{Offset: n, Width: n}, nil, nil)[0]
		in = []graph.ValueID{y, xx}
	}
	b.Out(b.Emit(graph.OpMap, in, []graph.Result{{Name: c.Fn.String(), Width: c.Width()}}, nil, graph.Attrs{Fn: c.Fn}, nil, nil)[0])
	return b.G
}

// TrigWant is the case's function in float64 at each element.
func TrigWant(c TrigCase, fn graph.MapFn) []float64 {
	n := c.Width()
	out := make([]float64, n)
	for i := range n {
		a := float64(c.X[i])
		switch fn {
		case graph.MapSin:
			out[i] = math.Sin(a)
		case graph.MapCos:
			out[i] = math.Cos(a)
		case graph.MapAtan2:
			out[i] = math.Atan2(a, float64(c.X[n+i]))
		}
	}
	return out
}

// TrigOff is how many of got are not within the gate's band of want: four
// units of 2^-24 of the larger of |want| and 1/2 for sin and cos (their
// values reach 1, and a reduced argument's rounding is absolute), four
// units of |want| for atan2; a zero's sign kept, a NaN where want is one
// and nowhere else.
func TrigOff(fn graph.MapFn, got []float32, want []float64) (int, string) {
	n, first := 0, ""
	for i, w := range want {
		w = float64(float32(w))
		g := float64(got[i])
		ok := false
		switch {
		case math.IsNaN(w):
			ok = math.IsNaN(g)
		case w == 0:
			ok = g == 0 && math.Signbit(g) == math.Signbit(w) || fn != graph.MapAtan2 && math.Abs(g) < 0x1p-24
		default:
			scale := math.Abs(w)
			if fn != graph.MapAtan2 {
				scale = max(scale, 0.5)
			}
			ok = math.Abs(g-w) <= 4*0x1p-24*scale
		}
		if !ok {
			if n == 0 {
				first = fmt.Sprintf("element %d is %v, want %v", i, g, w)
			}
			n++
		}
	}
	return n, first
}

// TestComposedCPUTrig runs sin, cos and atan2 (graph.MapSin, MapCos,
// MapAtan2) on the CPU over TrigCases, each element within TrigOff's band
// of math's. The violation is each sin and cos case held to the other
// function, and each atan2 case to its operands swapped: none may pass.
func TestComposedCPUTrig(t *testing.T) { gateComposedCPUTrig(t, hostArm()) }
func gateComposedCPUTrig(t *testing.T, cpuOn cpuArm) {
	ran := 0
	for _, c := range TrigCases() {
		g := TrigGraph(c)
		_, codes, err := Default().Form(Request{Graph: g, Formats: map[jlm.Role]jlm.Type{}, Step: Step{Rows: 1, Page: 64, Keys: 1}, Device: cpuDevice(cpuOn)})
		if err != nil {
			t.Fatalf("%v: %v", c, err)
		}
		vals := map[graph.ValueID][]uint32{g.In[0]: append([]uint32{}, f32Words(c.X)...)}
		if err := runCPUValues(cpuOn, codes, g, vals, [3][]uint32{}); err != nil {
			t.Fatalf("%v: %v", c, err)
		}
		got := wordsF32(vals[g.Out[0]])
		if n, first := TrigOff(c.Fn, got, TrigWant(c, c.Fn)); n > 0 {
			t.Errorf("%v: %d elements off the band, %s", c, n, first)
			continue
		}
		if n, _ := TrigOff(c.Fn, got, TrigViolation(c)); n == 0 && c.Width() > 2 {
			t.Errorf("%v: VIOLATION: the wrong function passes the band", c)
			continue
		}
		ran++
	}
	if ran != len(TrigCases()) {
		t.Fatalf("%d of %d cases held", ran, len(TrigCases()))
	}
	t.Logf("%d cases of sin, cos and atan2 within the band", ran)
}

// TrigViolation is what the case would be with the wrong function: sin for
// cos and cos for sin, atan2 with its operands swapped.
func TrigViolation(c TrigCase) []float64 {
	switch c.Fn {
	case graph.MapSin:
		return TrigWant(c, graph.MapCos)
	case graph.MapCos:
		return TrigWant(c, graph.MapSin)
	}
	n := c.Width()
	sw := TrigCase{c.Fn, append(append([]float32{}, c.X[n:]...), c.X[:n]...)}
	return TrigWant(sw, graph.MapAtan2)
}
