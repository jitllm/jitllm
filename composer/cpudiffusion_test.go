package composer

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// DiffusionCase is one of a motion diffusion's pieces composed from the
// primitives, over Frames rows: Kind "step" is the guided update of a
// denoising step (Dim features), "time" a step's sinusoidal embedding (Dim
// wide), "fk" forward kinematics down Parents, "rows" a step's rows gathered
// from two inputs end to end, "steps" rows named by a step's three request words
// (Words' "request"), "input" a step's input read from its picture table
// (Words' "picture") added to the rows.
type DiffusionCase struct {
	Kind    string
	Frames  int
	Dim     int
	Parents []int
	X       []float32
	Words   map[string][]uint32
}

// Tables is a copy of the case's tables, which a run may write.
func (c DiffusionCase) Tables() map[string][]uint32 {
	t := map[string][]uint32{}
	for k, v := range c.Words {
		t[k] = append([]uint32{}, v...)
	}
	return t
}

func (c DiffusionCase) String() string {
	return fmt.Sprintf("%s of %d frames, %d wide, %d joints", c.Kind, c.Frames, c.Dim, len(c.Parents))
}

// The guidance weights and the cumulative alphas of a step and the one
// before it, as a 1000-step cosine schedule spaced to 10 has them at its
// fifth step.
const (
	diffWText, diffWCons = 2.0, 1.5
	diffAbar, diffAbarP  = 0.3627, 0.5871
)

// DiffusionCases are each piece at ragged sizes: the guided step at 1 to 9
// frames of 5 to 39 features, the embedding of steps 0 to 999 at widths 2
// to 66, and kinematics down a chain, a branching tree and the 34 joints of
// a humanoid's skeleton.
func DiffusionCases() []DiffusionCase {
	rng := rand.New(rand.NewSource(17))
	var cs []DiffusionCase
	for _, s := range [][2]int{{1, 5}, {3, 9}, {9, 39}} {
		cs = append(cs, DiffusionCase{Kind: "step", Frames: s[0], Dim: s[1], X: RandRow(rng, s[0]*4*s[1], 1)})
	}
	for _, s := range [][2]int{{1, 2}, {4, 18}, {7, 66}} {
		f, d := s[0], s[1]
		x := make([]float32, f*(1+d/2))
		for r := range f {
			x[r*(1+d/2)] = float32((r * 331) % 1000)
			for k := range d / 2 {
				x[r*(1+d/2)+1+k] = float32(math.Pow(10000, -float64(2*k)/float64(d)))
			}
		}
		cs = append(cs, DiffusionCase{Kind: "time", Frames: f, Dim: d, X: x})
	}
	humanoid := []int{0, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 10, 11, 12, 13, 0, 15, 16, 17, 18, 19, 20, 21, 22, 23, 17, 25, 26, 27, 28, 29, 30, 31, 32}
	for _, p := range [][]int{{0, 0, 1, 2}, {0, 0, 1, 0, 3, 3, 5}, humanoid} {
		const f = 3
		j := len(p)
		w := 2*9*j + 3
		x := make([]float32, f*w)
		for r := range f {
			row := x[r*w : (r+1)*w]
			for i := range j {
				copy(row[9*i:], randRotation(rng))
				off := RandRow(rng, 3, 0.2)
				if i == 0 {
					off = []float32{0, 0, 0}
				}
				for c := range 3 {
					copy(row[9*j+9*i+3*c:], off)
				}
			}
			copy(row[18*j:], RandRow(rng, 3, 1))
		}
		cs = append(cs, DiffusionCase{Kind: "fk", Frames: f, Dim: 3 * j, Parents: p, X: x})
	}
	for _, s := range [][2]int{{1, 3}, {4, 5}, {9, 17}} {
		cs = append(cs, DiffusionCase{Kind: "rows", Frames: s[0], Dim: s[1], X: RandRow(rng, s[0]*s[1], 1)})
	}
	for _, s := range [][5]int{{2, 3, 1, 0, 1}, {5, 7, 4, 1, 2}, {9, 2, 3, 8, 6}} {
		req := make([]uint32, RequestRows+1)
		req[RequestStep], req[RequestStepPrev], req[RequestWindow] = uint32(s[2]), uint32(s[3]), uint32(s[4])
		cs = append(cs, DiffusionCase{Kind: "steps", Frames: s[0], Dim: s[1], X: RandRow(rng, s[0]*s[1], 1), Words: map[string][]uint32{"request": req}})
	}
	for _, s := range [][2]int{{1, 1}, {3, 7}, {9, 33}} {
		pic := f32Words(RandRow(rng, diffPicAt+s[0]*s[1]+5, 1))
		cs = append(cs, DiffusionCase{Kind: "input", Frames: s[0], Dim: s[1], X: RandRow(rng, s[0]*s[1], 1), Words: map[string][]uint32{"picture": pic}})
	}
	return cs
}

// diffPicAt is the word the input case's floats start at.
const diffPicAt = 3

// randRotation is a random rotation matrix, row-major.
func randRotation(rng *rand.Rand) []float32 {
	q := [4]float64{rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()}
	n := math.Sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3])
	w, a, b, c := q[0]/n, q[1]/n, q[2]/n, q[3]/n
	m := []float64{1 - 2*(b*b+c*c), 2 * (a*b - w*c), 2 * (a*c + w*b),
		2 * (a*b + w*c), 1 - 2*(a*a+c*c), 2 * (b*c - w*a),
		2 * (a*c - w*b), 2 * (b*c + w*a), 1 - 2*(a*a+b*b)}
	out := make([]float32, 9)
	for i, v := range m {
		out[i] = float32(v)
	}
	return out
}

// parentOf is the index expression that is table p at i: a chain of
// choices from its last entry down, as a statement states a skeleton's
// parents.
func parentOf(ix *graph.Index, i graph.Arg, p []int) graph.Arg {
	v := ix.K(p[len(p)-1])
	for k := len(p) - 2; k >= 0; k-- {
		v = ix.Where(ix.Less(i, ix.K(k+1)), ix.K(p[k]), v)
	}
	return v
}

// DiffusionGraph is the case's piece as the statement composes it.
func DiffusionGraph(c DiffusionCase) *graph.Graph {
	b := graph.New()
	slice := func(v graph.ValueID, name string, off, w int) graph.ValueID {
		return b.Emit(graph.OpSlice, []graph.ValueID{v}, []graph.Result{{Name: name, Width: w}}, nil, graph.Attrs{Offset: off, Width: w}, nil, nil)[0]
	}
	mapOf := func(fn graph.MapFn, name string, w int, in ...graph.ValueID) graph.ValueID {
		return b.Emit(graph.OpMap, in, []graph.Result{{Name: name, Width: w}}, nil, graph.Attrs{Fn: fn}, nil, nil)[0]
	}
	d := c.Dim
	switch c.Kind {
	case "step":
		x := b.In("x", 4*d)
		in := []graph.ValueID{slice(x, "text", 0, d), slice(x, "cons", d, d), slice(x, "uncond", 2*d, d), slice(x, "xt", 3*d, d)}
		var e diffTerms
		u := e.In(2)
		pred := e.Add(u, e.Add(e.Mul(e.K(diffWText), e.Sub(e.In(0), u)), e.Mul(e.K(diffWCons), e.Sub(e.In(1), u))))
		ab, abp := e.K(diffAbar), e.K(diffAbarP)
		sra := e.Fn(graph.MapRecip, e.Fn(graph.MapSqrt, ab))
		srm1 := e.Fn(graph.MapRecip, e.Fn(graph.MapSqrt, e.Div(ab, e.Sub(e.K(1), ab))))
		eps := e.Div(e.Sub(e.Mul(sra, e.In(3)), pred), srm1)
		e.Add(e.Mul(pred, e.Fn(graph.MapSqrt, abp)), e.Mul(e.Fn(graph.MapSqrt, e.Sub(e.K(1), abp)), eps))
		b.Out(b.Emit(graph.OpExpr, in, []graph.Result{{Name: "next", Width: d}}, nil, graph.Attrs{Expr: e.Terms}, nil, nil)[0])
	case "time":
		x := b.In("x", 1+d/2)
		arg := mapOf(graph.MapMul, "arg", d/2, slice(x, "div", 1, d/2), slice(x, "t", 0, 1))
		s, co := mapOf(graph.MapSin, "sin", d/2, arg), mapOf(graph.MapCos, "cos", d/2, arg)
		b.Out(b.Emit(graph.OpConcat, []graph.ValueID{s, co}, []graph.Result{{Name: "pe", Width: d}}, nil, graph.Attrs{NHead: d / 2}, nil, nil)[0])
	case "fk":
		j := len(c.Parents)
		w := 18*j + 3
		x := b.In("x", w)
		gather := func(src graph.ValueID, name string, width int, at func(ix *graph.Index, row, col graph.Arg) graph.Arg) graph.ValueID {
			var ix graph.Index
			row, col := ix.In(graph.GatherRow), ix.In(graph.GatherCol)
			return b.Emit(graph.OpGatherElems, []graph.ValueID{src}, []graph.Result{{Name: name, Width: width}}, nil, ix.Attrs(at(&ix, row, col)), nil, nil)[0]
		}
		// Each joint's parent's rotation, times the joint's rest offset
		// from it: the bone the parent turns.
		rp := gather(x, "parent_rot", 9*j, func(ix *graph.Index, row, col graph.Arg) graph.Arg {
			jn := ix.Div(col, ix.K(9))
			return ix.Add(ix.Mul(row, ix.K(w)), ix.Add(ix.Mul(parentOf(ix, jn, c.Parents), ix.K(9)), ix.Rem(col, ix.K(9), jn)))
		})
		prod := mapOf(graph.MapMul, "bone_terms", 9*j, rp, slice(x, "rest", 9*j, 9*j))
		bone := b.Emit(graph.OpReduce, []graph.ValueID{prod}, []graph.Result{{Name: "bone", Width: 3 * j}}, nil, graph.Attrs{Fn: graph.MapAdd, Span: 3}, nil, nil)[0]
		depth := 0
		for i := range c.Parents {
			n := 0
			for k := i; k != 0; k = c.Parents[k] {
				n++
			}
			depth = max(depth, n)
		}
		pos := bone
		for range depth {
			up := gather(pos, "parent_pos", 3*j, func(ix *graph.Index, row, col graph.Arg) graph.Arg {
				jn := ix.Div(col, ix.K(3))
				return ix.Add(ix.Mul(row, ix.K(3*j)), ix.Add(ix.Mul(parentOf(ix, jn, c.Parents), ix.K(3)), ix.Rem(col, ix.K(3), jn)))
			})
			pos = b.Emit(graph.OpAdd, []graph.ValueID{up, bone}, []graph.Result{{Name: "pos", Width: 3 * j}}, nil, graph.Attrs{}, nil, nil)[0]
		}
		root := gather(x, "root", 3*j, func(ix *graph.Index, row, col graph.Arg) graph.Arg {
			jn := ix.Div(col, ix.K(3))
			return ix.Add(ix.Mul(row, ix.K(w)), ix.Add(ix.K(18*j), ix.Rem(col, ix.K(3), jn)))
		})
		b.Out(b.Emit(graph.OpAdd, []graph.ValueID{pos, root}, []graph.Result{{Name: "joints", Width: 3 * j}}, nil, graph.Attrs{}, nil, nil)[0])
	case "rows":
		x := b.In("x", d)
		y := mapOf(graph.MapSin, "y", d, x)
		var ix graph.Index
		t := ix.Add(ix.Mul(ix.In(graph.GatherRow), ix.K(3)), ix.K(1))
		at := ix.Rem(t, ix.K(2*c.Frames), ix.Div(t, ix.K(2*c.Frames)))
		b.Out(b.Emit(graph.OpGatherRows, []graph.ValueID{x, y}, []graph.Result{{Name: "rows", Width: d}}, nil, ix.Attrs(at), nil, nil)[0])
	case "steps":
		x := b.In("x", d)
		var ix graph.Index
		row := ix.In(graph.GatherRow)
		k := ix.Rem(row, ix.K(3), ix.Div(row, ix.K(3)))
		at := ix.Where(ix.Less(k, ix.K(1)), ix.In(graph.GatherStep), ix.Where(ix.Less(k, ix.K(2)), ix.In(graph.GatherStepPrev), ix.In(graph.GatherWindow)))
		b.Out(b.Emit(graph.OpGatherRows, []graph.ValueID{x}, []graph.Result{{Name: "rows", Width: d}}, nil, ix.Attrs(at), nil, nil)[0])
	case "input":
		x := b.In("x", d)
		p := b.Emit(graph.OpPicFloats, nil, []graph.Result{{Name: "pic", Width: d}}, nil, graph.Attrs{Offset: diffPicAt}, nil, nil)[0]
		b.Out(b.Emit(graph.OpAdd, []graph.ValueID{x, p}, []graph.Result{{Name: "sum", Width: d}}, nil, graph.Attrs{}, nil, nil)[0])
	}
	return b.G
}

// DiffusionWant is the case's piece as the publisher's code computes it
// (kimodo's DDIMSampler and ClassifierFreeGuidedModel "separated",
// PositionalEncoding's table at the step, joints_from_global_rots), in
// float32 where it is float32. Where wrong, the violation: the guidance
// weights swapped, sin and cos swapped, every joint hung from the root, the
// rows gathered from the first input alone, the step's three words rotated and the input read a word early.
func DiffusionWant(c DiffusionCase, wrong bool) []float32 {
	d := c.Dim
	switch c.Kind {
	case "input":
		at := diffPicAt
		if wrong {
			at--
		}
		pic := wordsF32(c.Words["picture"])
		out := make([]float32, c.Frames*d)
		for i := range out {
			out[i] = c.X[i] + pic[at+i]
		}
		return out
	case "rows":
		out := make([]float32, c.Frames*d)
		for r := range c.Frames {
			s := (3*r + 1) % (2 * c.Frames)
			for i := range d {
				switch {
				case s < c.Frames:
					out[r*d+i] = c.X[s*d+i]
				case !wrong:
					out[r*d+i] = float32(math.Sin(float64(c.X[(s-c.Frames)*d+i])))
				}
			}
		}
		return out
	case "steps":
		req := c.Words["request"]
		st, pr, wn := int(req[RequestStep]), int(req[RequestStepPrev]), int(req[RequestWindow])
		if wrong {
			st, pr, wn = pr, wn, st
		}
		out := make([]float32, c.Frames*d)
		for r := range c.Frames {
			s := [3]int{st, pr, wn}[r%3]
			copy(out[r*d:(r+1)*d], c.X[s*d:])
		}
		return out
	case "step":
		wt, wc := float32(diffWText), float32(diffWCons)
		if wrong {
			wt, wc = wc, wt
		}
		ab, abp := float32(diffAbar), float32(diffAbarP)
		sra := 1 / float32(math.Sqrt(float64(ab)))
		srm1 := 1 / float32(math.Sqrt(float64(ab/(1-ab))))
		out := make([]float32, c.Frames*d)
		for r := range c.Frames {
			x := c.X[r*4*d:]
			for i := range d {
				t, cn, u, xt := x[i], x[d+i], x[2*d+i], x[3*d+i]
				pred := u + wt*(t-u) + wc*(cn-u)
				eps := (sra*xt - pred) / srm1
				out[r*d+i] = pred*float32(math.Sqrt(float64(abp))) + float32(math.Sqrt(float64(1-abp)))*eps
			}
		}
		return out
	case "time":
		out := make([]float32, c.Frames*d)
		for r := range c.Frames {
			x := c.X[r*(1+d/2):]
			for k := range d / 2 {
				a := float64(x[0] * x[1+k])
				s, co := float32(math.Sin(a)), float32(math.Cos(a))
				if wrong {
					s, co = co, s
				}
				out[r*d+2*k], out[r*d+2*k+1] = s, co
			}
		}
		return out
	}
	j := len(c.Parents)
	w := 18*j + 3
	out := make([]float32, c.Frames*3*j)
	for r := range c.Frames {
		x := c.X[r*w:]
		pos := make([][3]float32, j)
		for i := 1; i < j; i++ {
			p := c.Parents[i]
			if wrong {
				p = 0
			}
			for a := range 3 {
				var s float32
				for k := range 3 {
					s += x[9*p+3*a+k] * x[9*j+9*i+k]
				}
				pos[i][a] = pos[p][a] + s
			}
		}
		for i := range j {
			for a := range 3 {
				out[r*3*j+3*i+a] = pos[i][a] + x[18*j+a]
			}
		}
	}
	return out
}

// TestComposedCPUDiffusion runs DiffusionCases' pieces on the CPU, each
// against the publisher's arithmetic within 1e-10 NMSE, and each held to
// its violation (DiffusionWant's wrong), which must fail.
func TestComposedCPUDiffusion(t *testing.T) { gateComposedCPUDiffusion(t, hostArm()) }
func gateComposedCPUDiffusion(t *testing.T, cpuOn cpuArm) {
	ran := 0
	for _, c := range DiffusionCases() {
		g := DiffusionGraph(c)
		_, codes, err := Default().Form(Request{Graph: g, Formats: map[jlm.Role]jlm.Type{}, Step: Step{Rows: c.Frames, Page: 64, Keys: 1}, Device: cpuDevice(cpuOn)})
		if err != nil {
			t.Fatalf("%v: %v", c, err)
		}
		vals := map[graph.ValueID][]uint32{g.In[0]: append([]uint32{}, f32Words(c.X)...)}
		if err := runCPUGridValues(cpuOn, codes, g, vals, [3][]uint32{}, c.Tables(), func(graph.ValueID) int { return c.Frames }, nil); err != nil {
			t.Fatalf("%v: %v", c, err)
		}
		got := wordsF32(vals[g.Out[0]])[:c.Frames*c.Width()]
		if e := cpuNMSE(got, DiffusionWant(c, false)); math.IsNaN(e) || !(e < 1e-10) {
			t.Errorf("%v: NMSE %.3e against the publisher's arithmetic", c, e)
			continue
		}
		if e := cpuNMSE(got, DiffusionWant(c, true)); !(e > 1e-6) {
			t.Errorf("%v: VIOLATION: the wrong piece is within %.3e", c, e)
			continue
		}
		ran++
	}
	if ran != len(DiffusionCases()) {
		t.Fatalf("%d of %d cases held", ran, len(DiffusionCases()))
	}
	t.Logf("%d pieces of a diffusion step and its motion composed", ran)
}

// Width is the case's output width.
func (c DiffusionCase) Width() int { return c.Dim }

// diffTerms builds an OpExpr's terms: each method appends one and returns it.
type diffTerms struct{ Terms []graph.Term }

func (e *diffTerms) In(k int) graph.Arg           { return graph.Arg{Kind: graph.ArgIn, Index: k} }
func (e *diffTerms) K(v float64) graph.Arg        { return graph.Arg{Kind: graph.ArgConst, Const: v} }
func (e *diffTerms) Add(a, b graph.Arg) graph.Arg { return e.Fn(graph.MapAdd, a, b) }
func (e *diffTerms) Sub(a, b graph.Arg) graph.Arg { return e.Fn(graph.MapSub, a, b) }
func (e *diffTerms) Mul(a, b graph.Arg) graph.Arg { return e.Fn(graph.MapMul, a, b) }
func (e *diffTerms) Div(a, b graph.Arg) graph.Arg { return e.Fn(graph.MapDiv, a, b) }
func (e *diffTerms) Fn(f graph.MapFn, a ...graph.Arg) graph.Arg {
	t := graph.Term{Fn: f}
	copy(t.Args[:], a)
	e.Terms = append(e.Terms, t)
	return graph.Arg{Kind: graph.ArgTerm, Index: len(e.Terms) - 1}
}
