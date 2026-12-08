package convert

import (
	"math"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// TestStatedTrigIsTheReference states a heading's angular velocity -- the
// angle between two headings, each recomputed from its angle, scaled by a
// rate -- in the op language and reads it against math's, over angles that
// cross every quadrant; a constant's sine folds to its number. The arguments
// of the atan2 swapped, or a sine read as a cosine, are told from it.
func TestStatedTrigIsTheReference(t *testing.T) {
	const src = "30 * atan2(sin(b) * cos(a) - cos(b) * sin(a), cos(b) * cos(a) + sin(b) * sin(a)) + sin(0.5) * a"
	e, err := statedExpr(src, nil, map[string]uint32{"a": 0, "b": 1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	var a, b []float64
	for i := range 64 {
		a = append(a, float64(i-32)*0.2)
		b = append(b, float64(i-32)*0.2+float64(i%7-3)*0.4)
	}
	ref := func(sw bool, cosForSin bool) []float64 {
		out := make([]float64, len(a))
		for i := range a {
			s := func(x float64) float64 {
				if cosForSin {
					return math.Cos(x)
				}
				return math.Sin(x)
			}
			y, x := s(b[i])*math.Cos(a[i])-math.Cos(b[i])*s(a[i]), math.Cos(b[i])*math.Cos(a[i])+s(b[i])*s(a[i])
			if sw {
				y, x = x, y
			}
			out[i] = 30*math.Atan2(y, x) + math.Sin(0.5)*a[i]
		}
		return out
	}
	got := evalExpr(t, &e, [][]float64{a, b}, nil)
	if worst, ok := agrees(got, ref(false, false)); !ok {
		t.Fatalf("the stated velocity is %.3e from the reference", worst)
	}
	folded := false
	for _, tm := range e.Terms {
		for _, g := range tm.Args {
			folded = folded || g.Kind == jlm.ArgConst && g.Value == float32(math.Sin(0.5))
		}
		if tm.Fn == jlm.FnSin && tm.Args[0].Kind == jlm.ArgConst {
			t.Fatalf("sin of a constant left unfolded")
		}
	}
	if !folded {
		t.Fatal("sin(0.5) did not fold to its number")
	}
	for _, v := range []struct {
		name string
		want []float64
	}{{"atan2's arguments swapped", ref(true, false)}, {"a sine read as a cosine", ref(false, true)}} {
		if worst, ok := agrees(got, v.want); ok {
			t.Errorf("%s still agrees (%.3e)", v.name, worst)
		}
	}
}
