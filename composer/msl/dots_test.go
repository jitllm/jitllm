package msl

import (
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/composer/ir"
)

// TestAKernelCarriesOnlyTheDotsItCalls: the four MSL shapes ir.OpDot4 lowers
// to are definitions the emitter writes under the kernel's own ops, as the
// matrix header is -- what reaches the device is formed for the kernel in
// front of it (RULE 8), not a fixed block every form carries. A kernel calling
// one carries that one, a kernel calling two carries both, and a kernel with
// no byte dot carries none. The violation is the unconditional preamble this
// replaced: it passes every arm that asks for a definition and fails every arm
// that asks for its absence.
func TestAKernelCarriesOnlyTheDotsItCalls(t *testing.T) {
	// dots builds out[i] = <acc> over two packed words of in, through the
	// builder calls a caller names.
	dots := func(t *testing.T, name string, out ir.Type, f func(b *ir.Builder, a, x, acc ir.Value) ir.Value) *ir.Kernel {
		t.Helper()
		b := ir.New(name, [3]int{32, 1, 1})
		in := b.Param("in", ir.U32)
		o := b.Param("out", out)
		i := b.Add(ir.U32, b.Mul(ir.U32, b.CTAID(), b.NTID()), b.TID())
		a, x := b.Load(ir.U32, in, i, 0), b.Load(ir.U32, in, i, 1)
		b.Store(o, i, f(b, a, x, b.Const(ir.I32, 0)), 0)
		k, err := b.Done()
		if err != nil {
			t.Fatal(err)
		}
		return k
	}

	for _, c := range []struct {
		name  string
		build func(*testing.T) *ir.Kernel
		want  []string
	}{
		{"an int accumulator", func(t *testing.T) *ir.Kernel {
			return dots(t, "dot", ir.I32, func(b *ir.Builder, a, x, acc ir.Value) ir.Value {
				return b.Dot4(a, x, acc)
			})
		}, []string{"jitllm_dot4"}},
		{"bounded operands", func(t *testing.T) *ir.Kernel {
			return dots(t, "dotb", ir.I32, func(b *ir.Builder, a, x, acc ir.Value) ir.Value {
				return b.Dot4Bounded(a, x, acc)
			})
		}, []string{"jitllm_dot4b"}},
		{"an accumulator carried in float", func(t *testing.T) *ir.Kernel {
			return dots(t, "dotf", ir.F32, func(b *ir.Builder, a, x, acc ir.Value) ir.Value {
				return b.CvtF32(b.Dot4(a, x, acc))
			})
		}, []string{"jitllm_dot4f"}},
		{"bounded and carried in float", func(t *testing.T) *ir.Kernel {
			return dots(t, "dotbf", ir.F32, func(b *ir.Builder, a, x, acc ir.Value) ir.Value {
				return b.CvtF32(b.Dot4Bounded(a, x, acc))
			})
		}, []string{"jitllm_dot4bf"}},
		{"two shapes in one kernel", func(t *testing.T) *ir.Kernel {
			return dots(t, "dotboth", ir.I32, func(b *ir.Builder, a, x, acc ir.Value) ir.Value {
				return b.Add(ir.I32, b.Dot4(a, x, acc), b.Dot4Bounded(a, x, acc))
			})
		}, []string{"jitllm_dot4", "jitllm_dot4b"}},
		{"no byte dot", func(t *testing.T) *ir.Kernel {
			return dots(t, "nodot", ir.U32, func(b *ir.Builder, a, x, acc ir.Value) ir.Value {
				return b.Add(ir.U32, a, x)
			})
		}, nil},
	} {
		t.Run(c.name, func(t *testing.T) {
			src, err := Emit(c.build(t))
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(src, "#include <metal_stdlib>") {
				t.Fatalf("no standard library in:\n%s", src)
			}
			for _, h := range dotHelpers() {
				// "(uint" is the definition's parameter list; a call of the
				// same name passes values.
				defined := strings.Contains(src, h.name+"(uint")
				if want := slices.Contains(c.want, h.name); defined != want {
					t.Errorf("%s defined = %v, want %v, in:\n%s", h.name, defined, want, src)
				}
			}
			for _, w := range c.want {
				if !strings.Contains(src, w+"(v") {
					t.Errorf("%s is defined and never called in:\n%s", w, src)
				}
			}
		})
	}
}
