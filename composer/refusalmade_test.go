package composer

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// refuseMap stands in for Regs refusing, as Regs does (PressureError), the
// kernel writing a row of N elements until it is formed with nothing left
// to give up: no loop across lanes.
type refuseMap struct{ N int }

// writesRow reports whether k writes a row of n elements.
func writesRow(k *Kernel, n int) bool {
	return slices.ContainsFunc(k.Bufs, func(b Buf) bool {
		return b.Kind == BufOut && (len(b.Shape) > 0 && b.Shape[len(b.Shape)-1] == n || len(b.Shape) == 0 && b.Extent == n)
	})
}

func (refuseMap) Name() string { return "refusemap" }

func (p refuseMap) Apply(ks []*Kernel, d Device) ([]*Kernel, error) { return applyKernels(p, ks, d) }

func (p refuseMap) Kernel(k *Kernel, d Device) ([]*Kernel, bool, error) {
	if !writesRow(k, p.N) || k.Unvector {
		return nil, false, nil
	}
	return nil, false, &PressureError{Made: [][]MadeAt{k.made()}, Err: fmt.Errorf("%s: %w", k.Name, ErrRegisterPressure)}
}

// TestARefusalTakesApartOnlyItsKernel forms a projection beside a map of
// the same part that the registers refuse until the map has nothing left
// to give up. The map is formed unfused and with no loop across lanes; the
// projection's int8 dot is still fused into the combine that scales it, one
// kernel with a loop across lanes, as in the form no refusal met. A refusal
// that took apart every kernel of its part, as the part-wide fallbacks did,
// leaves the dot a kernel of its own and fails.
func TestARefusalTakesApartOnlyItsKernel(t *testing.T) {
	const k, rows, n = 256, 64, 40
	b := graph.New()
	x := b.In("x", k)
	b.Out(b.MatVec(x, jlm.RoleAttnQ, rows))
	z := b.In("z", n)
	b.Out(b.Emit(graph.OpMap, []graph.ValueID{z, z}, []graph.Result{{Name: "sq", Width: n}}, nil, graph.Attrs{Fn: graph.MapMul}, nil, nil)[0])
	req := Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleAttnQ: jlm.TypeQ4S},
		Step: Step{Rows: 1, Page: 64, Keys: 1, ActWindow: 32}, Device: cpuDevice(hostArm())}

	refusing := Default()
	p := refusing.Profile(DeviceCPU)
	at := slices.IndexFunc(p.Passes, func(q Pass) bool { return q.Name() == Regs{}.Name() })
	if at < 0 {
		t.Fatal("the CPU's profile has no regs pass")
	}
	p.Passes = slices.Insert(slices.Clone(p.Passes), at, Pass(refuseMap{N: n}))
	refusing.SetProfile(DeviceCPU, p)

	form := func(r *Registry) (proj []*Kernel, sq *Kernel) {
		ks, _, err := r.FormKernels(req)
		if err != nil {
			t.Fatal(err)
		}
		for _, kn := range ks {
			switch {
			case slices.ContainsFunc(kn.Bufs, func(bf Buf) bool { return bf.Operand.Kind == OperandWeight }):
				proj = append(proj, kn)
			case writesRow(kn, n):
				sq = kn
			}
		}
		if sq == nil {
			t.Fatal("no kernel formed the map")
		}
		return proj, sq
	}
	lanes := func(kn *Kernel) bool {
		return slices.ContainsFunc(kn.Loops, func(l Loop) bool { return l.Lanes > 0 })
	}
	whole := func(arm string, proj []*Kernel) {
		if len(proj) != 1 || !strings.Contains(proj[0].Name, "+") || !lanes(proj[0]) || proj[0].Unfused || proj[0].Unvector {
			var names []string
			for _, kn := range proj {
				names = append(names, fmt.Sprintf("%s (unfused %v, unvector %v, lanes %v)", kn.Name, kn.Unfused, kn.Unvector, lanes(kn)))
			}
			t.Fatalf("%s: the projection formed %v, want its dot fused into its combine, one kernel across lanes", arm, names)
		}
	}

	proj, sq := form(Default())
	whole("no refusal", proj)
	if sq.Unvector {
		t.Fatal("the map was formed with no loop across lanes where nothing refused it")
	}
	proj, sq = form(refusing)
	if !sq.Unvector || !sq.Unfused {
		t.Fatalf("the refused map was formed unfused %v, with no loop across lanes %v: the refusal took nothing from it", sq.Unfused, sq.Unvector)
	}
	whole("the map refused", proj)
	t.Logf("the refused map formed apart, the projection beside it %s", proj[0].Name)
}

// TestARefusalSplitsItsKernelsExpression holds the first fallback of a
// refusal to the expression of the kernel refused: the largest one formed
// whole among what that kernel was made of, never a larger one of another
// kernel of the same part; and each later fallback to that kernel's
// primitives.
func TestARefusalSplitsItsKernelsExpression(t *testing.T) {
	a := Operand{Kind: OperandValue, Value: 1, Name: "a"}
	c := Operand{Kind: OperandValue, Value: 2, Name: "c"}
	other := Operand{Kind: OperandValue, Value: 3, Name: "other"}
	made := []MadeAt{{0, a}, {0, c}}
	refused := func() *PressureError {
		return &PressureError{Made: [][]MadeAt{made}, Err: fmt.Errorf("map: %w", ErrRegisterPressure)}
	}
	sp := newExprSplit()
	sp.whole[0] = []exprSize{{exprAt{0, 1}, a, 30}, {exprAt{0, 3}, other, 90}, {exprAt{0, 2}, c, 20}}
	if !sp.splitRefused(refused()) {
		t.Fatal("the refusal changed nothing")
	}
	if !sp.terms[exprAt{0, 1}] || sp.terms[exprAt{0, 3}] || sp.terms[exprAt{0, 2}] {
		t.Fatalf("the refusal split %v, want the refused kernel's largest expression (a) alone", sp.terms)
	}
	for _, step := range []string{"unfused", "unvector"} {
		if !sp.splitRefused(refused()) {
			t.Fatalf("the refusal changed nothing at %s", step)
		}
	}
	if sp.splitRefused(refused()) {
		t.Fatal("a refusal with nothing left to give up changed a part")
	}
	for _, o := range []Operand{a, c} {
		var kn Kernel
		sp.mark(&kn, 0, o)
		if !kn.Unfused || !kn.Unvector {
			t.Errorf("%s, a primitive of the refused kernel: unfused %v, unvector %v", o.Name, kn.Unfused, kn.Unvector)
		}
	}
	for _, at := range []MadeAt{{0, other}, {1, a}} {
		var kn Kernel
		sp.mark(&kn, at.Of, at.Out)
		if kn.Unfused || kn.Unvector {
			t.Errorf("%s of part %d, no primitive of the refused kernel: unfused %v, unvector %v", at.Out.Name, at.Of, kn.Unfused, kn.Unvector)
		}
	}
}
