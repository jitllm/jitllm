package model

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestAStatedPictureBlockIsTheBuiltOne holds that a picture block the
// container STATES is the block the engine used to build in Go, op for op.
//
// The gates that convert a GGUF pair cannot show this: those containers state
// no graphs for a run, so the builder runs and they pass whatever the stated
// path does. This converts a source that states them and holds the two
// against each other.
func TestAStatedPictureBlockIsTheBuiltOne(t *testing.T) {
	dir := testmodels.Path("synth-hf-qwen35")
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
	}
	for _, c := range []struct {
		name string
		opts []convert.Option
	}{
		{"as the source holds it", nil},
		// Quantized too: the roles a tower holds and the widths it binds are
		// not the same as unquantized. This fixture's matrices still land on
		// whole blocks, so it does NOT cover a matrix stored wider than its
		// row -- convert.TestAStatedMatVecReadsItsMatrixsWidth does that.
		{"quantized", []convert.Option{convert.WithQ8()}},
	} {
		t.Run(c.name, func(t *testing.T) { statedIsBuilt(t, dir, c.opts) })
	}
}

func statedIsBuilt(t *testing.T, dir string, opts []convert.Option) {
	t.Helper()
	dst := filepath.Join(t.TempDir(), "stated.jlm")
	if _, err := convert.FromSafetensors(dir, dst, jlm.Fingerprint{Host: "test"}, opts...); err != nil {
		t.Fatalf("converting %s: %v", dir, err)
	}
	m, err := Open(dst)
	if err != nil {
		t.Fatalf("opening what it wrote: %v", err)
	}
	defer m.Close()

	gs := m.runGraphs(jlm.ReadsPixels)
	if gs == nil {
		t.Fatal("VIOLATION: the container states no graphs for its picture blocks, so this gate proved nothing")
	}
	v := m.Container.Vision()
	if v == nil || v.Tower == nil {
		t.Fatal("VIOLATION: the container states no picture side")
	}
	for i := range int(v.NLayer) {
		at := m.segBase + i
		stated, err := m.statedRunBlock(gs, i, at)
		if err != nil {
			t.Fatalf("the stated picture block %d: %v", i, err)
		}
		built, err := towerBlock(at, i, v.Tower, v, m.TowerFacts(int32(i)))
		if err != nil {
			t.Fatalf("the built picture block %d: %v", i, err)
		}
		samePictureBlock(t, i, stated, built)
	}
	t.Logf("the container states %d picture blocks and each is the block the engine built", v.NLayer)
}

// samePictureBlock holds two graphs of one block to each other: the same ops
// in the same order, over as many values, binding the same weights and
// reading the same histories.
func samePictureBlock(t *testing.T, i int, got, want *graph.Graph) {
	t.Helper()
	if got.Block != want.Block {
		t.Errorf("VIOLATION: picture block %d is block %d stated and %d built", i, got.Block, want.Block)
	}
	if len(got.Ops) != len(want.Ops) {
		t.Fatalf("VIOLATION: picture block %d states %d ops and the built one has %d\n  stated: %v\n   built: %v",
			i, len(got.Ops), len(want.Ops), opKinds(got), opKinds(want))
	}
	if len(got.Values) != len(want.Values) {
		t.Errorf("VIOLATION: picture block %d states %d values and the built one has %d",
			i, len(got.Values), len(want.Values))
	}
	for j := range got.Ops {
		a, b := &got.Ops[j], &want.Ops[j]
		if a.Kind != b.Kind {
			t.Errorf("VIOLATION: picture block %d op %d is %v stated and %v built", i, j, a.Kind, b.Kind)
			continue
		}
		if len(a.Weight) != len(b.Weight) {
			t.Errorf("VIOLATION: picture block %d op %d (%v) binds %d weights stated and %d built",
				i, j, a.Kind, len(a.Weight), len(b.Weight))
			continue
		}
		for k := range a.Weight {
			if a.Weight[k].Role != b.Weight[k].Role {
				t.Errorf("VIOLATION: picture block %d op %d (%v) binds %v stated and %v built",
					i, j, a.Kind, a.Weight[k].Role, b.Weight[k].Role)
			}
		}
		// The attributes are the arithmetic: a block that lost Bidir attends
		// causally over a picture, one that lost its scale divides by the
		// wrong number, and both run at the same speed.
		ga, wa := a.Attr, b.Attr
		// A rotary of no scaling is written either 0 or 1 across this tree,
		// and scaleOne is what says they are the same thing; the comparison
		// uses it rather than calling two spellings of no scaling a difference.
		ga.Mscale, wa.Mscale = scaleOne(ga.Mscale), scaleOne(wa.Mscale)
		if !reflect.DeepEqual(ga, wa) {
			t.Errorf("VIOLATION: picture block %d op %d (%v) states attributes %+v and the built one %+v",
				i, j, a.Kind, ga, wa)
		}
		if len(a.In) != len(b.In) || len(a.Out) != len(b.Out) {
			t.Errorf("VIOLATION: picture block %d op %d (%v) takes %d operands and writes %d stated, %d and %d built",
				i, j, a.Kind, len(a.In), len(a.Out), len(b.In), len(b.Out))
			continue
		}
		for k := range a.In {
			if got.Values[a.In[k]].Width != want.Values[b.In[k]].Width {
				t.Errorf("VIOLATION: picture block %d op %d (%v) operand %d is %d wide stated and %d built",
					i, j, a.Kind, k, got.Values[a.In[k]].Width, want.Values[b.In[k]].Width)
			}
		}
		for k := range a.Out {
			if got.Values[a.Out[k]].Width != want.Values[b.Out[k]].Width {
				t.Errorf("VIOLATION: picture block %d op %d (%v) writes %d wide stated and %d built",
					i, j, a.Kind, got.Values[a.Out[k]].Width, want.Values[b.Out[k]].Width)
			}
		}
		if len(a.Reads) != len(b.Reads) {
			t.Errorf("VIOLATION: picture block %d op %d (%v) reads %d histories stated and %d built",
				i, j, a.Kind, len(a.Reads), len(b.Reads))
			continue
		}
		for k := range a.Reads {
			if a.Reads[k] != b.Reads[k] {
				t.Errorf("VIOLATION: picture block %d op %d (%v) reads %+v stated and %+v built",
					i, j, a.Kind, a.Reads[k], b.Reads[k])
			}
		}
	}
}

func opKinds(g *graph.Graph) []string {
	out := make([]string, len(g.Ops))
	for i := range g.Ops {
		out[i] = g.Ops[i].Kind.String()
	}
	return out
}
