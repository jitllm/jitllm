package convert

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/tok/jinja"
)

// denseFactsOf is what a container stores outside a tower's blocks, as the
// engine reads it (model.Model.TowerFacts of jlm.DenseBlock).
func denseFactsOf(f *jlm.File) graph.Facts {
	inv := map[jlm.Role]graph.Shape{}
	for i := range f.Entries() {
		e := &f.Entries()[i]
		if e.Block != jlm.DenseBlock || e.Owner != jlm.OwnerOther || e.Index >= 0 {
			continue
		}
		sh := graph.Shape{K: e.K()}
		flat := true
		for d := 1; d < int(e.NDim); d++ {
			if e.Dims[d] != 1 {
				flat = false
			}
		}
		if e.NDim >= 2 && !flat {
			sh.Rows = 1
			for d := 1; d < int(e.NDim); d++ {
				sh.Rows *= int(e.Dims[d])
			}
		}
		inv[e.Role] = sh
	}
	return graph.Facts{Inventory: inv}
}

// sourceOfFile is a source holding the tensors a container stores and its
// vocabulary, enough for a statement to be built over the inventory it binds
// and over the pieces it tokenizes: a head that marks rows counts the ids of
// the piece between them.
func sourceOfFile(f *jlm.File) *jlm.Source {
	s := &jlm.Source{Config: f.Config(), Vision: f.Vision(), Vocab: f.Vocab()}
	for i := range f.Entries() {
		e := &f.Entries()[i]
		s.Tensors = append(s.Tensors, jlm.Tensor{Role: e.Role, Block: e.Block, Index: e.Index,
			Owner: e.Owner, Type: e.Type, NDim: e.NDim, Dims: e.Dims})
	}
	return s
}

// TestAStatedEntryIsTheLoweredOne holds that a tower's entry stated as a graph
// is the graph its opcode program lowers to: the same ops in the same order,
// over values of the same widths, binding the same weights, with the same
// attributes.
//
// The program is the oracle here, exactly as the Go block builder was the
// oracle for a picture block's statement -- and for the same reason. What it
// lowers to is what the engine runs today, so a statement that differs from it
// changes a tower's arithmetic, and the end-to-end gates cannot see most of
// what could differ: a patchify over the wrong window, a matrix read at the
// wrong stride and a merge of the wrong span all encode a picture, all differ
// from a blank, and all give the wrong rows.
func TestAStatedEntryIsTheLoweredOne(t *testing.T) {
	stated, ran := 0, 0
	for _, name := range everyTowerFixture() {
		t.Run(name, func(t *testing.T) {
			// Counted before it is held, so a family that FAILS is not also
			// reported as a family whose fixtures are missing.
			ran++
			if statedTowerGraphs(t, name) {
				stated++
			}
		})
	}
	if ran == 0 {
		t.Skip("no family's fixtures are on this box")
	}
	t.Logf("%d of %d families state their entry and head as graphs", stated, ran)
}

// towerFixtureConfig is the publisher's config a fixture converts with, where
// its GGUF does not hold what the converter reads: MiniCPM-V's names LongRoPE
// and holds none of its factors, so without the config the conversion is
// refused and a gate reads a refusal in place of the thing it holds.
func towerFixtureConfig(name string) []Option {
	cfg := map[string]string{
		"synth-minicpmv": "vlmb/fixtures/synth-minicpmv/config.json",
	}[name]
	if cfg == "" {
		return nil
	}
	return []Option{WithModelConfig(testmodels.Path(cfg))}
}

// everyTowerFixture is every family whose entry and head a fixture pair holds
// to its program. A family added to the library is added here, stated or not:
// what it shows while it is unstated is how much of the opcode program is
// left (RULE 11d).
func everyTowerFixture() []string {
	return []string{
		"synth-gemma4v", "synth-glm4v", "synth-glm4vmoe", "synth-hunyuanvl",
		"synth-janus", "synth-kimivl", "synth-lfm2vl", "synth-llama4v",
		"synth-minicpmv", "synth-paddleocrvl", "synth-phi4v", "synth-pixtral", "synth-qwen25vl",
		"synth-qwen2vl", "synth-qwen35vl", "synth-qwen3vl", "synth-qwen3vlmoe",
		"synth-smolvlm2",
	}
}

// probeGrid is a grid at least w by h that every step dividing the grid
// divides exactly, read off the container's own class graphs -- the ones the
// converter lowered from the programs' extents, so the grid comes from the
// programs and not from the statement being held to them.
//
// The two derivations agree only on such a grid: a step counts its rows off
// the total when a count comes in (floor) and off each side of the grid when
// an extent does (two ceilings). Where a family's geometry forces both sides
// to a multiple of its merge -- every family's does, which is what makes its
// reference's reshape exact -- that is the same number. A grid of 16 rows
// down pooled by 3 is not a picture any of them has, and holding a statement
// over one compares two answers to a question neither is asked.
func probeGrid(t *testing.T, tw *jlm.Tower, w, h int) (int, int) {
	t.Helper()
	gcd := func(a, b int) int {
		for b != 0 {
			a, b = b, a%b
		}
		return a
	}
	cw, ch := 1, 1
	for _, s := range []string{tw.EntryGraph, tw.HeadGraph} {
		if s == "" {
			continue
		}
		g, err := graph.DecodeUnverified([]byte(s), -1)
		if err != nil {
			t.Fatalf("the container's class graph: %v", err)
		}
		for i := range g.Values {
			e := &g.Values[i].Extent
			if d := int(e.WDiv); d > 1 {
				cw = cw / gcd(cw, d) * d
			}
			if d := int(e.HDiv); d > 1 {
				ch = ch / gcd(ch, d) * d
			}
		}
	}
	return (w + cw - 1) / cw * cw, (h + ch - 1) / ch * ch
}

// statedTowerGraphs holds one family's stated entry and head to what its
// programs lower to, and reports whether it states them at all.
func statedTowerGraphs(t *testing.T, name string) bool {
	t.Helper()
	src, mm := testmodels.Path(name+".gguf"), testmodels.Path("mmproj-"+name+".gguf")
	for _, p := range []string{src, mm} {
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
		}
	}
	dst := filepath.Join(t.TempDir(), name+".jlm")
	if _, err := FromGGUFs(src, mm, dst, jlm.Fingerprint{Writer: "gate"}, towerFixtureConfig(name)...); err != nil {
		t.Fatal(err)
	}
	f, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	v := f.Vision()
	if v == nil || v.Tower == nil {
		t.Fatal("VIOLATION: the container states no tower, so this gate proved nothing")
	}
	tw := v.Tower
	facts := denseFactsOf(f)

	// The oracle: the program over a picture of one class, about 24 patches
	// across and 16 down, as the engine lowers it at load.
	gw, gh := probeGrid(t, tw, 24, 16)
	rows := gw * gh
	P := int(tw.Entry.Ops[0].Span)
	ob := graph.NewBlock(-1)
	px := ob.In("px", 3*P*P)
	out, err := graph.LowerProgram(ob, tw, &tw.Entry, []graph.ValueID{px}, rows, facts)
	if err != nil {
		t.Fatalf("lowering the entry's program: %v", err)
	}
	ob.Out(out)
	if err := graph.Verify(ob.G, facts); err != nil {
		t.Fatalf("the lowered entry: %v", err)
	}

	// The statement: the same entry as a graph, bound to the same class.
	lt, _, err := libraryTower(v.Projector)
	if err != nil {
		t.Fatal(err)
	}
	if lt == nil || lt.EntryGraph == nil {
		t.Logf("%v states no graph for its entry yet", v.Projector)
		return false
	}
	names, err := readTensorNames()
	if err != nil {
		t.Fatal(err)
	}
	s := sourceOfFile(f)
	geom := visionGeom(v, 0)
	tower := towerGraphFacts(s, geom, jinja.NewDict(), tw)
	if err := lt.EntryGraph.check(names.forTower(), towerFactNames(s, geom, jinja.NewDict(), tw)...); err != nil {
		t.Fatalf("the entry's statement: %v", err)
	}
	used, err := usedGraphs(lt.EntryGraph)
	if err != nil {
		t.Fatal(err)
	}
	g, err := towerGraphOf(runConfig(v), s, jlm.OwnerOther, lt.EntryGraph, used,
		jinja.NewDict(), tower, names, [2]int{gw, gh}, nil)
	if err != nil {
		t.Fatalf("the entry's stated graph: %v", err)
	}
	if err := g.Bind(gw, gh); err != nil {
		t.Fatalf("binding a %d by %d grid: %v", gw, gh, err)
	}
	sameTowerGraph(t, "the entry", g, ob.G)

	// The head, over the rows the entry leaves: where the extents are, since
	// a head reshapes rows and a block never does.
	if lt.HeadGraph == nil {
		t.Logf("%v states no graph for its head yet", v.Projector)
		return false
	}
	if err := lt.HeadGraph.check(names.forTower(), towerFactNames(s, geom, jinja.NewDict(), tw)...); err != nil {
		t.Fatalf("the head's statement: %v", err)
	}
	hused, err := usedGraphs(lt.HeadGraph)
	if err != nil {
		t.Fatal(err)
	}
	hb := graph.NewBlock(-1)
	hin := hb.In("rows", int(v.NEmbd))
	hout, err := graph.LowerProgram(hb, tw, &tw.Head, []graph.ValueID{hin}, rows, facts)
	if err != nil {
		t.Fatalf("lowering the head's program: %v", err)
	}
	hb.Out(hout)
	if err := graph.Verify(hb.G, facts); err != nil {
		t.Fatalf("the lowered head: %v", err)
	}
	hg, err := towerGraphOf(runConfig(v), s, jlm.OwnerOther, lt.HeadGraph, hused,
		jinja.NewDict(), tower, names, [2]int{gw, gh}, nil)
	if err != nil {
		t.Fatalf("the head's stated graph: %v", err)
	}
	if err := hg.Bind(gw, gh); err != nil {
		t.Fatalf("binding the head to a %d by %d grid: %v", gw, gh, err)
	}
	sameTowerGraph(t, "the head", hg, hb.G)
	return true
}

// sameTowerGraph holds got to want op for op: the comparison a statement is
// held to, which is what found four defects in the picture blocks' statements
// that no end-to-end gate could see.
func sameTowerGraph(t *testing.T, what string, got, want *graph.Graph) {
	t.Helper()
	// Each op with what it writes, since an op count that differs is almost
	// always a value one side reads at a width the other does not.
	kinds := func(g *graph.Graph) []string {
		out := make([]string, len(g.Ops))
		for i := range g.Ops {
			o := &g.Ops[i]
			out[i] = o.Kind.String()
			if len(o.Out) > 0 {
				v := &g.Values[o.Out[0]]
				out[i] = fmt.Sprintf("%v(%dx%d)", o.Kind, v.Width, v.Rows)
			}
		}
		return out
	}
	if len(got.Ops) != len(want.Ops) {
		t.Fatalf("VIOLATION: %s states %d ops and its program lowers to %d\n  stated: %v\n  lowered: %v",
			what, len(got.Ops), len(want.Ops), kinds(got), kinds(want))
	}
	for i := range got.Ops {
		a, b := &got.Ops[i], &want.Ops[i]
		if a.Kind != b.Kind {
			t.Errorf("VIOLATION: %s op %d is %v stated and %v lowered", what, i, a.Kind, b.Kind)
			continue
		}
		if len(a.Weight) != len(b.Weight) {
			t.Errorf("VIOLATION: %s op %d (%v) binds %d weights stated and %d lowered",
				what, i, a.Kind, len(a.Weight), len(b.Weight))
		} else {
			for k := range a.Weight {
				if a.Weight[k] != b.Weight[k] {
					t.Errorf("VIOLATION: %s op %d (%v) binds %+v stated and %+v lowered",
						what, i, a.Kind, a.Weight[k], b.Weight[k])
				}
			}
		}
		ga, wa := a.Attr, b.Attr
		// No scaling is written either 0 or 1 across this tree; the two
		// spellings are the same rotary, not a difference.
		one := func(x float64) float64 {
			if x == 0 {
				return 1
			}
			return x
		}
		ga.Mscale, wa.Mscale = one(ga.Mscale), one(wa.Mscale)
		// A program carries its epsilon as a float32 (jlm.TowerOp.Eps), so a
		// statement naming 1e-5 and a program carrying it are the same number
		// at the only precision the container has for it.
		ga.Eps, wa.Eps = float64(float32(ga.Eps)), float64(float32(wa.Eps))
		if !reflect.DeepEqual(ga, wa) {
			t.Errorf("VIOLATION: %s op %d (%v) states attributes\n  %+v\nand its program lowers to\n  %+v",
				what, i, a.Kind, ga, wa)
		}
		if len(a.In) != len(b.In) || len(a.Out) != len(b.Out) {
			t.Errorf("VIOLATION: %s op %d (%v) takes %d operands and writes %d stated, %d and %d lowered",
				what, i, a.Kind, len(a.In), len(a.Out), len(b.In), len(b.Out))
			continue
		}
		// Rows is compared EXACTLY, because 0 and a number are not the same
		// claim: 0 is the call's live rows and a number is the capacity a
		// class allocates. A comparison that let one stand for the other
		// could not see a graph that turned every live count into a capacity,
		// which is the defect this form is most able to introduce.
		sameRows := func(x, y graph.Value) bool { return x.Rows == y.Rows }
		for k := range a.In {
			if x, y := got.Values[a.In[k]], want.Values[b.In[k]]; x.Width != y.Width || !sameRows(x, y) {
				t.Errorf("VIOLATION: %s op %d (%v) operand %d is %d wide over %d rows stated, %d over %d lowered",
					what, i, a.Kind, k, x.Width, x.Rows, y.Width, y.Rows)
			}
		}
		for k := range a.Out {
			if x, y := got.Values[a.Out[k]], want.Values[b.Out[k]]; x.Width != y.Width || !sameRows(x, y) {
				t.Errorf("VIOLATION: %s op %d (%v) writes %d wide over %d rows stated, %d over %d lowered",
					what, i, a.Kind, x.Width, x.Rows, y.Width, y.Rows)
			}
		}
	}
}
