package convert

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestEveryTowersEntryAndHeadLowerForEveryClass holds that EVERY family's
// entry and head lower to the same graph whether they are lowered for one
// picture class or for every class and then bound to that one.
//
// This is what has to hold before a container can store a tower's entry and
// head as graphs instead of as a program the engine instantiates per class at
// load. The two lowerings differ in exactly one place -- where a step that
// reshapes rows would compute a count, the parameterised one takes the extent
// its statement carries -- so what this gate holds is that every such step
// states an extent, and that the extent is the count.
//
// A family that states no extent for a step that reshapes rows fails here by
// name, which is the work list: that is the whole of what is left to state.
func TestEveryTowersEntryAndHeadLowerForEveryClass(t *testing.T) {
	// A class 24 patches across and 16 down: rectangular on purpose, since a
	// square grid cannot tell a count divided by four from each side halved.
	const gw, gh = 24, 16
	agree, ran := 0, 0
	for _, name := range everyTowerFixture() {
		t.Run(name, func(t *testing.T) {
			ran++
			src, mm := testmodels.Path(name+".gguf"), testmodels.Path("mmproj-"+name+".gguf")
			for _, p := range []string{src, mm} {
				if _, err := os.Stat(p); err != nil {
					testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
				}
			}
			dst := filepath.Join(t.TempDir(), name+".jlm")
			if _, err := FromGGUFs(src, mm, dst, jlm.Fingerprint{Writer: "gate"}); err != nil {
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
			tw, facts := v.Tower, denseFactsOf(f)
			ok := true
			for _, part := range []struct {
				what  string
				prog  *jlm.Program
				width int
			}{
				{"the entry", &tw.Entry, 3 * int(tw.Entry.Ops[0].Span) * int(tw.Entry.Ops[0].Span)},
				{"the head", &tw.Head, int(v.NEmbd)},
			} {
				if len(part.prog.Ops) == 0 {
					continue
				}
				one, err := loweredAt(tw, part.prog, part.width, gw*gh, facts, false)
				if err != nil {
					t.Fatalf("%s for one class: %v", part.what, err)
				}
				every, err := loweredAt(tw, part.prog, part.width, 0, facts, true)
				if err != nil {
					// The work list: a step that reshapes rows and states no
					// extent for them.
					t.Logf("%s states no extent yet: %v", part.what, err)
					ok = false
					continue
				}
				if err := every.Bind(gw, gh); err != nil {
					t.Errorf("VIOLATION: %s binds no %d by %d grid: %v", part.what, gw, gh, err)
					ok = false
					continue
				}
				if err := graph.Verify(every, facts); err != nil {
					t.Errorf("VIOLATION: %s bound to a class is refused: %v", part.what, err)
					ok = false
					continue
				}
				sameTowerGraph(t, part.what, every, one)
			}
			if ok {
				agree++
			}
		})
	}
	if ran == 0 {
		t.Skip("no family's fixtures are on this box")
	}
	t.Logf("%d of %d families lower their entry and head for every class", agree, ran)
}

// loweredAt is prog lowered over an input of the width given: for one class of
// rows rows, or for every class where class, which takes each reshaping step's
// stated extent in place of a count.
func loweredAt(tw *jlm.Tower, prog *jlm.Program, width, rows int, f graph.Facts, class bool) (*graph.Graph, error) {
	b := graph.NewBlock(-1)
	in := b.In("in", width)
	var out graph.ValueID
	var err error
	if class {
		out, err = graph.LowerClass(b, tw, prog, []graph.ValueID{in}, f)
	} else {
		out, err = graph.LowerProgram(b, tw, prog, []graph.ValueID{in}, rows, f)
	}
	if err != nil {
		return nil, err
	}
	b.Out(out)
	if !class {
		if err := graph.Verify(b.G, f); err != nil {
			return nil, err
		}
	}
	return b.G, nil
}
