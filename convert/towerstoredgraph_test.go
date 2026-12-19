package convert

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestEveryContainerCarriesItsEntryAndHeadAsGraphs holds that converting a
// family writes its tower's entry and head into the container as GRAPHS, and
// that the graphs it wrote are what its programs lower to.
//
// This is the piece between the statement and the engine: the gate beside it
// holds the two LOWERINGS to each other, and this one holds what the container
// actually carries to the lowering -- a graph built correctly and then stored
// wrongly, or stored under a record a reader skips, would pass the first gate
// and give a reader nothing.
func TestEveryContainerCarriesItsEntryAndHeadAsGraphs(t *testing.T) {
	carried, ran, parametric := 0, 0, 0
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
			tw, facts := v.Tower, denseFactsOf(f)
			merge := max(int(v.Scale), 1)
			up := func(n int) int { return (n + merge - 1) / merge * merge }
			gw, gh := up(24), up(16)
			if gw == gh {
				gh = up(gh - merge)
			}
			extra := int(tw.Entry.Ops[0].Offset)
			for _, op := range tw.Entry.Ops {
				if op.Code == jlm.TOpTailRow {
					extra++
				}
			}
			P := int(tw.Entry.Ops[0].Span)
			for _, part := range []struct {
				what  string
				prog  *jlm.Program
				width int
				raw   string
			}{
				{"the entry", &tw.Entry, 3 * P * P, tw.EntryGraph},
				{"the head", &tw.Head, int(v.NEmbd), tw.HeadGraph},
			} {
				if len(part.prog.Ops) == 0 {
					continue
				}
				if part.raw == "" {
					t.Errorf("VIOLATION: the container carries %s as a program and not as a graph", part.what)
					continue
				}
				g, err := graph.DecodeUnverified([]byte(part.raw), -1)
				if err != nil {
					t.Fatalf("reading %s back from the container: %v", part.what, err)
				}
				// A graph with no extent at all is not wrong -- an entry
				// reshapes no rows, so its counts do not depend on the class.
				// What WOULD be wrong is every graph being like that, because
				// then nothing a head states about its merge is stored and a
				// class is being baked in somewhere else.
				if !g.Bound() {
					parametric++
				}
				if err := g.Bind(gw, gh); err != nil {
					t.Fatalf("binding %s to a %d by %d grid: %v", part.what, gw, gh, err)
				}
				if err := graph.Verify(g, facts); err != nil {
					t.Fatalf("%s bound to a class is refused: %v", part.what, err)
				}
				one, err := loweredAt(tw, part.prog, part.width, gw*gh+extra, facts, false)
				if err != nil {
					t.Fatalf("lowering %s's program: %v", part.what, err)
				}
				if err := sameTowerGraph(part.what, g, one); err != nil {
					t.Errorf("VIOLATION: %v", err)
				}
				carried++
			}
		})
	}
	if ran == 0 {
		t.Skip("no family's fixtures are on this box")
	}
	if parametric == 0 {
		t.Error("VIOLATION: not one stored graph states an extent, so every one stands for a single class " +
			"and the class is baked in somewhere this gate cannot see")
	}
	t.Logf("%d graphs carried across %d families, %d of them stating an extent", carried, ran, parametric)
}

// TestEveryContainerStatesWhatItsPictureRowsAre holds that every family's
// container carries jlm.TowerShape, and that what it carries is the derivation
// it replaced.
//
// The engine READS that statement now: the lead and trailing rows a picture
// carries, the merge and window its tiles take, the markers its head writes and
// the frame it puts round its lines were each read off the opcodes by whoever
// needed them, which is a second derivation of the same numbers in a second
// place. A chained tower is here too: its blocks are not stored as graphs yet,
// but its picture has a shape like any other.
func TestEveryContainerStatesWhatItsPictureRowsAre(t *testing.T) {
	ran := 0
	for _, name := range append(everyTowerFixture(), "synth-gemma3nv") {
		t.Run(name, func(t *testing.T) {
			src, mm := testmodels.Path(name+".gguf"), testmodels.Path("mmproj-"+name+".gguf")
			for _, p := range []string{src, mm} {
				if _, err := os.Stat(p); err != nil {
					testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
				}
			}
			ran++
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
			if tw.Shape == nil {
				t.Fatal("VIOLATION: the container states no shape for its picture's rows, so a reader " +
					"of it has to scan the opcodes again")
			}
			if got, want := *tw.Shape, graph.TowerShapeOf(tw); got != want {
				t.Errorf("VIOLATION: the container states the picture's rows as\n  %+v\nand its ops read as\n  %+v",
					got, want)
			}
			// A statement nothing distinguishes from zero is not a statement:
			// every tower patches a picture.
			if tw.Shape.Patch < 1 {
				t.Errorf("VIOLATION: the container states a patch of %d", tw.Shape.Patch)
			}
		})
	}
	if ran == 0 {
		t.Skip("no family's fixtures are on this box")
	}
	t.Logf("%d families state what their picture's rows are", ran)
}
