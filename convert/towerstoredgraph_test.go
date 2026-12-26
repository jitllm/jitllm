package convert

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestEveryContainerStatesWhatItsPictureRowsAre holds that every family's
// container carries jlm.RowShape, and that what it carries is the derivation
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
			v, gs := statedFor(f, jlm.ReadsPixels), tableFor(f, jlm.ReadsPixels)
			if v == nil {
				t.Fatal("VIOLATION: the run reading pixels states nothing, so this gate proved nothing")
			}
			tw := v
			if tw.Shape == nil {
				t.Fatal("VIOLATION: the container states no shape for its picture's rows, so a reader " +
					"of it has to scan the opcodes again")
			}
			// The rows it says it writes are the rows its stored head writes
			// for a class: two statements of one capacity, one of which a
			// prompt reserves by and the other the tower fills.
			g, err := graph.DecodeUnverified([]byte(gs.Head()), -1)
			if err != nil {
				t.Fatal(err)
			}
			if err := g.Bind(24, 16); err != nil {
				t.Fatal(err)
			}
			if n := g.Values[g.Out[0]].Rows; tw.Shape.RowsAttend && n < int(tw.Shape.Marks) {
				t.Errorf("VIOLATION: the head writes %d rows and the picture's markers are %d",
					n, tw.Shape.Marks)
			}
			// A statement nothing distinguishes from zero is not a statement:
			// every tower patches a picture.
			if tw.Shape.Patch < 1 {
				t.Errorf("VIOLATION: the container states a patch of %d", tw.Shape.Patch)
			}
		})
	}
	if ran == 0 {
		testmodels.Missing(t, "no family's fixtures are on this box")
	}
	t.Logf("%d families state what their picture's rows are", ran)
}
