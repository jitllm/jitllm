package convert

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestAConvertedRunHasOneTableOfGraphs holds, on a real conversion, that
// every program a picture run runs is in ONE table: its blocks' graphs and,
// beside them, its entry and its head. A run carried two -- the blocks' in
// its own table and the rest as strings on the statement -- because attaching
// the blocks' graphs replaced the table instead of merging into it, so a
// conversion's first pass was thrown away.
//
// The gate converts rather than building a table by hand, because the two
// passes are what the bug was about: the entry and the head are stated when
// the family's statement is read, the blocks' graphs when the blocks are.
func TestAConvertedRunHasOneTableOfGraphs(t *testing.T) {
	src := testmodels.Path("SmolVLM-256M-Instruct-Q8_0.gguf")
	mm := testmodels.Path("mmproj-SmolVLM-256M-Instruct-Q8_0.gguf")
	for _, p := range []string{src, mm} {
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "MODEL MISSING: %v (see docs/testing.md) -- this gate proved nothing", err)
		}
	}
	dst := filepath.Join(t.TempDir(), "smolvlm.jlm")
	if _, err := FromGGUFs(src, mm, dst, jlm.Fingerprint{Writer: "gate"}); err != nil {
		t.Fatal(err)
	}
	f, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	run := runFor(f, jlm.ReadsPixels)
	st := run.Stated
	if st == nil {
		t.Fatal("VIOLATION: the converted picture run carries no statement")
	}
	g := run.Graphs
	if g == nil {
		t.Fatal("VIOLATION: the converted picture run carries no table of graphs")
	}
	// The blocks' graphs are in it, which is the pass that used to replace.
	if len(g.Of) == 0 || len(g.Graphs) == 0 {
		t.Fatalf("VIOLATION: the table holds %d graph(s) over %d block(s)", len(g.Graphs), len(g.Of))
	}
	// And so are the programs stated before them. The statement cannot hold
	// one any more -- it has no field for a graph -- so the table is the only
	// place a reader looks, and an empty slot here is a program that reached
	// no reader.
	if g.Entry() == "" {
		t.Error("VIOLATION: the run's table holds no entry, so nothing turns its pixels into rows")
	}
	if g.Head() == "" {
		t.Error("VIOLATION: the run's table holds no head, so its rows reach the text model unprojected")
	}
	// One table means a program stated twice is stored once.
	seen := map[string]int{}
	for _, s := range g.Graphs {
		seen[s]++
		if seen[s] > 1 {
			t.Errorf("VIOLATION: a graph of %d bytes is stored %d times in one table", len(s), seen[s])
		}
	}
	t.Logf("one table: %d distinct graphs over %d blocks, entry %d bytes, head %d bytes",
		len(g.Graphs), len(g.Of), len(g.Entry()), len(g.Head()))
}

// TestEveryStatedRunCarriesItsOwnTable holds every run that states something
// to a table of its own. The chained runs -- a clip's and a denoiser's -- had
// none: their blocks' graphs sat one per chain record and their readout on the
// statement, so "one table per run" was true of a picture run and of nothing
// else. The violation arm is a run whose table is nil or empty while its
// statement says it runs blocks.
func TestEveryStatedRunCarriesItsOwnTable(t *testing.T) {
	for _, c := range []struct{ name, text, proj string }{
		// A picture run, and a CLIP run -- the front whose table this change
		// made exist. A denoiser's is covered by jlm's own round-trip, which
		// states its table and reads it back.
		{"synth-qwen2vl", "synth-qwen2vl.gguf", "mmproj-synth-qwen2vl.gguf"},
		{"d1-omni", "d1-omni/d1-omni-600M-F16.gguf", "d1-omni/mmproj-d1-omni-600M-F16.gguf"},
	} {
		t.Run(c.name, func(t *testing.T) {
			src, mm := testmodels.Path(c.text), testmodels.Path(c.proj)
			for _, p := range []string{src, mm} {
				if _, err := os.Stat(p); err != nil {
					testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
				}
			}
			dst := filepath.Join(t.TempDir(), c.name+".jlm")
			if _, err := FromGGUFs(src, mm, dst, jlm.Fingerprint{Writer: "gate"},
				towerFixtureConfig(c.name)...); err != nil {
				t.Fatal(err)
			}
			f, err := jlm.Open(dst)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			ran := 0
			for _, run := range f.BlockRuns() {
				if run.Use != jlm.UseReads || run.Stated == nil {
					continue
				}
				ran++
				g := run.Graphs
				switch {
				case g == nil:
					t.Errorf("VIOLATION: the run of %d block(s) at %d states something and carries "+
						"no table, so every program it runs reached no reader", run.Blocks, run.First)
					continue
				case len(g.Graphs) == 0:
					t.Errorf("VIOLATION: the run of %d block(s) at %d carries an empty table",
						run.Blocks, run.First)
					continue
				}
				// Each of its blocks names a graph: a chained run states one
				// per block, a repeating run one for all of them.
				for i := range int(run.Blocks) {
					if g.Graph(i) == "" && len(g.Of) > i {
						t.Errorf("the run at %d: block %d names no graph", run.First, i)
					}
				}
				t.Logf("the run of %d block(s) at %d: %d distinct graph(s), %d named per block, "+
					"entry %d bytes, head %d bytes, readout %d bytes", run.Blocks, run.First,
					len(g.Graphs), len(g.Of), len(g.Entry()), len(g.Head()), len(g.Readout()))
			}
			if ran == 0 {
				t.Fatal("VIOLATION: no run states anything, so this gate proved nothing")
			}
		})
	}
}
