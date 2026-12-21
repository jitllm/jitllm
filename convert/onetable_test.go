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
	// And so are the programs stated before them.
	for _, c := range []struct {
		what, inTable, onStatement string
	}{
		{"entry", g.Entry(), st.EntryGraph},
		{"head", g.Head(), st.HeadGraph},
	} {
		switch {
		case c.onStatement == "":
			t.Errorf("the statement states no %s: this arm of the gate sees nothing", c.what)
		case c.inTable == "":
			t.Errorf("VIOLATION: the %s is on the statement (%d bytes) and not in the run's table: "+
				"attaching the blocks' graphs threw it away", c.what, len(c.onStatement))
		case c.inTable != c.onStatement:
			t.Errorf("VIOLATION: the %s is %d bytes in the table and %d on the statement",
				c.what, len(c.inTable), len(c.onStatement))
		}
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
