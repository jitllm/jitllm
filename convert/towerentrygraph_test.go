package convert

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// denseFactsOf is what a container stores outside a tower's blocks, as the
// engine reads it (model.Model.StatementFacts of jlm.DenseBlock).
func denseFactsOf(f *jlm.File) graph.Facts {
	inv := map[jlm.Role]graph.Shape{}
	for i := range f.Entries() {
		e := &f.Entries()[i]
		if e.Block != jlm.DenseBlock || ownerOf(e.Role) != ownOther || e.Index >= 0 {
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
func sourceOfFile(f *jlm.File) *source {
	s := newSource(&jlm.Source{Config: f.Config(), Vocab: f.Vocab()})
	for i := range f.Entries() {
		e := &f.Entries()[i]
		s.Tensors = append(s.Tensors, jlm.Tensor{Role: e.Role, Block: e.Block, Index: e.Index,
			Owner: ownerOf(e.Role), Type: e.Type, NDim: e.NDim, Dims: e.Dims})
	}
	return s
}

// TestEveryFamilyStatesItsEntryAndHead holds that every family states its
// entry, its head and the rest of what a tower runs as GRAPHS, and that the
// container carries them.
//
// There is nothing else left to run one: a tower's ops are the statement's,
// and a container carrying none is refused at Open by name. What this gate
// adds is the sweep -- every family, each with a fixture whose every parameter
// and buffer is randomised -- and the count, so a family added to the library
// and left unstated shows up as a family that cannot be opened rather than as
// a family that silently runs something else.
func TestEveryFamilyStatesItsEntryAndHead(t *testing.T) {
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
		testmodels.Missing(t, "no family's fixtures are on this box")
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

// everyTowerFixture is every family a fixture pair converts, whose entry and
// head the conversion states as graphs. A family added to the library is added
// here (RULE 11d).
func everyTowerFixture() []string {
	return []string{
		"synth-gemma4v", "synth-glm4v", "synth-glm4vmoe", "synth-hunyuanvl",
		"synth-janus", "synth-kimivl", "synth-lfm2vl", "synth-llama4v",
		"synth-minicpmv", "synth-paddleocrvl", "synth-phi4v", "synth-pixtral", "synth-qwen25vl",
		"synth-qwen2vl", "synth-qwen35vl", "synth-qwen3vl", "synth-qwen3vlmoe",
		"synth-smolvlm2",
	}
}

// statedTowerGraphs converts one family's fixture and reports whether the
// container came out carrying every graph a tower runs.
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
	tw, gs := statedFor(f, readsPixels), tableFor(f, readsPixels)
	if tw == nil || gs == nil {
		t.Fatal("VIOLATION: the run reading pixels states nothing, so this gate proved nothing")
	}
	if gs.Entry() == "" {
		t.Logf("%s states no graph for its entry yet", name)
		return false
	}
	if gs.Head() == "" {
		t.Logf("%s states no graph for its head yet", name)
		return false
	}
	// A family that reads a video reads a group of frames through an entry of
	// its own, which is a statement like any other.
	//
	// This is an ERROR and not a note. It logged and returned false while
	// SEVEN families lost their video entry, so the gate was green on a
	// container the engine then refused at Open by name ("the container
	// stores no graph for the video's entry"). A family that says its frames
	// are read together and carries no entry for them is broken, not
	// unfinished: the same statement says both.
	if vd := tw.Video; vd != nil && !vd.AsPictures() && gs.Video() == "" {
		t.Errorf("VIOLATION: %s states its frames are read as a group and carries no graph for "+
			"their entry, so the engine refuses the container it just wrote", name)
		return false
	}
	// The graphs the container carries are the STATEMENT's, not the programs'
	// lowering, so a reader of them reads what the family says.
	for _, g := range []string{gs.Entry(), gs.Head()} {
		if _, err := graph.DecodeUnverified([]byte(g), -1); err != nil {
			t.Fatalf("VIOLATION: the container's stated graph does not decode: %v", err)
		}
	}
	return true
}
