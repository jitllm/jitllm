package convert

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/convert/gguf"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestEveryFixtureGathersInItsShapesOrder: the rows' shape states the order
// the patch gather lays a picture's rows in, which the blocks' grid rotary
// and windows read, so every family's stored entry gathers in that order. A
// family whose head merges the rows after its blocks (Pixtral's, Gemma 4's,
// Llama 4's) gathers in raster order, and a family that gathers merge
// windows (the Qwen mergers') states the file's merge. The violation:
// Pixtral's gather stated in merge windows is refused at conversion.
func TestEveryFixtureGathersInItsShapesOrder(t *testing.T) {
	raster := map[string]bool{"synth-pixtral": true, "synth-gemma4v": true, "synth-llama4v": true}
	merged := map[string]bool{"synth-qwen2vl": true, "synth-qwen25vl": true, "synth-qwen3vl": true, "synth-glm4v": true}
	for _, name := range everyTowerFixture() {
		t.Run(name, func(t *testing.T) {
			src, mm := testmodels.Path(name+".gguf"), testmodels.Path("mmproj-"+name+".gguf")
			for _, p := range []string{src, mm} {
				if _, err := os.Stat(p); err != nil {
					testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
				}
			}
			dst := filepath.Join(t.TempDir(), name+jlm.Ext)
			if _, err := FromGGUFs(src, mm, dst, jlm.Fingerprint{Writer: "gate"}, towerFixtureConfig(name)...); err != nil {
				t.Fatal(err)
			}
			f, err := jlm.Open(dst)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			st, gs := statedFor(f, jlm.ReadsPixels), tableFor(f, jlm.ReadsPixels)
			if st == nil || st.Shape == nil || gs == nil || gs.Entry() == "" {
				t.Fatal("VIOLATION: the run reading pixels states no shape or no entry, so this gate proved nothing")
			}
			g, err := graph.DecodeUnverified([]byte(gs.Entry()), -1)
			if err != nil {
				t.Fatal(err)
			}
			gathers := 0
			for _, o := range g.Ops {
				if o.Kind != graph.OpPatchify {
					continue
				}
				gathers++
				if got := max(o.Attr.Width, 1); got != int(st.Shape.Merge) {
					t.Errorf("the entry gathers merge windows of %d patches a side, the rows' shape states %d", got, st.Shape.Merge)
				}
			}
			if gathers == 0 {
				t.Skip("the entry gathers no patches")
			}
			switch {
			case raster[name] && st.Shape.Merge != 1:
				t.Errorf("the rows are gathered in merge windows of %d, want raster order: the head merges them after the blocks", st.Shape.Merge)
			case merged[name] && int(st.Shape.Merge) != fileMerge(t, mm):
				t.Errorf("the rows are gathered in merge windows of %d, want the file's merge of %d", st.Shape.Merge, fileMerge(t, mm))
			}
			t.Logf("gathered in merge windows of %d", st.Shape.Merge)
		})
	}
	t.Run("violation", func(t *testing.T) {
		src, mm := testmodels.Path("synth-pixtral.gguf"), testmodels.Path("mmproj-synth-pixtral.gguf")
		for _, p := range []string{src, mm} {
			if _, err := os.Stat(p); err != nil {
				testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
			}
		}
		var file map[string]json.RawMessage
		if err := json.Unmarshal(projectorsJSON, &file); err != nil {
			t.Fatal(err)
		}
		var projs map[string]json.RawMessage
		if err := json.Unmarshal(file["projectors"], &projs); err != nil {
			t.Fatal(err)
		}
		var entry map[string]json.RawMessage
		if err := json.Unmarshal(projs["pixtral"], &entry); err != nil || len(entry) == 0 {
			t.Fatalf("VIOLATION: the library states no Pixtral, so this gate proved nothing: %v", err)
		}
		// A supplied entry states no code; its gather is restated in merge
		// windows of 2 over rows the shape states in raster order.
		delete(entry, "code")
		restated := 0
		for k, v := range entry {
			s := string(v)
			at := strings.Index(s, `"kind": "patchify"`)
			if at < 0 {
				continue
			}
			attr := strings.Index(s[at:], `"attr": {`)
			if attr < 0 {
				continue
			}
			i := at + attr + len(`"attr": {`)
			entry[k] = json.RawMessage(s[:i] + `"Width": "2", ` + s[i:])
			restated++
		}
		if restated == 0 {
			t.Fatal("VIOLATION: Pixtral's statement holds no patch gather to restate, so this gate proved nothing")
		}
		lib, err := json.Marshal(map[string]any{"projectors": map[string]any{"pixtral": entry}})
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(t.TempDir(), "projectors.json")
		if err := os.WriteFile(path, lib, 0o644); err != nil {
			t.Fatal(err)
		}
		dst := filepath.Join(t.TempDir(), "pixtral"+jlm.Ext)
		_, err = FromGGUFs(src, mm, dst, jlm.Fingerprint{Writer: "gate"}, WithProjectors(path))
		if err == nil || !strings.Contains(err.Error(), "merge windows of") {
			t.Fatalf("Pixtral's gather in merge windows over rows its shape states in raster order converts: %v", err)
		}
		t.Logf("refused: %v", err)
	})
}

// fileMerge is the merge the mmproj at path states for its projector, as
// the converter reads its vision front.
func fileMerge(t *testing.T, path string) int {
	t.Helper()
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	v, _, err := visionOf(f, nil)
	if err != nil || v == nil {
		t.Fatalf("%s: no vision front (%v)", path, err)
	}
	return int(v.Scale)
}
