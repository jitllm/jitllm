package convert

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"testing/fstest"

	"github.com/jitllm/jitllm/convert/safetensors"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// beside serves a model's own files with the statements a caller puts beside
// them: the fixture's shards and tokenizer stay where they are, and the two
// files this gate supplies are read from memory.
type beside struct {
	fs.FS
	extra map[string][]byte
}

func (b beside) Open(name string) (fs.File, error) {
	if raw, ok := b.extra[name]; ok {
		return fstest.MapFS{name: {Data: raw}}.Open(name)
	}
	return b.FS.Open(name)
}

// suppliedProjector is the library's own qwen3vl_merger under name, as a
// caller would supply it: a projectors.json of one entry, stating no legacy
// code (a container written before the label carried one; a new entry has
// none).
func suppliedProjector(t *testing.T, name string) []byte {
	t.Helper()
	var file map[string]json.RawMessage
	if err := json.Unmarshal(projectorsJSON, &file); err != nil {
		t.Fatal(err)
	}
	var projs map[string]json.RawMessage
	if err := json.Unmarshal(file["projectors"], &projs); err != nil {
		t.Fatal(err)
	}
	var entry map[string]json.RawMessage
	if err := json.Unmarshal(projs["qwen3vl_merger"], &entry); err != nil {
		t.Fatal(err)
	}
	if len(entry) == 0 {
		t.Fatal("the library states no qwen3vl_merger, so this gate copied nothing")
	}
	delete(entry, "code")
	entry["describe"] = json.RawMessage(`"supplied beside the model"`)
	b, err := json.Marshal(map[string]any{"projectors": map[string]any{name: entry}})
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// namingProjector is the library's statement for the fixture's class with its
// picture side pointed at name instead of the entry the library ships.
func namingProjector(t *testing.T, name string) []byte {
	t.Helper()
	b, err := modelLibraryFS.ReadFile("models/qwen3_5.json")
	if err != nil {
		t.Fatal(err)
	}
	const was = `"projector": "qwen3vl_merger"`
	if !strings.Contains(string(b), was) {
		t.Fatalf("convert/models/qwen3_5.json no longer states %s, so this gate names nothing", was)
	}
	return []byte(strings.Replace(string(b), was, `"projector": "`+name+`"`, 1))
}

// statedPictureRun is the run of blocks that reads a picture in the container
// at path, and the tower it states.
func statedPictureRun(t *testing.T, path string) jlm.BlockRun {
	t.Helper()
	f, err := jlm.Open(path)
	if err != nil {
		t.Fatalf("opening %s: %v", path, err)
	}
	defer f.Close()
	runs := f.BlockRuns()
	for i := range runs {
		if runs[i].Decodes() == jlm.ReadsPixels {
			if runs[i].Stated == nil {
				t.Fatal("VIOLATION: the picture's blocks are held and no statement says what runs them")
			}
			return runs[i]
		}
	}
	t.Fatal("VIOLATION: the container states no run of blocks that reads a picture")
	return jlm.BlockRun{}
}

// TestAProjectorIsSuppliedAsData converts a safetensors model whose statement
// names a projector no library file states, supplied beside the model and
// through the option, and holds that the tower it states lands in the
// container -- the same tower the library's own entry states, since the entry
// IS the library's under another name. A projector is a statement over the
// tower's ops, so adding one must take no line of Go.
//
// The violation arm is the same conversion with nothing supplying that entry:
// a projector no statement covers is refused at conversion, naming what it
// lacks (ErrUnstated), rather than written into a container the engine refuses
// at Open.
func TestAProjectorIsSuppliedAsData(t *testing.T) {
	dir := testmodels.Path("synth-hf-qwen35")
	shards, err := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if len(shards) == 0 {
		testmodels.Missing(t, "MODEL MISSING: no shard in %s -- this gate proved nothing", dir)
	}
	const name = "stated_beside_the_model"
	supplied, statement := suppliedProjector(t, name), namingProjector(t, name)
	flagged := filepath.Join(t.TempDir(), projectorsFile)
	if err := os.WriteFile(flagged, supplied, 0o600); err != nil {
		t.Fatal(err)
	}
	convert := func(t *testing.T, extra map[string][]byte, opts ...Option) (string, error) {
		t.Helper()
		var open []*safetensors.File
		for _, p := range shards {
			f, err := safetensors.Open(p)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			open = append(open, f)
		}
		dst := filepath.Join(t.TempDir(), "out.jlm")
		_, err := FromShards(beside{os.DirFS(dir), extra}, dir, open, dst, jlm.Fingerprint{Host: "test"}, opts...)
		return dst, err
	}

	// The library's own entry, by the library's own statement: the tower every
	// arm below is read against.
	var want jlm.BlockRun
	t.Run("the library", func(t *testing.T) {
		dst, err := convert(t, nil)
		if err != nil {
			t.Fatalf("converting %s: %v", dir, err)
		}
		want = statedPictureRun(t, dst)
		if want.Blocks == 0 {
			t.Fatal("the picture's run holds no block, so the arms below compare nothing")
		}
	})
	if t.Failed() {
		return
	}
	for _, arm := range []struct {
		name  string
		extra map[string][]byte
		opts  []Option
	}{
		{"beside the model", map[string][]byte{"model.json": statement, projectorsFile: supplied}, nil},
		{"through the option", map[string][]byte{"model.json": statement}, []Option{WithProjectors(flagged)}},
	} {
		t.Run(arm.name, func(t *testing.T) {
			dst, err := convert(t, arm.extra, arm.opts...)
			if err != nil {
				t.Fatalf("converting by a projector supplied as data: %v", err)
			}
			got := statedPictureRun(t, dst)
			if !reflect.DeepEqual(got.Stated, want.Stated) {
				t.Error("VIOLATION: the supplied entry states a different tower from the one it was copied from")
			}
			if got.Blocks != want.Blocks || got.NEmbd != want.NEmbd || got.NFFN != want.NFFN {
				t.Errorf("VIOLATION: %d blocks of %d wide, %d feed-forward, and the library's entry states %d of %d, %d",
					got.Blocks, got.NEmbd, got.NFFN, want.Blocks, want.NEmbd, want.NFFN)
			}
		})
	}
	// The violation: nothing states that projector.
	t.Run("unstated", func(t *testing.T) {
		dst, err := convert(t, map[string][]byte{"model.json": statement})
		if err == nil {
			t.Fatalf("VIOLATION: a projector no statement covers converted to %s", dst)
		}
		if !errors.Is(err, ErrUnstated) {
			t.Errorf("VIOLATION: %v, which is not ErrUnstated", err)
		}
		if !strings.Contains(err.Error(), name) {
			t.Errorf("the refusal does not name the projector it lacks: %v", err)
		}
	})
	// What a supplied file may not state. Each is a statement that would
	// otherwise be taken or dropped in silence.
	for _, r := range []struct {
		arm  string
		file string
		err  string
	}{
		{"a legacy code", `{"projectors": {"` + name + `": {"code": 48, "output": {"tensor": "x"}}}}`, "states none"},
		{"a misspelt list", `{"projector": {}}`, `states "projector"`},
		{"the picture steps", `{"pictures": {}}`, `states "pictures"`},
		{"an entry that states nothing", `{"projectors": {"` + name + `": {}}}`, "output matrix"},
	} {
		t.Run(r.arm, func(t *testing.T) {
			dst, err := convert(t, map[string][]byte{"model.json": statement, projectorsFile: []byte(r.file)})
			if err == nil {
				t.Fatalf("VIOLATION: %s converted to %s", r.arm, dst)
			}
			if !strings.Contains(err.Error(), r.err) {
				t.Errorf("%v, want a refusal saying %q", err, r.err)
			}
		})
	}
}
