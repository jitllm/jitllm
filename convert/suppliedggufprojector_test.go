package convert

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestASuppliedGGUFStatementNamesAStatedProjector: a model.json handed to a
// GGUF conversion (WithModelJSON) holds a picture side whose projector is
// the statement's one name out of the projector library, and a misspelling is
// refused where the conversion reads the statement, naming the statement's
// file, the name it states, the library it was looked up in and what that
// library does state, as the safetensors path refuses it
// (TestAMisspelledProjectorIsRefusedByName). The GGUF text path never reads a
// statement's picture side, so nothing but the check in buildGGUF stands
// between a misspelled projector and a conversion that takes it in silence.
//
// The control is the same statement with the projector spelled as the library
// has it: it must not be refused as an unstated projector, so the refusal
// below is the misspelling's and not the statement's or the file's.
//
// VIOLATION SIGNATURE. buildGGUF without its statesProjector call over the
// supplied statements: the misspelled statement converts, or fails on
// something else and never names the projector.
func TestASuppliedGGUFStatementNamesAStatedProjector(t *testing.T) {
	const bad = "qwen3vl_mergr"
	statement := func(projector string) string {
		var mj map[string]any
		if err := json.Unmarshal(libraryStatement(t, "qwen3_5.json"), &mj); err != nil {
			t.Fatal(err)
		}
		ps, ok := mj["pictures"].(map[string]any)
		if !ok {
			t.Fatal("qwen3_5.json states no picture side")
		}
		ps["projector"] = projector
		out, err := json.Marshal(mj)
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(t.TempDir(), "model.json")
		if err := os.WriteFile(path, out, 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	src := filepath.Join(t.TempDir(), "qwen35.gguf")

	good := statement("qwen3vl_merger")
	if _, err := buildGGUF(qwen35File("qwen35"), nil, src, "", options{modelJSON: good}); err != nil &&
		errors.Is(err, ErrUnstated) && strings.Contains(err.Error(), "convert/projectors.json") {
		t.Fatalf("the control is refused as an unstated projector, so the arm below proves nothing: %v", err)
	}

	at := statement(bad)
	_, err := buildGGUF(qwen35File("qwen35"), nil, src, "", options{modelJSON: at})
	if err == nil {
		t.Fatalf("VIOLATION: a GGUF converted by a statement naming the projector %q, which nothing states", bad)
	}
	if !errors.Is(err, ErrUnstated) {
		t.Errorf("VIOLATION: the refusal does not read as a missing statement: %v", err)
	}
	for _, want := range []string{at, bad, "qwen3vl_merger", "convert/projectors.json"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("VIOLATION: the refusal does not name %q: %v", want, err)
		}
	}
}
