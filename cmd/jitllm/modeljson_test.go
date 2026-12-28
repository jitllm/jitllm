package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// The command's half of the statement lookup. convert's gates hold what a
// supplied model.json converts to; this holds that -model-json reaches a
// GGUF at all. It used to be refused for one by name, so the flag and the
// format are the seam: a gate on the option alone cannot see the command
// handing it only to the safetensors reader.

// libraryStatement is a file of the converter's library, as this build
// carries it, written to a temp file as a statement a caller hands in.
func libraryStatement(t *testing.T, name string) string {
	t.Helper()
	b, err := convert.LibraryFile(name)
	if err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// fixtureGGUF is the committed stories260K fixture, copied so the conversion
// writes beside it rather than into the tree.
func fixtureGGUF(t *testing.T) string {
	t.Helper()
	b, err := os.ReadFile(testmodels.Ref(t, "testdata/models/stories260K.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(t.TempDir(), "stories260K.gguf")
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// TestConvertTakesAModelJSONForAGGUF: the flag reaches the GGUF reader, the
// statement it names is the one read, and a statement written for another
// architecture is refused naming both rather than silently replaced by the
// library.
func TestConvertTakesAModelJSONForAGGUF(t *testing.T) {
	src := fixtureGGUF(t)
	t.Setenv("JITLLM_MODELS", "")

	// mixtral.json states llama, which this fixture declares. Handed in, it
	// is the library's own statement, so the container is the library's.
	want := filepath.Join(t.TempDir(), "library.jlm")
	if err := convertCmd([]string{src, want}); err != nil {
		t.Fatal(err)
	}
	got := filepath.Join(t.TempDir(), "supplied.jlm")
	if err := convertCmd([]string{"-model-json", libraryStatement(t, "mixtral.json"), src, got}); err != nil {
		t.Fatalf("-model-json on a GGUF: %v", err)
	}
	a, err := os.ReadFile(want)
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(got)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(a, b) {
		t.Errorf("-model-json wrote %d bytes and the library %d, and they differ", len(b), len(a))
	}

	// gemma.json states gemma, and this fixture is llama.
	err = convertCmd([]string{"-model-json", libraryStatement(t, "gemma.json"), src,
		filepath.Join(t.TempDir(), "wrong.jlm")})
	switch {
	case err == nil:
		t.Error("a model.json stating gemma converted a llama GGUF")
	case !strings.Contains(err.Error(), "gemma") || !strings.Contains(err.Error(), "llama"):
		t.Errorf("refused without naming both gemma and llama: %v", err)
	}
}
