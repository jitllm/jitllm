package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestConvertOutputDirAppliesToALocalFile holds -o to its meaning for a GGUF
// already on the disk: the container lands in the directory under the
// derived name, not beside the source.
func TestConvertOutputDirAppliesToALocalFile(t *testing.T) {
	b, err := os.ReadFile(testmodels.Ref(t, "testdata/models/stories260K.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	srcDir, out := t.TempDir(), filepath.Join(t.TempDir(), "made-by-o")
	src := filepath.Join(srcDir, "stories260K.gguf")
	if err := os.WriteFile(src, b, 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("JITLLM_MODELS", "")
	if err := convertCmd([]string{"-o", out, src}); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(out, "stories260K.jlm")); err != nil {
		t.Errorf("-o %s: no container there: %v", out, err)
	}
	if _, err := os.Stat(filepath.Join(srcDir, "stories260K.jlm")); err == nil {
		t.Errorf("-o was given, and the container was written beside the source")
	}
}

// TestConvertWithNoOutputWritesTheModelsFolder: with neither -o nor an output
// path, the container lands in the per-system models folder (created on
// first use) that jitllmd and the apps read, never beside the source.
func TestConvertWithNoOutputWritesTheModelsFolder(t *testing.T) {
	b, err := os.ReadFile(testmodels.Ref(t, "testdata/models/stories260K.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	srcDir, data := t.TempDir(), t.TempDir()
	src := filepath.Join(srcDir, "stories260K.gguf")
	if err := os.WriteFile(src, b, 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("JITLLM_MODELS", "")
	t.Setenv("XDG_DATA_HOME", data)
	t.Setenv("HOME", data) // macOS roots the folder at home
	t.Setenv("LOCALAPPDATA", data)
	want := filepath.Join(defaultModelDir(), "stories260K.jlm")
	if !strings.HasPrefix(want, data) {
		t.Fatalf("the models folder %s is not under the temp home %s", want, data)
	}
	if err := convertCmd([]string{src}); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(want); err != nil {
		t.Errorf("no container in the models folder: %v", err)
	}
	if _, err := os.Stat(filepath.Join(srcDir, "stories260K.jlm")); err == nil {
		t.Errorf("the container was written beside the source")
	}
}

// TestConvertNamesTheMissingIndex: a directory of several shards and no index
// is refused with that reason, by a conversion and by -plan, and is never
// handed to the GGUF reader.
func TestConvertNamesTheMissingIndex(t *testing.T) {
	dir := t.TempDir()
	empty := append(make([]byte, 8), "{}"...)
	empty[0] = 2
	for _, n := range []string{"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"} {
		if err := os.WriteFile(filepath.Join(dir, n), empty, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("JITLLM_MODELS", "")
	data := t.TempDir()
	t.Setenv("XDG_DATA_HOME", data)
	t.Setenv("HOME", data)
	t.Setenv("LOCALAPPDATA", data)
	dst := filepath.Join(t.TempDir(), "out.jlm")
	for _, args := range [][]string{{dir, dst}, {"-plan", dir}} {
		err := convertCmd(args)
		switch {
		case err == nil:
			t.Errorf("convert %q: no refusal", args)
		case !strings.Contains(err.Error(), "no model.safetensors.index.json"):
			t.Errorf("convert %q: %v -- does not name the missing index", args, err)
		case strings.Contains(err.Error(), "gguf") || strings.Contains(err.Error(), "mmap"):
			t.Errorf("convert %q: %v -- reached the GGUF reader", args, err)
		}
	}
}
