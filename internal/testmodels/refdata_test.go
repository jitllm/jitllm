package testmodels

import (
	"bytes"
	"errors"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels/refset"
)

// TestTheManifestIsTheTree holds the manifest to the tree's files: a golden a
// script rewrote, or a file added under a testdata directory, fails it until
// go run ./scripts/genrefdata has run.
func TestTheManifestIsTheTree(t *testing.T) {
	SourceTree(t)
	r := root()
	fs, err := refset.Files(r)
	if err != nil {
		t.Fatal(err)
	}
	if len(fs) < 400 {
		t.Fatalf("the set holds %d files: the tree was not read, so this gate proved nothing", len(fs))
	}
	want, err := refset.Render(fs)
	if err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(filepath.Join(r, filepath.FromSlash(refset.Manifest)))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("%s is not the tree's reference set: go run ./scripts/genrefdata", refset.Manifest)
	}
	for _, f := range []string{"engine/testdata/decision/support.json", "testdata/golden/hf/gpt-j-6b.json"} {
		if _, ok := refdataSums()[f]; !ok {
			t.Errorf("the set leaves out %s", f)
		}
	}
	for _, f := range []string{"internal/srcgate/testdata/cases.go", "tok/testdata/pre/README", "internal/testmodels/refdata.go"} {
		if refset.In(f) {
			t.Errorf("the set takes %s", f)
		}
	}
}

// TestTheReferenceSetIsHere reads every file of the set where this binary
// reads it -- the tree, or a box's copy -- and holds each to the manifest. On
// a box it is the check that scripts/refdata-push copied the set whole.
func TestTheReferenceSetIsHere(t *testing.T) {
	sums := refdataSums()
	if len(sums) < 400 {
		t.Fatalf("the manifest names %d files", len(sums))
	}
	names := slices.Sorted(maps.Keys(sums))
	for _, name := range names {
		t.Run(name, func(t *testing.T) { Ref(t, name) })
	}
	t.Logf("%d files, each the tree's bytes, read from %s", len(sums), filepath.Dir(refPath("x")))
}

// TestACopyThatIsNotTheTreesIsRefused is the refusal, against a violation.
func TestACopyThatIsNotTheTreesIsRefused(t *testing.T) {
	sum := "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
	if err := isRef([]byte("hello"), sum); err != nil {
		t.Fatal(err)
	}
	if err := isRef([]byte("hellO"), sum); !errors.Is(err, errNotTheRef) {
		t.Fatalf("a copy with one byte changed reads as %v", err)
	}
}
