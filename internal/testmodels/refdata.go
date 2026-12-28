package testmodels

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// RefdataDir is where a box keeps the reference set: the goldens and the
// inputs the tests read, copied from the tree by scripts/refdata-push. Each
// file sits at its path in the tree.
func RefdataDir() string { return filepath.Join(Dir(), "refdata") }

// Ref is the path of name, a file of the reference set named by its path in
// the tree (testdata/golden/hf/synth-llama.json,
// engine/testdata/decision/support.json). It is the tree's copy where the tree
// is in reach, else RefdataDir's, and either is held to the manifest
// (refdataSums): a copy that is not the tree's bytes is refused by name, and
// an absent one is a missing artefact (Missing).
func Ref(t testing.TB, name string) string {
	t.Helper()
	p, _ := ref(t, name)
	return p
}

// ReadRef is name's bytes, held to the manifest as Ref holds them.
func ReadRef(t testing.TB, name string) []byte {
	t.Helper()
	_, b := ref(t, name)
	return b
}

// RefGlob is every file of the reference set whose name matches pattern
// (path.Match), each held to the manifest. The manifest says what the set
// holds, so a copy missing a file fails rather than shrinking the sweep; a
// pattern that names nothing fails too.
func RefGlob(t testing.TB, pattern string) []string {
	t.Helper()
	var names []string
	for n := range refdataSums() {
		if ok, err := path.Match(pattern, n); err != nil {
			t.Fatalf("refdata pattern %q: %v", pattern, err)
		} else if ok {
			names = append(names, n)
		}
	}
	if len(names) == 0 {
		t.Fatalf("refdata pattern %q names no file of the manifest (go run ./scripts/genrefdata)", pattern)
	}
	slices.Sort(names)
	out := make([]string, len(names))
	for i, n := range names {
		out[i] = Ref(t, n)
	}
	return out
}

func ref(t testing.TB, name string) (string, []byte) {
	t.Helper()
	sum, ok := refdataSums()[name]
	if !ok {
		t.Fatalf("%s is not in the reference set's manifest (go run ./scripts/genrefdata writes it)", name)
	}
	p := refPath(name)
	b, err := os.ReadFile(p)
	switch {
	case errors.Is(err, os.ErrNotExist):
		Missing(t, "REFDATA MISSING: %s (scripts/refdata-push copies the reference set to %s)", p, RefdataDir())
	case err != nil:
		t.Fatal(err)
	}
	if err := isRef(b, sum); err != nil {
		t.Fatalf("%s: %v", p, err)
	}
	return p, b
}

// refPath is where name is read: the tree when this binary runs in it, else
// the box's copy.
func refPath(name string) string {
	if os.Getenv(Shipped) == "" {
		if r := root(); r != "" {
			return filepath.Join(r, filepath.FromSlash(name))
		}
	}
	return filepath.Join(RefdataDir(), filepath.FromSlash(name))
}

const errNotTheRef fetchError = "the copy is not the tree's"

func isRef(b []byte, sum string) error {
	h := sha256.Sum256(b)
	if got := hex.EncodeToString(h[:]); got != sum {
		return fmt.Errorf("sha256 %s, the manifest pins %s: %w", got, sum, errNotTheRef)
	}
	return nil
}

// HasRef reports whether the reference set holds name: for a gate whose
// golden is optional per case, which then reads it through Ref.
func HasRef(name string) bool {
	_, ok := refdataSums()[name]
	return ok
}

// RefDir is the directory of the reference set's files under name, for a gate
// that lists it or reads a file's companion beside it. Its files are held to
// the manifest by TestTheReferenceSetIsHere, not here.
func RefDir(t testing.TB, name string) string {
	t.Helper()
	held := false
	for n := range refdataSums() {
		if strings.HasPrefix(n, name+"/") {
			held = true
			break
		}
	}
	if !held {
		t.Fatalf("the reference set holds nothing under %s (go run ./scripts/genrefdata)", name)
	}
	p := refPath(name)
	if _, err := os.Stat(p); err != nil {
		Missing(t, "REFDATA MISSING: %v (scripts/refdata-push copies the reference set to %s)", err, RefdataDir())
	}
	return p
}

// RefPath is where name is read, for a table built before a test has its t;
// the test reading it goes through Ref, or TestTheReferenceSetIsHere holds it.
func RefPath(name string) string { return refPath(name) }
