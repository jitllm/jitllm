package testmodels

import (
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestEveryArtifactIsPinned holds the table to what makes a pin a pin: each
// name once, a sha256 of 64 hex digits, and a URL naming a 40-digit commit, so
// the bytes the hash was taken on are the bytes the URL serves.
func TestEveryArtifactIsPinned(t *testing.T) {
	sha := regexp.MustCompile(`^[0-9a-f]{64}$`)
	commit := regexp.MustCompile(`/[0-9a-f]{40}/`)
	seen := map[string]bool{}
	for _, a := range artifacts() {
		if seen[a.name] {
			t.Errorf("%s is in the table twice", a.name)
		}
		seen[a.name] = true
		if !sha.MatchString(a.sha256) {
			t.Errorf("%s: %q is not a sha256", a.name, a.sha256)
		}
		if !strings.HasPrefix(a.url, "https://") || !commit.MatchString(a.url) {
			t.Errorf("%s: %s names no commit", a.name, a.url)
		}
	}
}

// TestAHeldCopyIsTheArtifact is the check Fetched makes of a copy already in
// the directory: the artifact's bytes pass, any other bytes are refused naming
// the pinned hash, and no copy reads as missing.
func TestAHeldCopyIsTheArtifact(t *testing.T) {
	dir := t.TempDir()
	a := fetchable{"x.txt", "https://example.invalid/0123456789012345678901234567890123456789/x.txt",
		"2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"} // "hello"
	p := filepath.Join(dir, "x.txt")
	if err := held(p, a.sha256, a.url); !os.IsNotExist(err) {
		t.Fatalf("no copy: %v, want a not-exist error", err)
	}
	if err := os.WriteFile(p, []byte("hello"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := held(p, a.sha256, a.url); err != nil {
		t.Fatalf("the artifact's bytes were refused: %v", err)
	}
	if err := os.WriteFile(p, []byte("hellO"), 0o644); err != nil {
		t.Fatal(err)
	}
	err := held(p, a.sha256, a.url)
	if err == nil || !strings.Contains(err.Error(), a.sha256) {
		t.Fatalf("another file's bytes: %v, want a refusal naming %s", err, a.sha256)
	}
	q := filepath.Join(dir, "y.txt")
	if err := keep(q, []byte("hellO"), a.sha256, a.url); err == nil {
		t.Fatal("a fetch of other bytes was kept")
	} else if !errors.Is(err, errNotTheArtifact) {
		t.Fatalf("a fetch of other bytes was refused as %v, not as another file", err)
	}
	if _, err := os.Stat(q); !os.IsNotExist(err) {
		t.Fatalf("a refused fetch left %s: %v", q, err)
	}
	if err := keep(q, []byte("hello"), a.sha256, a.url); err != nil {
		t.Fatal(err)
	}
	if err := held(q, a.sha256, a.url); err != nil {
		t.Fatal(err)
	}
}

// TestEveryArtifactFetches fetches the whole table into FetchedDir: every URL
// still serves the bytes its hash pins.
func TestEveryArtifactFetches(t *testing.T) {
	for _, a := range artifacts() {
		t.Run(a.name, func(t *testing.T) {
			if err := held(Fetched(t, a.name), a.sha256, a.url); err != nil {
				t.Fatal(err)
			}
		})
	}
}
