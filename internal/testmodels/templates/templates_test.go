package templates

import (
	"crypto/sha256"
	"encoding/hex"
	"regexp"
	"testing"
)

// TestEveryTemplateIsPinned holds the table to a commit per entry and a
// sha256 per template, each name once.
func TestEveryTemplateIsPinned(t *testing.T) {
	sha := regexp.MustCompile(`^[0-9a-f]{64}$`)
	commit := regexp.MustCompile(`^[0-9a-f]{40}$`)
	seen := map[string]bool{}
	for _, e := range extractedTemplates() {
		if seen[e.name] {
			t.Errorf("%s is in the table twice", e.name)
		}
		seen[e.name] = true
		if !sha.MatchString(e.sha256) || !commit.MatchString(e.ref.Rev) || e.ref.File == "" {
			t.Errorf("%s: %+v is not pinned", e.name, e)
		}
	}
}

// TestEveryTemplateFetches reads every extracted template where its publisher
// serves it, and holds it to its pin; a template read from the wrong entry of
// a list, or from a file that states none, is the violation.
func TestEveryTemplateFetches(t *testing.T) {
	for _, e := range extractedTemplates() {
		t.Run(e.name, func(t *testing.T) {
			if Read(t, e.name) == "" {
				t.Fatal("empty template")
			}
			if e.named == "" {
				return
			}
			other := e
			other.named = "default"
			b, err := extract(other)
			if err != nil {
				t.Fatal(err)
			}
			if s := sha256.Sum256(b); hex.EncodeToString(s[:]) == e.sha256 {
				t.Fatalf("the list's %q entry hashes as its %q: the pin cannot tell them apart", other.named, e.named)
			}
		})
	}
}
