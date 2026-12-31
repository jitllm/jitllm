package srcgate

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// towerWord is the word that once grouped the blocks a picture runs through
// apart from the rest. An underscore beside it is a name the reference's own
// files spell (vision_tower), which is not ours to rename.
func towerWord() *regexp.Regexp { return regexp.MustCompile(`(?i)_?tower_?`) }

// towerHits is every line of src naming the word, as file:line.
func towerHits(name, src string) []string {
	var hits []string
	w := towerWord()
	for i, line := range strings.Split(src, "\n") {
		for _, m := range w.FindAllString(line, -1) {
			if !strings.HasPrefix(m, "_") && !strings.HasSuffix(m, "_") {
				hits = append(hits, name+":"+strconv.Itoa(i+1))
				break
			}
		}
	}
	return hits
}

// TestNoTowerPastTheConverter: the blocks a picture's rows run through are
// blocks of the one block space, told apart by what each states (NonCausal,
// the block its rows enter by) and the programs outside them by their names
// (input, rows, readout, tap). Past convert/, which reads the mmproj files,
// no Go file names a tower -- an identifier, a file, a comment or a message.
// This package's own fixtures plant the word as violations and are not
// read; generated code is not ours.
func TestNoTowerPastTheConverter(t *testing.T) {
	if got := towerHits("planted.go", "func openTower() {}\n// a vision_tower key\nvar x = \"the tower\"\n"); len(got) != 2 {
		t.Fatalf("a planted tower identifier and message beside a reference's key read as %v: the gate cannot tell", got)
	}
	testmodels.SourceTree(t)
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	var hits []string
	for _, f := range trackedFiles(t, root) {
		if !strings.HasSuffix(f, ".go") || strings.HasPrefix(f, "convert/") || strings.HasPrefix(f, "internal/srcgate/") ||
			strings.HasPrefix(f, "scripts/") || strings.Contains(f, "/gen/") || strings.Contains(f, "testdata/") {
			continue
		}
		if towerWord().MatchString(filepath.Base(f)) {
			hits = append(hits, f+": the file's name")
		}
		b, err := os.ReadFile(filepath.Join(root, f))
		if err != nil {
			t.Fatal(err)
		}
		hits = append(hits, towerHits(f, string(b))...)
	}
	if len(hits) != 0 {
		t.Fatalf("%d lines past the converter name a tower:\n%s", len(hits), strings.Join(hits, "\n"))
	}
}
