package srcgate

import (
	"fmt"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestNoTestBinaryCarriesTheTree holds every test file to embedding nothing:
// a test binary is what goes to a box that may hold no source, and a
// //go:embed in a test file puts a file of the tree -- testdata or source --
// inside it. A test reads what it needs where it lives (testmodels,
// testmodels.Fetched) or builds it, and a check that reads the source runs
// where the source is (testmodels.SourceTree).
func TestNoTestBinaryCarriesTheTree(t *testing.T) {
	testmodels.SourceTree(t)
	planted := "package p\n\nimport \"embed\"\n\n//go:embed testdata/x.json\nvar x embed.FS\n\nconst s = `\n//go:embed in a string\n`\n\n// a //go:embed in prose\n"
	if got := embedDirectives(t, "planted_test.go", []byte(planted)); len(got) != 1 || !strings.HasPrefix(got[0], "planted_test.go:5:") {
		t.Fatalf("the planted file reads as %q: want its one directive, not the string or the prose", got)
	}
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	read := 0
	var found []string
	for _, f := range trackedFiles(t, root) {
		if !strings.HasSuffix(f, "_test.go") {
			continue
		}
		b, err := os.ReadFile(filepath.Join(root, f))
		if err != nil {
			t.Errorf("%s: %v", f, err)
			continue
		}
		read++
		found = append(found, embedDirectives(t, f, b)...)
	}
	if read < 300 {
		t.Fatalf("read %d test files under %s: the tree was not found, so this gate proved nothing", read, root)
	}
	if len(found) > 0 {
		t.Fatalf("%d test file(s) embed a file of the tree into the test binary:\n%s", len(found), strings.Join(found, "\n"))
	}
}

// embedDirectives lists the //go:embed directives of a Go file: comments the parser
// reads as comments, so a directive quoted inside a string is not one.
func embedDirectives(t *testing.T, name string, src []byte) []string {
	t.Helper()
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, name, src, parser.ParseComments)
	if err != nil {
		t.Errorf("%s: %v", name, err)
		return nil
	}
	var out []string
	for _, g := range f.Comments {
		for _, c := range g.List {
			if strings.HasPrefix(c.Text, "//go:embed ") {
				out = append(out, fmt.Sprintf("%s: %s", fset.Position(c.Pos()), c.Text))
			}
		}
	}
	return out
}
