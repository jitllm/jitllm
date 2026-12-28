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

// TestNoTestBinaryCarriesTheTree holds every test file to embedding nothing:
// a test binary is what goes to a box that may hold no source, and a
// //go:embed in a test file puts a file of the tree -- testdata or source --
// inside it. A test reads what it needs where it lives (testmodels,
// testmodels.Fetched) or builds it, and a check that reads the source runs
// where the source is (testmodels.SourceTree).
func TestNoTestBinaryCarriesTheTree(t *testing.T) {
	testmodels.SourceTree(t)
	embed := regexp.MustCompile(`^\s*//go:embed\s`)
	if !embed.MatchString("//go:embed testdata/x.json") || embed.MatchString("// a //go:embed in a comment") {
		t.Fatal("the pattern does not tell a directive from prose")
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
		for i, line := range strings.Split(string(b), "\n") {
			if embed.MatchString(line) {
				found = append(found, f+":"+strconv.Itoa(i+1)+": "+strings.TrimSpace(line))
			}
		}
	}
	if read < 300 {
		t.Fatalf("read %d test files under %s: the tree was not found, so this gate proved nothing", read, root)
	}
	if len(found) > 0 {
		t.Fatalf("%d test file(s) embed a file of the tree into the test binary:\n%s", len(found), strings.Join(found, "\n"))
	}
}
