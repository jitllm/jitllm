package srcgate

import (
	"go/parser"
	"go/token"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// composerTestConverterImports are the composer's TEST files that reach into
// the converter, each with why. Production code is the boundary this gate
// holds; a test may read the converter's reference arithmetic to gate a
// composed form against it, and these are the ones that do. The list is the
// record: a test file not on it fails, so a new one is a decision somebody
// makes rather than a drift.
func composerTestConverterImports() map[string][]string {
	return map[string][]string{
		// gather.ClipMask and gather.Untile are the converter's own
		// definitions of the mask and of the windows' order; the composed
		// CPU kernels are gated against them.
		"composer/cpuclipmask_test.go": {"github.com/jitllm/jitllm/convert/gather"},
		"composer/cputiles_test.go":    {"github.com/jitllm/jitllm/convert/gather"},
		// The replay gate reads a real GGUF's tensors to drive a composed
		// form over the weights a model ships with.
		"composer/gpureplay_test.go": {
			"github.com/jitllm/jitllm/convert/gguf",
			"github.com/jitllm/jitllm/convert/meta",
		},
		// convert.SparseMixerWeight builds sparsemixer's routed weight as a
		// jlm.Expr from the converter's own expression helpers; the gate
		// composes that expression and checks what it computes.
		"composer/gpustated_test.go": {"github.com/jitllm/jitllm/convert"},
	}
}

// composerFileReaders are the imports a composer source may not have: the
// composer generates code and never runs a model, so it reads no file and
// parses no data. The import is the enforceable form of "opens no file" -- a
// list of call names misses a wrapper -- and no composer source has one.
func composerFileReaders() []string {
	return []string{"embed", "encoding/json", "io/ioutil", "os", "os/exec"}
}

// TestTheComposerBuildsOnNothingOfTheConverter holds the composer's boundary:
// it imports nothing from the converter and reads none of its jsons. Three
// checks:
//
//   - nothing ./composer/... builds on -- directly or through the packages it
//     imports -- is the converter (github.com/jitllm/jitllm/convert or a
//     package under it). What a family's reference does is read at conversion
//     and written into the container (RULE 7); the composer is handed a
//     container's record and a device, never a source file.
//   - no composer source carries a //go:embed directive or imports a package
//     that opens a file or parses data (composerFileReaders). format/jlm
//     reads files and parses JSON, and the composer builds on it, because the
//     container's reader is where a file is read; so this check is on the
//     composer's own sources, not on what they transitively import.
//   - the composer's test files that reach into the converter are exactly
//     composerTestConverterImports; an unlisted one fails.
//
// Each check is run against a violation: a composer file importing the
// converter, and a source that embeds, parses JSON and opens a file.
func TestTheComposerBuildsOnNothingOfTheConverter(t *testing.T) {
	testmodels.SourceTree(t)
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	converter := func(paths []string) []string {
		var in []string
		for _, p := range paths {
			if p == "github.com/jitllm/jitllm/convert" || strings.HasPrefix(p, "github.com/jitllm/jitllm/convert/") {
				in = append(in, p)
			}
		}
		return in
	}
	all := goListDeps(t, root, "", "./composer/...")
	if len(all) < 50 || !slices.Contains(all, "github.com/jitllm/jitllm/composer") {
		t.Fatalf("go list -deps ./composer/... listed %d packages and not the composer itself: the gate read nothing", len(all))
	}
	if in := converter(all); len(in) > 0 {
		t.Errorf("the composer builds on %d package(s) of the converter: %s", len(in), strings.Join(in, ", "))
	}

	// The composer's own sources: no embed, no parse, no file.
	prod, tests := composerSources(t, root)
	if len(prod) < 100 {
		t.Fatalf("read %d composer sources: the gate read nothing", len(prod))
	}
	for _, p := range prod {
		rel, _ := filepath.Rel(root, p)
		src, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		for _, bad := range composerReads(filepath.ToSlash(rel), src) {
			t.Errorf("%s", bad)
		}
	}

	// The test files that reach into the converter.
	want := composerTestConverterImports()
	got := map[string][]string{}
	for _, p := range tests {
		rel, _ := filepath.Rel(root, p)
		rel = filepath.ToSlash(rel)
		src, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		if in := converter(fileImports(t, rel, src)); len(in) > 0 {
			sort.Strings(in)
			got[rel] = in
		}
	}
	for rel, in := range got {
		w, listed := want[rel]
		switch {
		case !listed:
			t.Errorf("%s imports %s: a composer test reaching into the converter is a decision, and this one is on no list (composerTestConverterImports)",
				rel, strings.Join(in, ", "))
		case !slices.Equal(in, w):
			t.Errorf("%s imports %s, and its line records %s", rel, strings.Join(in, ", "), strings.Join(w, ", "))
		}
	}
	for rel := range want {
		if _, ok := got[rel]; !ok {
			t.Logf("%s no longer reaches into the converter: drop its line", rel)
		}
	}

	// The violation: a composer source importing the converter.
	tmp := t.TempDir()
	src := filepath.Join(tmp, "violation.go")
	if err := os.WriteFile(src, []byte("package composer\n\nimport _ \"github.com/jitllm/jitllm/convert/gather\"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	ov := filepath.Join(tmp, "overlay.json")
	j := `{"Replace":{"` + filepath.ToSlash(filepath.Join(root, "composer", "zz_violation.go")) + `":"` + filepath.ToSlash(src) + `"}}`
	if err := os.WriteFile(ov, []byte(j), 0o644); err != nil {
		t.Fatal(err)
	}
	if in := converter(goListDeps(t, root, ov, "./composer/...")); len(in) == 0 {
		t.Error("a composer file importing convert/gather was not seen: the gate cannot fail")
	}

	// The violation: a source that embeds, parses and opens.
	viol := `package composer

import (
	"embed"
	"encoding/json"
	"os"
)

//go:embed forms.json
var forms embed.FS

func read(p string) error {
	b, err := os.ReadFile(p)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, &struct{}{})
}
`
	if bad := composerReads("composer/viol.go", []byte(viol)); len(bad) != 4 {
		t.Errorf("a source that embeds, parses JSON and opens a file gave %v, want 4 findings (the directive and three imports)", bad)
	}
}

// goListDeps is every package pkg builds on, itself among them, as the go
// tool lists them; overlay, where it is not empty, is a -overlay file.
func goListDeps(t *testing.T, root, overlay, pkg string) []string {
	t.Helper()
	goTool := filepath.Join(runtime.GOROOT(), "bin", "go")
	if _, err := os.Stat(goTool); err != nil {
		p, err := exec.LookPath("go")
		if err != nil {
			t.Fatalf("no go tool to list %s's imports with: %v", pkg, err)
		}
		goTool = p
	}
	args := []string{"list", "-deps", "-f", "{{.ImportPath}}"}
	if overlay != "" {
		args = append(args, "-overlay", overlay)
	}
	cmd := exec.Command(goTool, append(args, pkg)...)
	cmd.Dir = root
	cmd.Env = append(os.Environ(), "CGO_ENABLED=0")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("go list -deps %s: %v\n%s", pkg, err, out)
	}
	return strings.Fields(string(out))
}

// composerSources are the composer tree's Go files, its production ones and
// its tests apart; testdata and dot directories are not read.
func composerSources(t *testing.T, root string) (prod, tests []string) {
	t.Helper()
	err := filepath.Walk(filepath.Join(root, "composer"), func(p string, fi os.FileInfo, err error) error {
		if err != nil {
			return err
		}
		if fi.IsDir() && (fi.Name() == "testdata" || strings.HasPrefix(fi.Name(), ".")) {
			return filepath.SkipDir
		}
		if fi.IsDir() || !strings.HasSuffix(p, ".go") {
			return nil
		}
		if strings.HasSuffix(p, "_test.go") {
			tests = append(tests, p)
		} else {
			prod = append(prod, p)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	sort.Strings(prod)
	sort.Strings(tests)
	return prod, tests
}

// composerReads is every //go:embed directive in src and every import of a
// package that opens a file or parses data (composerFileReaders).
func composerReads(rel string, src []byte) []string {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, rel, src, parser.ParseComments)
	if err != nil {
		return []string{rel + ": " + err.Error()}
	}
	var out []string
	for _, g := range file.Comments {
		for _, c := range g.List {
			if strings.HasPrefix(c.Text, "//go:embed") {
				out = append(out, fset.Position(c.Pos()).String()+": embeds a file: the composer generates code and reads nothing")
			}
		}
	}
	for _, im := range file.Imports {
		path, err := strconv.Unquote(im.Path.Value)
		if err != nil {
			continue
		}
		if slices.Contains(composerFileReaders(), path) {
			out = append(out, fset.Position(im.Pos()).String()+": imports "+path+": the composer generates code and reads nothing")
		}
	}
	return out
}

// fileImports are the import paths of one source.
func fileImports(t *testing.T, rel string, src []byte) []string {
	t.Helper()
	file, err := parser.ParseFile(token.NewFileSet(), rel, src, parser.ImportsOnly)
	if err != nil {
		t.Fatalf("%s: %v", rel, err)
	}
	var out []string
	for _, im := range file.Imports {
		if p, err := strconv.Unquote(im.Path.Value); err == nil {
			out = append(out, p)
		}
	}
	return out
}
