package srcgate

import (
	"go/ast"
	"go/parser"
	"go/token"
	"maps"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// featuresDir is the package that probes the host's capabilities, and
// featuresFiles its two declarations of the struct -- amd64's and every other
// architecture's, which must state the same fields so a caller needs no build
// tag.
const featuresDir = "engine/device/cpu"

func featuresFiles() []string {
	return []string{featuresDir + "/features_amd64.go", featuresDir + "/features_stub.go"}
}

// TestEveryProbedFeatureIsRead holds cpu.Features to RULE 11d: "A probe wired
// to nothing is worse than no probe." Every field the probe fills is read by
// production code that something outside the package reaches -- a decision
// (the ISA set a kernel declares, a tier), or a report that states it. A bit
// read from CPUID every process start and consumed by nothing is a capability
// the engine appears to know about and does not: six AVX-512 bits sat in that
// state, with no Tier value, no ISA bit and no line in the hardware report, so
// the owner of such a part was told nothing about the width this build emits.
//
// Reachability is by name, which is coarse on purpose: a field read only by a
// helper no caller outside the package can reach is as unread as one read
// nowhere, and a name-based closure says so without a type checker. Writes are
// not reads, so the prober and the tier-lowering helpers do not count, and
// tests do not count either -- features_test.go read all six and the engine
// read none.
func TestEveryProbedFeatureIsRead(t *testing.T) {
	testmodels.SourceTree(t)
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	fields := map[string][]string{}
	for _, f := range featuresFiles() {
		af, err := parser.ParseFile(fset, filepath.Join(root, filepath.FromSlash(f)), nil, parser.SkipObjectResolution)
		if err != nil {
			t.Fatal(err)
		}
		got := structFields(af, "Features")
		if len(got) < 15 {
			t.Fatalf("%s declares %d fields of Features: the struct was not found, so this gate proved nothing", f, len(got))
		}
		fields[f] = got
	}
	first := featuresFiles()[0]
	for _, f := range featuresFiles()[1:] {
		if !slices.Equal(fields[f], fields[first]) {
			t.Errorf("%s and %s declare different fields of Features (%v against %v): a caller then needs a build tag to ask",
				first, f, fields[f], fields[first])
		}
	}

	// The planted cases first: the sweep below is only worth reading if the
	// detector tells the four shapes apart.
	featurePlants(t)

	// The planted field: a name no file in the tree mentions must come back
	// unread, or the sweep below cannot fail.
	planted := "AVX1024F"
	names := append(append([]string(nil), fields[first]...), planted)
	unread, parsed := unreadFeatures(t, root, names)
	if parsed < 500 {
		t.Fatalf("parsed %d Go files under %s: the tree was not found, so this gate proved nothing", parsed, root)
	}
	if !slices.Contains(unread, planted) {
		t.Fatalf("the planted field %s was reported as read: the gate cannot fail", planted)
	}
	unread = slices.DeleteFunc(unread, func(n string) bool { return n == planted })
	if len(unread) > 0 {
		t.Errorf("%d field(s) of cpu.Features that nothing outside the probe reaches: %s\n"+
			"carry each to where it decides something or where a report states it, or take it out of the struct",
			len(unread), strings.Join(unread, ", "))
	}
	t.Logf("%d files read, %d fields of cpu.Features, all read", parsed, len(fields[first]))
}

// featurePlants runs the detector against planted sources, one per shape it
// has to tell apart: a field read by an accessor something outside reaches
// (read), one the probe only writes (unread), one read by a helper nothing
// outside can reach (unread), and one read by amd64's accessor whose stub
// twin of the same name reads nothing (read -- the twins are unioned, and
// taking the last declaration instead reported AVX2 and OSAVX as unread,
// which is how this case got here).
func featurePlants(t *testing.T) {
	t.Helper()
	outside := strings.Join([]string{
		"package p",
		"import \"x/cpu\"",
		"func f() int { return cpu.Probe().ISA() }",
	}, "\n")
	amd64 := strings.Join([]string{
		"package cpu",
		"type Features struct{ Read, Written, Buried, Twin bool }",
		"func (f Features) ISA() int {",
		"	return f.pick() + f.Twin2()",
		"}",
		"func (f Features) pick() int {",
		"	if f.Read {",
		"		return 1",
		"	}",
		"	return 0",
		"}",
		"func (f Features) Twin2() int {",
		"	if f.Twin {",
		"		return 1",
		"	}",
		"	return 0",
		"}",
		"func probe() Features {",
		"	var f Features",
		"	f.Written = true",
		"	return f",
		"}",
		"func buried(f Features) bool { return f.Buried }",
	}, "\n")
	stub := strings.Join([]string{
		"package cpu",
		"type Features struct{ Read, Written, Buried, Twin bool }",
		"func (f Features) Twin2() int { return 0 }",
	}, "\n")
	files := map[string]*ast.File{}
	fset := token.NewFileSet()
	for _, c := range []struct{ path, src string }{
		{"somewhere/else/use.go", outside},
		{featuresDir + "/features_amd64.go", amd64},
		{featuresDir + "/features_stub.go", stub},
	} {
		af, err := parser.ParseFile(fset, c.path, c.src, parser.SkipObjectResolution)
		if err != nil {
			t.Fatalf("%s: %v", c.path, err)
		}
		files[c.path] = af
	}
	want := []string{"Buried", "Written"}
	if got := readFeatures(files, []string{"Read", "Written", "Buried", "Twin"}); !slices.Equal(got, want) {
		t.Fatalf("planted: unread = %v, want %v: the detector cannot tell a consumed bit from a probed one", got, want)
	}
}

// unreadFeatures is the fields of names no production code outside
// featuresDir reads, and no function of featuresDir that such code can reach
// by name reads either, with the files it read.
func unreadFeatures(t *testing.T, root string, names []string) ([]string, int) {
	t.Helper()
	files := map[string]*ast.File{}
	fset := token.NewFileSet()
	for _, f := range trackedFiles(t, root) {
		parts := strings.Split(f, "/")
		if !strings.HasSuffix(f, ".go") || strings.HasSuffix(f, "_test.go") ||
			slices.Contains(parts, "gen") || slices.Contains(parts, "testdata") {
			continue
		}
		af, err := parser.ParseFile(fset, filepath.Join(root, filepath.FromSlash(f)), nil, parser.SkipObjectResolution)
		if err != nil {
			t.Errorf("%s: %v", f, err)
			continue
		}
		files[f] = af
	}
	return readFeatures(files, names), len(files)
}

// readFeatures is the fields of names that nothing can reach, over files
// keyed by their path in the tree. It is split from the walk so planted
// sources drive the same code (featurePlants).
func readFeatures(files map[string]*ast.File, names []string) []string {
	want := map[string]bool{}
	for _, n := range names {
		want[n] = true
	}
	read := map[string]bool{}             // a field read where anything can reach it
	inner := map[string]map[string]bool{} // a featuresDir function's field reads
	calls := map[string]map[string]bool{} // and the names it mentions
	seed := map[string]bool{}             // names mentioned from outside featuresDir
	for f, af := range files {
		own := path.Dir(f) == featuresDir
		written := writtenSelectors(af)
		for _, d := range af.Decls {
			fn, ok := d.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			rd, mentions := map[string]bool{}, map[string]bool{}
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				switch x := n.(type) {
				case *ast.SelectorExpr:
					if want[x.Sel.Name] && !written[x] {
						rd[x.Sel.Name] = true
					}
					mentions[x.Sel.Name] = true
				case *ast.Ident:
					mentions[x.Name] = true
				}
				return true
			})
			if !own {
				for n := range rd {
					read[n] = true
				}
				for n := range mentions {
					seed[n] = true
				}
				continue
			}
			// Union, never replace: the struct and its accessors have one
			// declaration per architecture (features_amd64.go and
			// features_stub.go), and overwriting by name would let the
			// stub's empty body hide what amd64's reads.
			if inner[fn.Name.Name] == nil {
				inner[fn.Name.Name], calls[fn.Name.Name] = map[string]bool{}, map[string]bool{}
			}
			maps.Copy(inner[fn.Name.Name], rd)
			maps.Copy(calls[fn.Name.Name], mentions)
		}
	}
	// The closure: a featuresDir function named from outside is reachable,
	// and so is anything it names.
	queue := make([]string, 0, len(seed))
	for n := range seed {
		if _, ok := inner[n]; ok {
			queue = append(queue, n)
		}
	}
	seen := map[string]bool{}
	for len(queue) > 0 {
		n := queue[len(queue)-1]
		queue = queue[:len(queue)-1]
		if seen[n] {
			continue
		}
		seen[n] = true
		for f := range inner[n] {
			read[f] = true
		}
		for m := range calls[n] {
			if _, ok := inner[m]; ok && !seen[m] {
				queue = append(queue, m)
			}
		}
	}
	var unread []string
	for _, n := range names {
		if !read[n] {
			unread = append(unread, n)
		}
	}
	sort.Strings(unread)
	return unread
}

// writtenSelectors is every selector that is assigned to in af: `f.X = v` and
// `f.X, f.Y = false, false` write X and Y, and a write is not a read -- the
// probe filling the struct and the helpers clearing it are not consumers of
// what they fill.
func writtenSelectors(af *ast.File) map[ast.Node]bool {
	w := map[ast.Node]bool{}
	ast.Inspect(af, func(n ast.Node) bool {
		as, ok := n.(*ast.AssignStmt)
		if !ok {
			return true
		}
		for _, lhs := range as.Lhs {
			if se, ok := lhs.(*ast.SelectorExpr); ok && as.Tok == token.ASSIGN {
				w[se] = true
			}
		}
		return true
	})
	return w
}

// structFields is the names of the fields type name declares in af, in order.
func structFields(af *ast.File, name string) []string {
	var out []string
	for _, d := range af.Decls {
		g, ok := d.(*ast.GenDecl)
		if !ok || g.Tok != token.TYPE {
			continue
		}
		for _, s := range g.Specs {
			ts, ok := s.(*ast.TypeSpec)
			if !ok || ts.Name.Name != name {
				continue
			}
			st, ok := ts.Type.(*ast.StructType)
			if !ok {
				continue
			}
			for _, fl := range st.Fields.List {
				for _, id := range fl.Names {
					out = append(out, id.Name)
				}
			}
		}
	}
	return out
}
