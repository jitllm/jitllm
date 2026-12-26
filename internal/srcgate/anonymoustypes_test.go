package srcgate

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestNoAnonymousTypes holds production code to named types: no struct or
// interface type written inline (a table row, a decoded wire shape, a type
// assertion's method set). The empty struct and the empty interface name
// nothing to reuse and stay. Tests, generated files, gen and testdata
// directories are left as they are.
func TestNoAnonymousTypes(t *testing.T) {
	testmodels.SourceTree(t)
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	parsed := 0
	var found []string
	for _, f := range trackedFiles(t, root) {
		parts := strings.Split(f, "/")
		if !strings.HasSuffix(f, ".go") || strings.HasSuffix(f, "_test.go") ||
			slices.Contains(parts, "gen") || slices.Contains(parts, "testdata") || slices.Contains(parts, "vendor") {
			continue
		}
		af, err := parser.ParseFile(fset, filepath.Join(root, f), nil, parser.ParseComments|parser.SkipObjectResolution)
		if err != nil {
			t.Errorf("%s: %v", f, err)
			continue
		}
		if isGenerated(af) {
			continue
		}
		parsed++
		for _, d := range af.Decls {
			inspectAnonymous(d, func(n ast.Node, what string) {
				found = append(found, fmt.Sprintf("%s:%d: %s", f, fset.Position(n.Pos()).Line, what))
			})
		}
	}
	if parsed < 500 {
		t.Fatalf("parsed %d Go files under %s: the tree was not found, so this gate proved nothing", parsed, root)
	}
	if len(found) > 0 {
		t.Errorf("%d anonymous struct or interface types in %d Go files; name each:\n%s", len(found), parsed, strings.Join(found, "\n"))
	}
}

// inspectAnonymous reports each non-empty struct or interface type under n
// that is not the type of a type declaration, which names it.
func inspectAnonymous(n ast.Node, report func(ast.Node, string)) {
	named := map[ast.Node]bool{}
	ast.Inspect(n, func(x ast.Node) bool {
		if ts, ok := x.(*ast.TypeSpec); ok {
			named[ts.Type] = true
		}
		return true
	})
	ast.Inspect(n, func(x ast.Node) bool {
		switch t := x.(type) {
		case *ast.StructType:
			if !named[x] && len(t.Fields.List) > 0 {
				report(x, "anonymous struct")
			}
		case *ast.InterfaceType:
			if !named[x] && len(t.Methods.List) > 0 {
				report(x, "anonymous interface")
			}
		}
		return true
	})
}

func isGenerated(f *ast.File) bool {
	for _, cg := range f.Comments {
		for _, c := range cg.List {
			if strings.HasPrefix(c.Text, "// Code generated ") && strings.HasSuffix(c.Text, " DO NOT EDIT.") {
				return true
			}
		}
		if cg.Pos() > f.Package {
			break
		}
	}
	return false
}
