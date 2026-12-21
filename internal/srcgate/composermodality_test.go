package srcgate

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"
	"unicode"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestTheComposerAsksNoModality: composer/ asks nothing about the kind of
// input a model reads. It is handed a program and its tensors and it emits
// code for the device in front of it; which of a model's calls that program
// is, and whether that call reads pixels, samples or tokens, is the
// container's statement and the engine's to act on. A predicate named for a
// kind of input -- a Vision() over a role, a Tower() on an interface the
// composer declares -- is the composer reasoning about model structure, which
// is what put a container check (unread) in the code generator; that check is
// the converter's now (convert.readsEveryStated). The container's own such
// predicate is gone: which page array a tensor lives in is jlm.Role.InRun(),
// a question about the trunk and the runs beside it, not about a modality.
//
// What this reads as asking: a call of no arguments whose name is a kind of
// input's, and a function or interface method of no parameters so named. An
// op over a picture's samples is not one of them -- composing OpPicture,
// OpPatchify and a resampler's Clip(lo, hi) is exactly the composer's job --
// so an argument or a parameter takes a name out of the gate.
func TestTheComposerAsksNoModality(t *testing.T) {
	fset := token.NewFileSet()
	planted := parseSrc(t, fset, "package p\n"+
		"type model interface{ Tower() bool }\n"+
		"type swr struct{}\n"+
		"func (s swr) Clip(lo, hi int) int { return lo + hi }\n"+
		"func (s swr) Rows() int { return 0 }\n"+
		"func divisionOperands() int { return 0 }\n"+
		"func f(m model, e entry, s swr) bool { return e.Role.Vision() != m.Tower() || s.Clip(1, 2)+s.Rows()+divisionOperands() == 0 }\n"+
		"type entry struct{ Role role }\n"+
		"type role int\n"+
		"func (r role) Vision() bool { return false }\n")
	got := modalityAsks(fset, planted)
	if len(got) != 4 {
		t.Fatalf("a planted interface method, its call, a Role.Vision() call and its declaration, beside Clip(lo, hi), Rows() and divisionOperands(), read as %v: the gate cannot tell", got)
	}
	for _, want := range []string{"Tower", "Vision"} {
		if !strings.Contains(strings.Join(got, " "), want) {
			t.Fatalf("the planted violation %s is not seen: %v", want, got)
		}
	}
	t.Logf("the planted violations: %v", got)

	testmodels.SourceTree(t)
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	tree := token.NewFileSet()
	var found []string
	read := 0
	for _, f := range trackedFiles(t, root) {
		if !strings.HasPrefix(f, "composer/") || path.Ext(f) != ".go" {
			continue
		}
		af, err := parser.ParseFile(tree, filepath.Join(root, f), nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		read++
		found = append(found, modalityAsks(tree, af)...)
	}
	if read < 100 {
		t.Fatalf("read %d files under composer/: the tree was not listed, so this gate proved nothing", read)
	}
	sort.Strings(found)
	if len(found) > 0 {
		t.Errorf("%d place(s) where composer/ asks what kind of input a model reads; the composer is handed a program, and what the program is of is the container's statement:\n%s",
			len(found), strings.Join(found, "\n"))
	}
	t.Logf("%d files under composer/ ask nothing about a kind of input", read)
}

// inputKind is modality()'s words, anchored: a name asks about a kind of
// input when one of its camel-case words IS one of them, not when it
// contains one -- "divisionOperands" holds "vision" and names no input.
func inputKind() *regexp.Regexp {
	return regexp.MustCompile(`(?i)^(?:` + strings.TrimPrefix(modality().String(), "(?i)") + `)s?$`)
}

// namesAnInputKind says one of name's camel-case words is a kind of input's.
func namesAnInputKind(named *regexp.Regexp, name string) bool {
	start := 0
	for i, r := range name {
		if i > start && unicode.IsUpper(r) {
			if named.MatchString(name[start:i]) {
				return true
			}
			start = i
		}
	}
	return named.MatchString(name[start:])
}

// modalityAsks is every call of no arguments in af whose name is a kind of
// input's, and every function or interface method of no parameters so named.
func modalityAsks(fset *token.FileSet, af *ast.File) []string {
	named := inputKind()
	var out []string
	at := func(pos token.Pos, what, name string) {
		out = append(out, fset.Position(pos).String()+": "+what+" "+name)
	}
	ast.Inspect(af, func(n ast.Node) bool {
		switch n := n.(type) {
		case *ast.CallExpr:
			if len(n.Args) > 0 {
				return true
			}
			if sel, ok := n.Fun.(*ast.SelectorExpr); ok && namesAnInputKind(named, sel.Sel.Name) {
				at(sel.Sel.Pos(), "a call of", sel.Sel.Name+"()")
			}
		case *ast.FuncDecl:
			if namesAnInputKind(named, n.Name.Name) && n.Type.Params.NumFields() == 0 {
				at(n.Name.Pos(), "a declaration of", n.Name.Name+"()")
			}
		case *ast.InterfaceType:
			for _, m := range n.Methods.List {
				ft, ok := m.Type.(*ast.FuncType)
				if !ok || ft.Params.NumFields() != 0 {
					continue
				}
				for _, id := range m.Names {
					if namesAnInputKind(named, id.Name) {
						at(id.Pos(), "an interface method", id.Name+"()")
					}
				}
			}
		}
		return true
	})
	return out
}
