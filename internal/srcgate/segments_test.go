package srcgate

import (
	"errors"
	"go/ast"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"io"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

const modelPath = "github.com/jitllm/jitllm/model"

// modality is what names a field after one kind of input rather than the
// segment it is: the inputs the model's segments read are a list
// (Model.Runs), never a field each.
func modality() *regexp.Regexp {
	return regexp.MustCompile(`(?i)tower|audio|motion|vision|picture|video|clip|voice|image`)
}

// TestNoPackageNamesAPerModalityModelField: outside model/, no package reads
// a field of model.Model named for a kind of input. A segment is found in
// Model.Runs by the input kind its statement gives it, so a picture, a
// clip and a motion take one path, and a new kind of input is a statement,
// not a field and a function beside each.
func TestNoPackageNamesAPerModalityModelField(t *testing.T) {
	fset := token.NewFileSet()
	plantedModel := plantedPackage(t, fset, modelPath, nil,
		"package model\ntype Model struct{ Statement *int; Runs []int }\n")
	plantedStatement := plantedPackage(t, fset, "github.com/jitllm/jitllm/format/jlm", nil,
		"package jlm\ntype Statement struct{ Video *int }\n")
	planted := map[string]*types.Package{modelPath: plantedModel, plantedStatement.Path(): plantedStatement}
	files := []*ast.File{parseSrc(t, fset, "package p\n"+
		"import (\n\"github.com/jitllm/jitllm/model\"\n\"github.com/jitllm/jitllm/format/jlm\"\n)\n"+
		"func f(m *model.Model, t *jlm.Statement) (*int, *int, int) { return m.Statement, t.Video, len(m.Runs) }\n")}
	info := &types.Info{Selections: map[*ast.SelectorExpr]*types.Selection{}}
	conf := types.Config{Importer: importerOf(planted)}
	if _, err := conf.Check("planted", fset, files, info); err != nil {
		t.Fatal(err)
	}
	got := modalityFieldUses(fset, info, plantedModel)
	if len(got) != 1 || !strings.HasSuffix(got[0], ": model.Model.Statement") {
		t.Fatalf("a planted read of model.Model.Statement beside a run statement's own modality-named field and model.Model.Runs reads as %v: the gate cannot tell", got)
	}
	t.Logf("the planted violation: %s", got[0])

	testmodels.SourceTree(t)
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	var modules []string
	for _, f := range trackedFiles(t, root) {
		if path.Base(f) == "go.mod" && !strings.Contains(f, "testdata/") {
			modules = append(modules, filepath.Join(root, path.Dir(f)))
		}
	}
	exports := map[string]string{}
	var mine []listed
	for _, dir := range modules {
		for _, p := range goList(t, dir) {
			if p.Export != "" {
				exports[p.ImportPath] = p.Export
			}
			if !p.Standard && p.Module != nil && strings.HasPrefix(p.Module.Path, "github.com/jitllm/jitllm") {
				mine = append(mine, p)
			}
		}
	}
	tree := token.NewFileSet()
	imp := importer.ForCompiler(tree, "gc", func(path string) (io.ReadCloser, error) {
		f, ok := exports[path]
		if !ok {
			return nil, errors.New("no export data for " + path)
		}
		return os.Open(f)
	})
	model, err := imp.Import(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	checked := 0
	var found []string
	for _, p := range mine {
		if seen[p.ImportPath] || p.ImportPath == modelPath || strings.HasPrefix(p.ImportPath, modelPath+"/") ||
			!slices.Contains(p.Deps, modelPath) {
			continue
		}
		seen[p.ImportPath] = true
		var files []*ast.File
		for _, g := range p.GoFiles {
			af, err := parser.ParseFile(tree, filepath.Join(p.Dir, g), nil, 0)
			if err != nil {
				t.Fatal(err)
			}
			files = append(files, af)
		}
		info := &types.Info{Selections: map[*ast.SelectorExpr]*types.Selection{}}
		var errs []error
		conf := types.Config{Importer: imp, Error: func(err error) { errs = append(errs, err) }}
		conf.Check(p.ImportPath, tree, files, info)
		if len(errs) > 0 {
			t.Fatalf("%s does not type-check here, so its reads cannot be told: %v", p.ImportPath, errs[0])
		}
		found = append(found, modalityFieldUses(tree, info, model)...)
		checked++
	}
	if checked < 10 {
		t.Fatalf("checked %d packages importing %s: the tree was not listed, so this gate proved nothing", checked, modelPath)
	}
	sort.Strings(found)
	if len(found) > 0 {
		t.Errorf("%d read(s) of a model.Model field named for a kind of input; find the segment in Model.Runs by its input kind:\n%s",
			len(found), strings.Join(found, "\n"))
	}
	t.Logf("%d packages importing the model type-checked", checked)
}

// modalityFieldUses is every selection in info of a field of model's Model
// whose name is a kind of input's.
func modalityFieldUses(fset *token.FileSet, info *types.Info, model *types.Package) []string {
	fields, named := map[types.Object]bool{}, modality()
	if o, ok := model.Scope().Lookup("Model").(*types.TypeName); ok {
		if st, ok := o.Type().Underlying().(*types.Struct); ok {
			for i := range st.NumFields() {
				if f := st.Field(i); named.MatchString(f.Name()) {
					fields[f] = true
				}
			}
		}
	}
	var out []string
	for sel, s := range info.Selections {
		if s.Kind() == types.FieldVal && fields[s.Obj()] {
			out = append(out, fset.Position(sel.Sel.Pos()).String()+": model.Model."+sel.Sel.Name)
		}
	}
	return out
}

// plantedPackage is src type-checked as the package at path, its imports
// those of planted.
func plantedPackage(t *testing.T, fset *token.FileSet, path string, planted map[string]*types.Package, src string) *types.Package {
	t.Helper()
	conf := types.Config{Importer: importerOf(planted)}
	p, err := conf.Check(path, fset, []*ast.File{parseSrc(t, fset, src)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func parseSrc(t *testing.T, fset *token.FileSet, src string) *ast.File {
	t.Helper()
	af, err := parser.ParseFile(fset, "planted.go", src, 0)
	if err != nil {
		t.Fatal(err)
	}
	return af
}

// importerOf imports the packages of planted, and nothing else.
type importerOf map[string]*types.Package

func (im importerOf) Import(path string) (*types.Package, error) {
	if p, ok := im[path]; ok {
		return p, nil
	}
	return nil, errors.New("no planted package " + path)
}
