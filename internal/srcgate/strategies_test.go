package srcgate

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// strategyNames are the placement strategies pages by use rate made
// redundant. A mixture's experts page because its offer says so
// (device.LayerPlan.PageExperts), the instance deciding it from one
// page-placement decision; the card's one page space is made from the room
// placement leaves (makeSpace) or the pages a caller states
// (Config.SpacePages). The stream trial, which measured a placement that
// paged experts against the host, went with them: each step's misses run
// where their measured cost is lower (the card's missUploads).
func strategyNames() map[string]bool {
	return map[string]bool{
		"AutoStream": true, "AutoStreamer": true, "autoStreams": true, "NoAutoStream": true, "WithAutoStream": true,
		"streamsInstead": true,
		"expertMode":     true, "expAuto": true, "expCard": true,
		"PlaceExperts": true, "SetExpertMode": true, "ExpertPlacer": true, "ExpertModer": true,
		"sizeAutoCaches":   true,
		"StreamCacheSlots": true, "StreamCacheFund": true, "CacheFunder": true, "CacheShort": true,
		"fundCaches": true, "fundSheets": true,
		"initStreamTrial": true, "WithStreamTrial": true, "WithStreamTrialAA": true, "trialArm": true,
	}
}

// TestTheStrategiesAreGone holds the tree to pages by use rate: no Go file of the
// module, a test's included, declares or uses a name of strategyNames, and
// the GPU tier holds no forward-only cursor (a field cur on gpu.GPU): a
// block is offered first to the device holding the block below it. The
// violations, a method of one of the names and the cursor field, are seen.
func TestTheStrategiesAreGone(t *testing.T) {
	testmodels.SourceTree(t)
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	names := strategyNames()
	fset := token.NewFileSet()
	files := 0
	sawGPU := false
	err = filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			switch d.Name() {
			case ".git", ".notes", "testdata", "node_modules", "vendor", "website":
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(path, ".go") {
			return nil
		}
		f, err := parser.ParseFile(fset, path, nil, 0)
		if err != nil {
			return err
		}
		files++
		rel, _ := filepath.Rel(root, path)
		for _, at := range strategyUses(fset, f, names) {
			t.Errorf("%s: a deleted placement strategy is back", at)
		}
		if filepath.ToSlash(filepath.Dir(rel)) == "engine/device/gpu" {
			got, seen := gpuCursor(fset, f)
			sawGPU = sawGPU || seen
			for _, at := range got {
				t.Errorf("%s: the GPU tier holds a forward-only cursor", at)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if files < 500 || !sawGPU {
		t.Fatalf("read %d Go files (gpu.GPU seen: %v): the gate read nothing", files, sawGPU)
	}

	src := "package gpu\n\ntype GPU struct{ cur int }\n\nfunc (g *GPU) AutoStream(li int) bool { return g.cur > li }\n"
	f, err := parser.ParseFile(fset, "violation.go", src, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(strategyUses(fset, f, names)) == 0 {
		t.Error("a method named AutoStream was not seen: the gate cannot fail")
	}
	if got, _ := gpuCursor(fset, f); len(got) == 0 {
		t.Error("a cursor field on gpu.GPU was not seen: the gate cannot fail")
	}
}

// strategyUses is where f declares or uses one of names.
func strategyUses(fset *token.FileSet, f *ast.File, names map[string]bool) []string {
	var out []string
	ast.Inspect(f, func(x ast.Node) bool {
		if id, ok := x.(*ast.Ident); ok && names[id.Name] {
			out = append(out, fset.Position(id.Pos()).String()+" "+id.Name)
		}
		return true
	})
	return out
}

// gpuCursor is where f's type GPU has a field cur, and whether f declares
// the type.
func gpuCursor(fset *token.FileSet, f *ast.File) ([]string, bool) {
	var out []string
	seen := false
	ast.Inspect(f, func(x ast.Node) bool {
		ts, ok := x.(*ast.TypeSpec)
		if !ok || ts.Name.Name != "GPU" {
			return true
		}
		st, ok := ts.Type.(*ast.StructType)
		if !ok {
			return true
		}
		seen = true
		for _, fl := range st.Fields.List {
			for _, n := range fl.Names {
				if n.Name == "cur" {
					out = append(out, fset.Position(n.Pos()).String())
				}
			}
		}
		return false
	})
	return out, seen
}
