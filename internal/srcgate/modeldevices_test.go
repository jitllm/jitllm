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

// TestTheModelHoldsNoDevice holds .notes/design/instance-paging.md's step 5: the
// model holds nothing of a device. No type of model/ has a field whose type
// names one of the device contract's interfaces (engine/device, and the CPU
// device's in engine/device/cpudev) -- the devices' vocabulary -- itself or inside
// a pointer, slice, map, channel or func type, and Model.Close calls nothing
// but its container's Close: what a device keeps of the model goes with the
// last instance holding it there. The violations, a registry of host-memory
// devices and a Close that releases them, are seen.
func TestTheModelHoldsNoDevice(t *testing.T) {
	testmodels.SourceTree(t)
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	notTest := func(fi fs.FileInfo) bool { return !strings.HasSuffix(fi.Name(), "_test.go") }
	ifaces := map[string]map[string]bool{}
	for _, dir := range deviceContract() {
		pkgs, err := parser.ParseDir(fset, filepath.Join(root, dir), notTest, 0)
		if err != nil {
			t.Fatal(err)
		}
		in := map[string]bool{}
		for _, p := range pkgs {
			for _, f := range p.Files {
				for _, d := range f.Decls {
					gd, ok := d.(*ast.GenDecl)
					if !ok {
						continue
					}
					for _, sp := range gd.Specs {
						if ts, ok := sp.(*ast.TypeSpec); ok {
							if _, ok := ts.Type.(*ast.InterfaceType); ok {
								in[ts.Name.Name] = true
							}
						}
					}
				}
			}
		}
		ifaces["github.com/jitllm/jitllm/"+dir] = in
	}
	dev, cpu := ifaces["github.com/jitllm/jitllm/engine/device"], ifaces["github.com/jitllm/jitllm/engine/device/cpudev"]
	if len(dev) < 10 || !dev["Layer"] || !dev["ModelOwner"] || !cpu["History"] {
		t.Fatalf("read %d of the device contract's interfaces and %d of the CPU device's: the gate read nothing", len(dev), len(cpu))
	}

	pkgs, err := parser.ParseDir(fset, filepath.Join(root, "model"), notTest, 0)
	if err != nil {
		t.Fatal(err)
	}
	structs, closes := 0, 0
	for _, p := range pkgs {
		for _, f := range p.Files {
			got, n := deviceFields(fset, f, ifaces)
			structs += n
			for _, at := range got {
				t.Errorf("%s: a model type holds a device", at)
			}
			for _, bad := range closeCalls(fset, f) {
				t.Errorf("%s: Model.Close calls more than its container's Close", bad)
			}
			closes += closeDecls(f)
		}
	}
	if structs < 10 || closes != 1 {
		t.Fatalf("read %d struct types and %d Model.Close of model/: the gate read nothing", structs, closes)
	}

	src := `package model

import (
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/cpudev"
)

type pageAsk struct{ devs map[device.Layer]int }

type Model struct {
	Container interface{ Close() error }
	owners    []device.ModelOwner
	history   func() cpudev.History
}

func (m *Model) Close() error {
	for _, o := range m.owners {
		o.ReleaseModel(0)
	}
	return m.Container.Close()
}
`
	f, err := parser.ParseFile(fset, "violation.go", src, 0)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := deviceFields(fset, f, ifaces); len(got) != 3 {
		t.Errorf("a registry of devices, a slice of owners and a func of a CPU history: %d seen, want 3: the gate cannot fail", len(got))
	}
	if len(closeCalls(fset, f)) == 0 {
		t.Error("a Close releasing the devices was not seen: the gate cannot fail")
	}
}

// deviceFields is where f's struct types hold one of the interfaces ifaces
// holds by package path, and how many struct types it has.
func deviceFields(fset *token.FileSet, f *ast.File, ifaces map[string]map[string]bool) ([]string, int) {
	names := map[string]map[string]bool{}
	for _, im := range f.Imports {
		p := strings.Trim(im.Path.Value, `"`)
		in, ok := ifaces[p]
		if !ok {
			continue
		}
		name := p[strings.LastIndex(p, "/")+1:]
		if im.Name != nil {
			name = im.Name.Name
		}
		names[name] = in
	}
	var out []string
	n := 0
	ast.Inspect(f, func(x ast.Node) bool {
		st, ok := x.(*ast.StructType)
		if !ok {
			return true
		}
		n++
		for _, fl := range st.Fields.List {
			ast.Inspect(fl.Type, func(y ast.Node) bool {
				se, ok := y.(*ast.SelectorExpr)
				if !ok {
					return true
				}
				if id, ok := se.X.(*ast.Ident); ok && names[id.Name][se.Sel.Name] {
					out = append(out, fset.Position(fl.Pos()).String()+" "+id.Name+"."+se.Sel.Name)
				}
				return true
			})
		}
		return true
	})
	return out, n
}

// deviceContract is where the devices' vocabulary is declared: the contract
// both sides name, and the CPU device's own.
func deviceContract() []string { return []string{"engine/device", "engine/device/cpudev"} }

// closeDecls counts f's methods named Close on *Model.
func closeDecls(f *ast.File) int {
	n := 0
	for _, d := range f.Decls {
		if fd, ok := d.(*ast.FuncDecl); ok && isModelClose(fd) {
			n++
		}
	}
	return n
}

// closeCalls is every call in Model.Close but its container's Close.
func closeCalls(fset *token.FileSet, f *ast.File) []string {
	var out []string
	for _, d := range f.Decls {
		fd, ok := d.(*ast.FuncDecl)
		if !ok || !isModelClose(fd) || fd.Body == nil {
			continue
		}
		ast.Inspect(fd.Body, func(x ast.Node) bool {
			c, ok := x.(*ast.CallExpr)
			if !ok {
				return true
			}
			if se, ok := c.Fun.(*ast.SelectorExpr); ok && se.Sel.Name == "Close" {
				if in, ok := se.X.(*ast.SelectorExpr); ok && in.Sel.Name == "Container" {
					return true
				}
			}
			out = append(out, fset.Position(c.Pos()).String())
			return true
		})
	}
	return out
}

func isModelClose(fd *ast.FuncDecl) bool {
	if fd.Name.Name != "Close" || fd.Recv == nil || len(fd.Recv.List) != 1 {
		return false
	}
	st, ok := fd.Recv.List[0].Type.(*ast.StarExpr)
	if !ok {
		return false
	}
	id, ok := st.X.(*ast.Ident)
	return ok && id.Name == "Model"
}
