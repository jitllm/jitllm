package srcgate

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
	"unicode"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// familyDirs are the trees that run a model: none of them may know which
// family a model is. The converter is where a family's facts are read and
// stated (RULE 7); past it a model is the graph its container states.
func familyDirs() []string { return []string{"model", "engine", "nn", "composer", "graph", "backend"} }

// familyShort are names this tree gave families that no architecture
// constant spells: Kimi-K3, Qwen3.8-Flash-Next, DeepSeek-V4 and V3.2, and the
// sparse attentions named for MiniMax and Qwen.
func familyShort() []string { return []string{"k3", "q4e", "ds4", "ds32", "msa", "qsa"} }

// familyBare are stems that name a family only with a digit after them:
// alone, phi is an SSA phi node.
func familyBare(s string) bool { return s == "phi" }

// familyGeneric are architecture-name stems that are also ordinary words.
func familyGeneric(s string) bool {
	switch s {
	case "seed", "clip", "dots", "modern", "command", "stable", "nomic", "arcee", "gpt", "lfm", "smol", "star":
		return true
	}
	return false
}

// TestNoFamilyCode holds the engine to knowing no family: the architecture
// is the converter's alone, so nothing under familyDirs imports convert/ or
// reads its architecture type or constants, nothing asks an architecture
// what it means (a method on an Arch value but its name and validity), and no
// file, type, function, method, field, variable or constant under familyDirs
// is named for a family. The names are every list the converter keeps
// (familyNames): the library's GGUF architectures (qwen4exp, its stem qwen;
// kimi-k3 is kimik3, its stem kimi), its projectors' labels (internvl,
// idefics3, pixtral) and its safetensors classes, plus familyShort. A string
// is read where it is branched on: compared, a switch case, or matched by the
// strings package. The violations -- the converter imported in a model, an
// architecture read and asked there, a family's field, a projector's type, a
// class's field, a family's file, a branch on a family's name -- are seen.
//
// The container is TestTheContainerNamesNoFamily's, which holds format/jlm to
// the same rule over every name it states, literals included, and the
// converter's own count is TestConverterFamilyCodeOnlyShrinks's, which reads
// namedDecls as this gate does. The three read ONE name set: a projector's or
// a class's word was invisible here, so a model/internvl.go declaring
// internvlRows passed this gate while the same text failed the container's.
func TestNoFamilyCode(t *testing.T) {
	testmodels.SourceTree(t)
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	fam := familyNames(t)
	files := 0
	for _, d := range familyDirs() {
		err := filepath.Walk(filepath.Join(root, d), func(p string, fi os.FileInfo, err error) error {
			if err != nil {
				return err
			}
			if fi.IsDir() && (fi.Name() == "testdata" || strings.HasPrefix(fi.Name(), ".")) {
				return filepath.SkipDir
			}
			if fi.IsDir() || !strings.HasSuffix(p, ".go") || strings.HasSuffix(p, "_test.go") {
				return nil
			}
			rel, _ := filepath.Rel(root, p)
			files++
			if fam.fileNamed(fi.Name()) {
				t.Errorf("%s: a file named for a family", rel)
			}
			src, err := os.ReadFile(p)
			if err != nil {
				return err
			}
			for _, bad := range fam.inSource(rel, src) {
				t.Errorf("%s", bad)
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	if files < 300 {
		t.Fatalf("read %d files under %v: the gate read nothing", files, familyDirs())
	}
	viol := `package model

import "github.com/jitllm/jitllm/convert"

type layer struct{ q4e bool }

func swa(a convert.Arch) bool { return a == convert.ArchGemma4 }

func isQwen3Block() {}

func opPhi() {}

func rope(c *convert.Config) bool { return c.Arch.XDRope() || c.Arch.Valid() }

func local(name string) bool { return name == "gemma3" || strings.HasPrefix(name, "qwen") }

func norm(name string) int {
	switch name {
	case "llama4":
		return 1
	}
	return 0
}

type internvlRows struct{ idefics3 bool }

func pixtralRope() {}

func classed(name string) bool { return name == "ErgoForCausalLM" || name == "internvl" }
`
	got := fam.inSource("model/viol.go", []byte(viol))
	if len(got) != 14 {
		t.Errorf("the violations gave %d findings, want 14 (the converter imported, a field, the architecture type, "+
			"an architecture, a function, an architecture asked, three branches on a family's name, a projector's "+
			"type and its field, a projector's function, a branch on a class and one on a projector): %v", len(got), got)
	}
	for _, n := range []string{"q4erun.go", "gemma4.go", "k3run.go", "internvl.go", "pixtralrope.go"} {
		if !fam.fileNamed(n) {
			t.Errorf("the violation %s is not seen as a family's file", n)
		}
	}
	for _, n := range []string{"mrope.go", "philox.go", "llamacpp_engine.go", "phase.go", "mla.go"} {
		if fam.fileNamed(n) {
			t.Errorf("%s is seen as a family's file, and is not one", n)
		}
	}
}

type families struct {
	// full are the families' names, lowercased letters and digits (qwen4exp,
	// kimik3), and stems their leading letters (qwen, kimi).
	full, stems []string
	// labels are the projectors', audio towers' and motion denoisers' labels
	// and classes the safetensors classes, both as the converter lists them.
	// A projector and a class name a family as surely as an architecture
	// does, which is why one name set serves every gate here.
	labels, classes []string
}

// familyNames reads the families' names from the converter's lists, the same
// lists for every gate in this package: every GGUF architecture the library
// states (convert.Architectures, a name's stem its first part's leading
// letters), every projector label (projectorLabels) and every safetensors
// class (convert.HFClasses).
func familyNames(t *testing.T) families {
	names, err := convert.Architectures()
	if err != nil {
		t.Fatal(err)
	}
	var f families
	seen := map[string]bool{}
	for _, n := range names {
		f.full = append(f.full, strings.Map(func(r rune) rune {
			if unicode.IsLetter(r) || unicode.IsDigit(r) {
				return unicode.ToLower(r)
			}
			return -1
		}, n))
		stem := strings.ToLower(strings.FieldsFunc(n, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })[0])
		if i := strings.IndexFunc(stem, unicode.IsDigit); i > 0 {
			stem = stem[:i]
		}
		if len(stem) >= 3 && !familyGeneric(stem) && !seen[stem] {
			seen[stem] = true
			f.stems = append(f.stems, stem)
		}
	}
	sort.Strings(f.stems)
	f.labels = projectorLabels()
	f.classes = convert.HFClasses()
	if len(f.full) < 40 {
		t.Fatalf("read %d architecture names: the gate read nothing", len(f.full))
	}
	if len(f.labels) < 15 {
		t.Fatalf("read %d projector labels: the gate read nothing", len(f.labels))
	}
	if len(f.classes) < 40 {
		t.Fatalf("read %d safetensors classes: the gate read nothing", len(f.classes))
	}
	return f
}

// holds is whether n spells one of names, letters and digits only: a name of
// four characters or fewer is too short to carry the claim ("mlp", "lfm2"),
// so only five and up are read.
func holds(n string, names []string) bool {
	for _, l := range names {
		if k := alnum(l); len(k) >= 5 && strings.Contains(alnum(n), k) {
			return true
		}
	}
	return false
}

// archConstant is whether name is spelled as an architecture constant was
// (ArchQwen4Exp): Arch, then a word.
func archConstant(name string) bool {
	return strings.HasPrefix(name, "Arch") && name != "ArchNone" && len(name) >= 6 && unicode.IsUpper(rune(name[4]))
}

// words splits an identifier into its lowercased words: at each upper-case
// letter that starts one and at underscores, a word's digits kept on it
// (Q4eHead is q4e, head; isGemma4 is is, gemma4).
func words(id string) []string {
	id = strings.ReplaceAll(strings.ReplaceAll(id, "LlamaCpp", "_"), "llamacpp", "_")
	var out []string
	cur := []rune{}
	rs := []rune(id)
	for i, r := range rs {
		if r == '_' {
			if len(cur) > 0 {
				out = append(out, strings.ToLower(string(cur)))
			}
			cur = cur[:0]
			continue
		}
		if unicode.IsUpper(r) && len(cur) > 0 {
			prevUpper := unicode.IsUpper(rs[i-1])
			nextLower := i+1 < len(rs) && unicode.IsLower(rs[i+1])
			if !prevUpper || nextLower {
				out = append(out, strings.ToLower(string(cur)))
				cur = cur[:0]
			}
		}
		cur = append(cur, r)
	}
	if len(cur) > 0 {
		out = append(out, strings.ToLower(string(cur)))
	}
	return out
}

// wordNamed is whether one word names a family: a short name or a stem
// alone or followed by digits (phi3, gemma4n), or a full name.
func (f families) wordNamed(w string) bool {
	for _, s := range familyShort() {
		if w == s {
			return true
		}
	}
	for _, s := range f.full {
		if len(s) >= 5 && w == s {
			return true
		}
	}
	for _, s := range f.stems {
		if w == s && !familyBare(s) || (strings.HasPrefix(w, s) && len(w) > len(s) && unicode.IsDigit(rune(w[len(s)]))) {
			return true
		}
	}
	return false
}

// identNamed is whether an identifier names a family by any of its words,
// holds a full name of five letters or more anywhere (Qwen3Next), or holds a
// projector's label or a safetensors class (internvlRows, idefics3Patches).
func (f families) identNamed(id string) bool {
	for _, w := range words(id) {
		if f.wordNamed(w) {
			return true
		}
	}
	low := strings.ToLower(strings.ReplaceAll(strings.ReplaceAll(id, "LlamaCpp", "_"), "llamacpp", "_"))
	for _, s := range f.full {
		if len(s) >= 6 && strings.Contains(low, s) {
			return true
		}
	}
	return holds(id, f.labels) || holds(id, f.classes)
}

// fileNamed is whether a file's name starts with a family's name, a
// projector's label or a class: k3run.go, gemma4.go, q4edev.go, internvl.go.
func (f families) fileNamed(name string) bool {
	base := strings.TrimSuffix(name, ".go")
	if strings.HasPrefix(base, "llamacpp") {
		return false
	}
	for _, s := range familyShort() {
		if strings.HasPrefix(base, s) {
			return true
		}
	}
	for _, s := range f.full {
		if len(s) >= 5 && strings.HasPrefix(base, s) {
			return true
		}
	}
	for _, names := range [][]string{f.labels, f.classes} {
		for _, s := range names {
			if k := alnum(s); len(k) >= 5 && strings.HasPrefix(alnum(base), k) {
				return true
			}
		}
	}
	for _, s := range f.stems {
		if strings.HasPrefix(base, s) && len(base) > len(s) && (unicode.IsDigit(rune(base[len(s)])) || base[len(s)] == '_') {
			return true
		}
		if base == s && !familyBare(s) {
			return true
		}
	}
	return false
}

// namedDecl is one declaration named for a family: where it is, what kind of
// declaration it is, its name, and the key a per-declaration count holds it
// under -- the function it is declared in (a method as Recv.Name), or the
// type a field belongs to, or its own name at file scope.
type namedDecl struct{ pos, what, name, key string }

// namedDecls is every declaration in a parsed file named for a family, a
// projector or a class (identNamed). It is the one half both family gates
// read: under familyDirs each finding is a violation (TestNoFamilyCode),
// and in the converter each is counted
// (TestConverterFamilyCodeOnlyShrinks), because the converter is where a
// family's facts are read and stated and the count may only fall.
func (f families) namedDecls(fset *token.FileSet, file *ast.File) []namedDecl {
	var out []namedDecl
	add := func(p token.Pos, what, name, key string) {
		if f.identNamed(name) {
			out = append(out, namedDecl{fset.Position(p).String(), what, name, key})
		}
	}
	// within walks one top-level declaration under the key it is declared
	// under, so a field of a struct and a variable of a function body are
	// counted where a reader would look for them.
	within := func(n ast.Node, key string) {
		ast.Inspect(n, func(n ast.Node) bool {
			switch x := n.(type) {
			case *ast.FuncDecl:
				add(x.Pos(), "a function", x.Name.Name, key)
			case *ast.TypeSpec:
				add(x.Pos(), "a type", x.Name.Name, key)
			case *ast.ValueSpec:
				for _, nm := range x.Names {
					add(nm.Pos(), "a value", nm.Name, key)
				}
			case *ast.Field:
				for _, nm := range x.Names {
					add(nm.Pos(), "a field", nm.Name, key)
				}
			}
			return true
		})
	}
	for _, d := range file.Decls {
		switch x := d.(type) {
		case *ast.FuncDecl:
			key := x.Name.Name
			if x.Recv != nil && len(x.Recv.List) == 1 {
				typ := x.Recv.List[0].Type
				if s, ok := typ.(*ast.StarExpr); ok {
					typ = s.X
				}
				if id, ok := typ.(*ast.Ident); ok {
					key = id.Name + "." + key
				}
			}
			within(x, key)
		case *ast.GenDecl:
			for _, s := range x.Specs {
				switch sp := s.(type) {
				case *ast.TypeSpec:
					add(sp.Pos(), "a type", sp.Name.Name, sp.Name.Name)
					if st, ok := sp.Type.(*ast.StructType); ok {
						for _, fl := range st.Fields.List {
							for _, nm := range fl.Names {
								add(nm.Pos(), "a field", nm.Name, sp.Name.Name+"."+nm.Name)
							}
							within(fl.Type, sp.Name.Name)
						}
						continue
					}
					within(sp.Type, sp.Name.Name)
				case *ast.ValueSpec:
					key := ""
					if len(sp.Names) > 0 {
						key = sp.Names[0].Name
					}
					for _, nm := range sp.Names {
						add(nm.Pos(), "a value", nm.Name, key)
					}
					for _, v := range sp.Values {
						within(v, key)
					}
					if sp.Type != nil {
						within(sp.Type, key)
					}
				}
			}
		}
	}
	return out
}

// familyLit is e's text when e is a string literal one of whose words
// names a family (wordNamed), the words split at anything not a letter or
// digit ("gemma3", "Qwen2-VL"), or when the literal IS a projector's label
// or a safetensors class ("internvl", "ErgoForCausalLM"). A label or a class
// is read whole and never as a substring: "a resample ratio past swr's 31
// bits" holds the letters of "resampler" and names no family.
func (f families) familyLit(e ast.Expr) (string, bool) {
	b, ok := e.(*ast.BasicLit)
	if !ok || b.Kind != token.STRING {
		return "", false
	}
	v, err := strconv.Unquote(b.Value)
	if err != nil {
		return "", false
	}
	for _, w := range strings.FieldsFunc(strings.ToLower(v), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) }) {
		if f.wordNamed(w) {
			return b.Value, true
		}
	}
	for _, names := range [][]string{f.labels, f.classes} {
		for _, s := range names {
			if k := alnum(s); len(k) >= 5 && alnum(v) == k {
				return b.Value, true
			}
		}
	}
	return "", false
}

// inSource is every declaration in src named for a family and every
// architecture constant it reads.
func (f families) inSource(rel string, src []byte) []string {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, rel, src, 0)
	if err != nil {
		return []string{rel + ": " + err.Error()}
	}
	var out []string
	at := func(p token.Pos) string { return fset.Position(p).String() }
	ast.Inspect(file, func(n ast.Node) bool {
		switch x := n.(type) {
		case *ast.ImportSpec:
			if x.Path.Value == `"github.com/jitllm/jitllm/convert"` {
				out = append(out, at(x.Pos())+": imports the converter: the architecture is its alone")
			}
		case *ast.SelectorExpr:
			if id, ok := x.X.(*ast.Ident); ok && id.Name == "convert" && (x.Sel.Name == "Arch" || archConstant(x.Sel.Name)) {
				out = append(out, at(x.Pos())+": reads "+x.Sel.Name+": the container states what the architecture means")
			}
		case *ast.CallExpr:
			if m, ok := x.Fun.(*ast.SelectorExpr); ok && m.Sel.Name != "String" && m.Sel.Name != "Valid" {
				if a, ok := m.X.(*ast.SelectorExpr); ok && a.Sel.Name == "Arch" {
					out = append(out, at(x.Pos())+": asks the architecture "+m.Sel.Name+": the container states what the architecture means")
				}
			}
			if m, ok := x.Fun.(*ast.SelectorExpr); ok {
				if p, ok := m.X.(*ast.Ident); ok && p.Name == "strings" {
					switch m.Sel.Name {
					case "Contains", "HasPrefix", "HasSuffix", "EqualFold":
						for _, a := range x.Args {
							if lit, ok := f.familyLit(a); ok {
								out = append(out, at(a.Pos())+": branches on a family's name, "+lit)
							}
						}
					}
				}
			}
		case *ast.BinaryExpr:
			if x.Op == token.EQL || x.Op == token.NEQ {
				for _, e := range []ast.Expr{x.X, x.Y} {
					if lit, ok := f.familyLit(e); ok {
						out = append(out, at(e.Pos())+": branches on a family's name, "+lit)
					}
				}
			}
		case *ast.CaseClause:
			for _, e := range x.List {
				if lit, ok := f.familyLit(e); ok {
					out = append(out, at(e.Pos())+": branches on a family's name, "+lit)
				}
			}
		}
		return true
	})
	for _, d := range f.namedDecls(fset, file) {
		out = append(out, d.pos+": "+d.what+" named for a family: "+d.name)
	}
	return out
}
