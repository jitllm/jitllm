package srcgate

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"
	"unicode"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestTheContainerNamesNoFamily holds the container's boundary: format/jlm
// carries no trace of a family, an architecture, a class, a projector or a
// model in CODE. The converter reads what a family's reference does and
// writes it into the container as data (RULE 7); a container is then a graph
// and its numbers, and a reader of it never learns which family wrote it.
//
// It reads every production source under format/jlm and reports:
//
//   - an architecture declared: a type, constant, function or field called
//     Arch, Arch... or ...ArchName (declaresArch).
//   - an identifier -- a type, function, value or field -- named for a
//     family, a class or a projector (inContainer).
//   - a string literal that is one of those names: a projector's label, a
//     safetensors class, or a word naming an architecture. A switch case on
//     a name is a string literal and is seen as one.
//
// The names come from the converter's own lists at run time, never a copy
// here: convert.Architectures (with their stems), convert.HFClasses,
// convert.Projectors, convert.AudioProjectors and convert.MotionDenoisers.
//
// COMMENTS ARE OUT OF SCOPE, deliberately and by the user's decision of
// 2026-12-16 ("don't care about comments"): a field's comment names the
// family whose reference the field came from, which is how a reader learns
// why the field exists. Do not widen this gate to comments.
//
// The one name-shaped thing that stays is not a name: a container written
// before v31 carries its old architecture as an OPAQUE NUMBER, which the
// migration hands the converter's check (jlm.Stating, convert.LegacyStated).
// AGENTS.md states those numbers must not move, because a pre-v31
// container's code is read by number. A number is not a name and this gate
// does not look at one.
//
// This gate is the whole of the container's half of RULE 7's "the
// architecture is the converter's alone". TestNoFamilyCode is the other
// half, over the trees that RUN a model (familyDirs), and the two do not
// overlap: format/jlm's half used to sit inside that gate and saw only an
// exact projector label among literals, which is how the layer kinds'
// "mamba1" label survived it.
func TestTheContainerNamesNoFamily(t *testing.T) {
	testmodels.SourceTree(t)
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	fam := familyNames(t)
	if len(fam.full) < 40 {
		t.Fatalf("read %d architecture names: the gate read nothing", len(fam.full))
	}
	labels := projectorLabels()
	if len(labels) < 15 {
		t.Fatalf("read %d projector labels: the gate read nothing", len(labels))
	}
	classes := convert.HFClasses()
	if len(classes) < 40 {
		t.Fatalf("read %d safetensors classes: the gate read nothing", len(classes))
	}
	read := 0
	err = filepath.Walk(filepath.Join(root, "format", "jlm"), func(p string, fi os.FileInfo, err error) error {
		if err != nil {
			return err
		}
		if fi.IsDir() && (fi.Name() == "testdata" || strings.HasPrefix(fi.Name(), ".")) {
			return filepath.SkipDir
		}
		if fi.IsDir() || !strings.HasSuffix(p, ".go") || strings.HasSuffix(p, "_test.go") {
			return nil
		}
		src, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(root, p)
		rel = filepath.ToSlash(rel)
		read++
		for _, b := range declaresArch(rel, src) {
			t.Errorf("%s", b)
		}
		for _, b := range fam.inContainer(rel, src, labels, classes) {
			t.Errorf("%s", b)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if read < 20 {
		t.Fatalf("read %d files in format/jlm: the gate read nothing", read)
	}

	jviol := `package jlm

type Arch uint16

const ArchHunyuanVL Arch = 1

func viewArchName(a Arch) (string, bool) { return "hunyuan_vl", a == 1 }

type Config struct{ Arch uint16 }
`
	if bad := declaresArch("format/jlm/viol.go", []byte(jviol)); len(bad) != 4 {
		t.Errorf("an architecture declared in format/jlm gave %v, want 4 findings (a type, a constant, a table, a field)", bad)
	}
	pviol := `package jlm

const ProjQwen3VL Projector = 48

const ProjPaddleOCR = 52

type Config struct{ KimiK3 uint32 }

func projName(p uint16) string {
	switch p {
	case 52:
		return "paddleocr"
	}
	return "qwen3vl_merger"
}
`
	if bad := fam.inContainer("format/jlm/viol.go", []byte(pviol), labels, classes); len(bad) != 5 {
		t.Errorf("a projector table in format/jlm gave %v, want 5 findings (two constants, a field, two labels)", bad)
	}
	// The violation this gate was written for: a family's name as the label
	// of a structural kind, a class in a literal, and a switch case on one.
	nviol := `package jlm

func kindName(k uint8) string {
	switch k {
	case 11:
		return "mamba1"
	}
	return "full"
}

func classOf(s string) int {
	switch s {
	case "LlamaForCausalLM":
		return 1
	}
	return 0
}
`
	if bad := fam.inContainer("format/jlm/viol.go", []byte(nviol), labels, classes); len(bad) != 2 {
		t.Errorf("a family's name as a label and a class in a switch case gave %v, want 2 findings", bad)
	}
}

// declaresArch is every declaration in format/jlm source that names an
// architecture: a type, constant, function or field called Arch, Arch... or
// ...ArchName.
func declaresArch(rel string, src []byte) []string {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, rel, src, 0)
	if err != nil {
		return []string{rel + ": " + err.Error()}
	}
	named := func(n string) bool {
		return n == "Arch" || strings.HasSuffix(n, "ArchName") ||
			strings.HasPrefix(n, "Arch") && len(n) > 4 && unicode.IsUpper(rune(n[4]))
	}
	var out []string
	at := func(p token.Pos, what, n string) {
		out = append(out, fset.Position(p).String()+": "+what+" "+n+": the architecture is the converter's alone")
	}
	ast.Inspect(file, func(n ast.Node) bool {
		switch x := n.(type) {
		case *ast.FuncDecl:
			if named(x.Name.Name) {
				at(x.Pos(), "a function", x.Name.Name)
			}
		case *ast.TypeSpec:
			if named(x.Name.Name) {
				at(x.Pos(), "a type", x.Name.Name)
			}
		case *ast.ValueSpec:
			for _, nm := range x.Names {
				if named(nm.Name) {
					at(nm.Pos(), "a value", nm.Name)
				}
			}
		case *ast.Field:
			for _, nm := range x.Names {
				if named(nm.Name) {
					at(nm.Pos(), "a field", nm.Name)
				}
			}
		}
		return true
	})
	return out
}

// projectorLabels are the labels the converter writes for a tower's
// projectors, its audio towers and its motion denoisers: their names in
// convert/projectors.json.
func projectorLabels() []string {
	return slices.Concat(convert.Projectors(), convert.AudioProjectors(), convert.MotionDenoisers())
}

// alnum is s's letters and digits, lowercased.
func alnum(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			return unicode.ToLower(r)
		}
		return -1
	}, s)
}

// inContainer is every declaration in format/jlm source named for a family,
// a projector or a class, and every string literal that is one of those
// names: the container carries each as data (convert.Projector, the graph it
// states), never as a constant, a table or a label.
func (f families) inContainer(rel string, src []byte, labels, classes []string) []string {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, rel, src, 0)
	if err != nil {
		return []string{rel + ": " + err.Error()}
	}
	holds := func(n string, names []string) bool {
		for _, l := range names {
			if k := alnum(l); len(k) >= 5 && strings.Contains(alnum(n), k) {
				return true
			}
		}
		return false
	}
	named := func(n string) bool { return f.identNamed(n) || holds(n, labels) || holds(n, classes) }
	var out []string
	at := func(p token.Pos, what, n string) {
		out = append(out, fset.Position(p).String()+": "+what+" "+n+": the container holds no family")
	}
	ast.Inspect(file, func(n ast.Node) bool {
		switch x := n.(type) {
		case *ast.FuncDecl:
			if named(x.Name.Name) {
				at(x.Pos(), "a function", x.Name.Name)
			}
		case *ast.TypeSpec:
			if named(x.Name.Name) {
				at(x.Pos(), "a type", x.Name.Name)
			}
		case *ast.ValueSpec:
			for _, nm := range x.Names {
				if named(nm.Name) {
					at(nm.Pos(), "a value", nm.Name)
				}
			}
		case *ast.Field:
			for _, nm := range x.Names {
				if named(nm.Name) {
					at(nm.Pos(), "a field", nm.Name)
				}
			}
		case *ast.BasicLit:
			if x.Kind != token.STRING {
				break
			}
			v, err := strconv.Unquote(x.Value)
			if err != nil {
				break
			}
			switch {
			case slices.Contains(labels, v):
				at(x.Pos(), "a projector's label", x.Value)
			case holds(v, classes):
				at(x.Pos(), "a class's name", x.Value)
			default:
				if _, ok := f.familyLit(x); ok {
					at(x.Pos(), "a family's name", x.Value)
				}
			}
		}
		return true
	})
	sort.Strings(out)
	return out
}
