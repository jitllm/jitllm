package srcgate

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// groupingWords are the words that once set the blocks a picture's, a
// clip's or a denoiser's rows cross apart from the rest. An underscore
// beside "tower" is a name the reference's own files spell (vision_tower),
// which is not ours to rename.
func groupingWords() *regexp.Regexp {
	return regexp.MustCompile(`(?i)_?tower_?|\bvision\b|picture blocks?|second inventory|` +
		`stated runs?|runs? of blocks|run's blocks|runs' blocks|\b(picture|clip|audio|pixel) run\b`)
}

// converterPaths are the converter's files named from outside it
// (convert/towertensors.json), which are the converter's to name.
func converterPaths() *regexp.Regexp { return regexp.MustCompile(`convert/[\w./-]+`) }

// visionSegment reports whether the "vision" at line[lo:hi] is a segment of
// a name the input files spell: a GGUF key (clip.vision.*), a model's name
// (Phi-4-reasoning-vision-15B) or a reference's attribute (vision_config).
func visionSegment(line string, lo, hi int) bool {
	return lo > 0 && strings.ContainsRune(".-_", rune(line[lo-1])) || hi < len(line) && strings.ContainsRune("._", rune(line[hi]))
}

// compatKey reports whether name is a compatibility endpoint's file, or the
// test that reads one, where "vision" is the key that endpoint's clients read.
func compatKey(name string) bool {
	return strings.HasPrefix(name, "server/compat_") || name == "server/llamapicture_test.go"
}

// genericRuns are the runs that group no blocks: the keys a row reads, the
// rows a prompt carries, the blocks one device holds in a placement.
func genericRuns() *regexp.Regexp {
	return regexp.MustCompile(`(?i)key runs?|runs? of rows|placement runs?`)
}

// groupingNames are the identifiers the block grouping was declared under.
func groupingNames() *regexp.Regexp {
	return regexp.MustCompile(`^(BlockRuns?|blockRuns?|RunOf|runOf|RunAt|runAt|InRun|inRun|RunGraphs|runGraphs|` +
		`RunBase|runBase|RunsDense|runsDense|StatedRuns?|statedRuns?|HasStatedRun|TextSpace|textSpace|NRunBlocks|RunBlock|runBlock)$`)
}

// groupingFieldDirs are the packages that held a block's run as a number,
// where a field named Run or Runs of an integer type is that number again.
func groupingFieldDirs() []string { return []string{"model/", "nn/", "format/", "engine/", "sched/"} }

// versionLog is a line of the container's version history in
// format/jlm/format.go, which describes the formats it names as they were.
func versionLog(name, line string) bool {
	return name == "format/jlm/format.go" && strings.HasPrefix(line, "//\t")
}

// wordHits is every line of src naming a grouping word, as file:line: word.
func wordHits(name, src string) []string {
	var hits []string
	w, g, c := groupingWords(), genericRuns(), converterPaths()
	for i, line := range strings.Split(src, "\n") {
		if versionLog(name, line) {
			continue
		}
		line = c.ReplaceAllString(g.ReplaceAllString(line, ""), "")
		if compatKey(name) {
			line = strings.ReplaceAll(line, `"vision"`, "")
		}
		for _, at := range w.FindAllStringIndex(line, -1) {
			m := line[at[0]:at[1]]
			lm := strings.ToLower(m)
			if strings.Contains(lm, "tower") && (strings.HasPrefix(lm, "_") || strings.HasSuffix(lm, "_")) {
				continue
			}
			if lm == "vision" && visionSegment(line, at[0], at[1]) {
				continue
			}
			hits = append(hits, name+":"+strconv.Itoa(i+1)+": "+m)
			break
		}
	}
	return hits
}

// nameHits is every identifier src declares under a grouping name or with
// vision in its name (visionModel, HasVision; not revision or division), and
// in groupingFieldDirs every integer field named Run or Runs.
func nameHits(t *testing.T, name, src string) []string {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, name, src, parser.SkipObjectResolution)
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	groupingName, vision := groupingNames(), regexp.MustCompile(`^vision|Vision`)
	names := func(s string) bool { return groupingName.MatchString(s) || vision.MatchString(s) }
	fields := false
	for _, d := range groupingFieldDirs() {
		fields = fields || strings.HasPrefix(name, d)
	}
	var hits []string
	hit := func(id *ast.Ident, what string) {
		hits = append(hits, fset.Position(id.Pos()).String()+": "+what+" "+id.Name)
	}
	ast.Inspect(f, func(n ast.Node) bool {
		switch x := n.(type) {
		case *ast.FuncDecl:
			if names(x.Name.Name) {
				hit(x.Name, "func")
			}
		case *ast.TypeSpec:
			if names(x.Name.Name) {
				hit(x.Name, "type")
			}
		case *ast.ValueSpec:
			for _, id := range x.Names {
				if names(id.Name) {
					hit(id, "name")
				}
			}
		case *ast.AssignStmt:
			if x.Tok == token.DEFINE {
				for _, l := range x.Lhs {
					if id, ok := l.(*ast.Ident); ok && names(id.Name) {
						hit(id, "name")
					}
				}
			}
		case *ast.StructType:
			for _, fl := range x.Fields.List {
				ty, _ := fl.Type.(*ast.Ident)
				integer := ty != nil && strings.Contains(" int int16 int32 uint8 uint16 uint32 ", " "+ty.Name+" ")
				for _, id := range fl.Names {
					if names(id.Name) || fields && integer && (id.Name == "Run" || id.Name == "Runs") {
						hit(id, "field")
					}
				}
			}
		}
		return true
	})
	return hits
}

// groupingScanned reports whether the gate reads the tracked file f.
func groupingScanned(f string) bool {
	switch filepath.Ext(f) {
	case ".go", ".md", ".txt", ".proto", ".json", ".ts":
	default:
		return false
	}
	for _, p := range []string{"convert/", "internal/srcgate/", "scripts/", "website/"} {
		if strings.HasPrefix(f, p) {
			return false
		}
	}
	return f != "AGENTS.md" && !strings.Contains(f, "/gen/") && !strings.Contains(f, "testdata/") && !strings.Contains(f, "node_modules/")
}

// TestNoGroupingWordPastTheConverter: the blocks a picture's rows cross are
// blocks of the one block space, told apart by what each states (NonCausal,
// the block its rows enter by), and the programs outside them by their names
// (input, rows, readout, tap). Past convert/, which reads the mmproj files,
// no file groups blocks by what reads them: no Go file, doc, proto, JSON or
// TypeScript file's name or text says tower or vision, a picture block,
// second inventory or a run of blocks (a key run, a run of rows and a
// placement run are not that), and no Go identifier is declared under a
// grouping name, with vision in its name, or as an integer field Run or Runs
// where the blocks' run once lived. What the input files spell stays: a
// reference's name beside an underscore (vision_tower, vision_config), a GGUF
// key's or a model's name segment (clip.vision.*, Phi-4-reasoning-vision), a
// converter file named by its path (convert/towertensors.json), and the
// compatibility endpoints' "vision" key (server/compat_*.go). scripts/ drives
// the references, website/ is its own tree, and AGENTS.md waits on its own
// review. Each word and each kind of name is planted as a violation first.
// This package's own fixtures plant the words and are not read; generated
// code is not ours.
func TestNoGroupingWordPastTheConverter(t *testing.T) {
	const spelled = "\n// a vision_tower key, a key run, a run of rows, a placement run, clip.vision.projector_type," +
		"\n// Phi-4-reasoning-vision-15B, the \"vision.\" segment, convert/towertensors.json, a revision, a division\n"
	for _, plant := range []string{"func openTower() {}", "// a vision block", "// every vision page", "// the picture blocks",
		"// the second inventory", "// a stated run", "// a run of blocks", "// the run's blocks", "// the picture run",
		"// a Vision model", "// the vision-language half", "// a tower", `caps = append(caps, "vision")`} {
		if got := wordHits("planted.go", plant+spelled); len(got) != 1 {
			t.Fatalf("%q beside a reference's key, the input files' names and the generic runs reads as %v: the gate cannot tell", plant, got)
		}
	}
	if got := wordHits("server/compat_planted.go", `m := map[string]any{"vision": true}`+spelled); len(got) != 0 {
		t.Fatalf("a compatibility endpoint's key reads as %v", got)
	}
	for _, plant := range []string{"type BlockRun struct{}", "func runOf() {}", "func f() { runAt := 0; _ = runAt }",
		"var InRun bool", "func TestAVisionModel() {}", "const visionModel = 0", "type T struct{ HasVision bool }", "type T struct{ TextSpace int }", "type T struct{ Run int32 }", "type T struct{ Runs uint32 }"} {
		src := "package p\n" + plant + "\nfunc (T) Run() {}\ntype U struct{ Runs []int; Run bool; Revision, Division int }\n"
		if !strings.Contains(plant, "T struct") {
			src += "type T struct{}\n"
		}
		if got := nameHits(t, "model/planted.go", src); len(got) != 1 {
			t.Fatalf("%q beside a method Run and non-integer fields reads as %v: the gate cannot tell", plant, got)
		}
	}
	testmodels.SourceTree(t)
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	var hits []string
	for _, f := range trackedFiles(t, root) {
		if !groupingScanned(f) {
			continue
		}
		if base := filepath.Base(f); len(wordHits(f, strings.ReplaceAll(base, "_", " "))) != 0 {
			hits = append(hits, f+": the file's name")
		}
		b, err := os.ReadFile(filepath.Join(root, f))
		if err != nil {
			t.Fatal(err)
		}
		hits = append(hits, wordHits(f, string(b))...)
		if strings.HasSuffix(f, ".go") {
			hits = append(hits, nameHits(t, f, string(b))...)
		}
	}
	if len(hits) != 0 {
		t.Fatalf("%d places past the converter group blocks:\n%s", len(hits), strings.Join(hits, "\n"))
	}
}
