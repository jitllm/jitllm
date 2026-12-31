package convert

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/convert/gguf"
	"github.com/jitllm/jitllm/convert/meta"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// The external statement path: a model.json the library does not hold.
//
// hfArchFor reads one of three statements -- the caller's (WithModelJSON), the
// model directory's own model.json, the embedded library -- and until this
// gate only the third had ever run. The claim the first two carry is the
// project's: a model converts from a json definition, whether or not that
// definition ships here.
//
// The gate renames the class: the statement handed in names a class no
// library file lists, and the fixture's config.json names that same renamed
// class. So the library cannot answer for this directory, and a container
// written from it can only have come from the file handed in (RULE 10 -- the
// configuration under test was SELECTED, and the control below runs the same
// directory with no statement and demands a refusal). The container is then
// held byte for byte to what the library writes for the same weights: an
// external statement is not a second converter.

// gateClass is the renamed class: a name no library file lists, so a
// conversion naming it ran on a statement from outside the library.
const gateClass = "JitllmExternalStatementForCausalLM"

// suppliedStatements are the fixtures this gate converts twice, by the class
// each states. One is enough to prove the path; several cover a statement
// with a graph of its own, one that uses another file's graph, and one whose
// blocks are a mixture.
func suppliedStatements() []struct{ dir, class string } {
	return []struct{ dir, class string }{
		{"synth-smollm3", "SmolLM3ForCausalLM"},
		{"synth-olmo2", "Olmo2ForCausalLM"},
		{"synth-ernie45moe", "Ernie4_5_MoeForCausalLM"},
		{"synth-glm4moe", "Glm4MoeForCausalLM"},
	}
}

// renamedStatement is the library file that states class, with class renamed
// to gateClass wherever the file names it. It is the library's own statement
// for the fixture, so a container written from it must equal the library's;
// the rename is what makes the library unable to produce that container.
func renamedStatement(t *testing.T, class string) []byte {
	t.Helper()
	files, err := libraryFiles()
	if err != nil {
		t.Fatal(err)
	}
	var from *modelJSON
	for _, mj := range files {
		if slices.Contains(mj.Classes, class) {
			from = mj
		}
	}
	if from == nil {
		t.Fatalf("no library file states %s, so this fixture's class has moved: "+
			"pick one of %v", class, HFClasses())
	}
	b, err := modelLibraryFS.ReadFile(strings.TrimPrefix(from.name, "convert/"))
	if err != nil {
		t.Fatal(err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		t.Fatal(err)
	}
	var classes []string
	if err := json.Unmarshal(raw["classes"], &classes); err != nil {
		t.Fatal(err)
	}
	i := slices.Index(classes, class)
	if i < 0 {
		t.Fatalf("%s lists %v and not %s", from.name, classes, class)
	}
	classes[i] = gateClass
	if raw["classes"], err = json.Marshal(classes); err != nil {
		t.Fatal(err)
	}
	// describe is checked against the names the file states, so the line
	// moves with the name (parseModelJSON).
	if d, ok := raw["describe"]; ok {
		var m map[string]string
		if err := json.Unmarshal(d, &m); err != nil {
			t.Fatal(err)
		}
		if line, ok := m[class]; ok {
			delete(m, class)
			m[gateClass] = line
		}
		if raw["describe"], err = json.Marshal(m); err != nil {
			t.Fatal(err)
		}
	}
	out, err := json.Marshal(raw)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// mirrorDir is src with its config.json replaced by cfg and the files in
// extra written beside it. The weights are linked rather than copied, so a
// fixture of any size mirrors for the price of a directory entry.
func mirrorDir(t *testing.T, src string, cfg []byte, extra map[string][]byte) string {
	t.Helper()
	dst := t.TempDir()
	es, err := os.ReadDir(src)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range es {
		if e.IsDir() || e.Name() == "config.json" {
			continue
		}
		from, to := filepath.Join(src, e.Name()), filepath.Join(dst, e.Name())
		if os.Link(from, to) == nil {
			continue
		}
		copyFile(t, from, to)
	}
	if err := os.WriteFile(filepath.Join(dst, "config.json"), cfg, 0o644); err != nil {
		t.Fatal(err)
	}
	for n, b := range extra {
		if err := os.WriteFile(filepath.Join(dst, n), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dst
}

func copyFile(t *testing.T, from, to string) {
	t.Helper()
	in, err := os.Open(from)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	out, err := os.Create(to)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	if _, err := io.Copy(out, in); err != nil {
		t.Fatal(err)
	}
}

// renamedConfig is cfg with its architectures list naming gateClass in
// class's place: the fixture as a model of a class the library does not hold.
func renamedConfig(t *testing.T, cfg []byte, class string) []byte {
	t.Helper()
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(cfg, &raw); err != nil {
		t.Fatal(err)
	}
	var archs []string
	if err := json.Unmarshal(raw["architectures"], &archs); err != nil {
		t.Fatal(err)
	}
	i := slices.Index(archs, class)
	if i < 0 {
		t.Fatalf("config.json lists %v and not %s", archs, class)
	}
	archs[i] = gateClass
	var err error
	if raw["architectures"], err = json.Marshal(archs); err != nil {
		t.Fatal(err)
	}
	out, err := json.Marshal(raw)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// TestSuppliedModelJSONConvertsLikeTheLibrary converts one fixture three
// ways -- by the library, by a statement handed in (WithModelJSON) and by a
// statement in the model's own directory -- and demands one container.
func TestSuppliedModelJSONConvertsLikeTheLibrary(t *testing.T) {
	ran := 0
	for _, tc := range suppliedStatements() {
		t.Run(tc.dir, func(t *testing.T) {
			src := testmodels.Path(filepath.Join("hf", tc.dir))
			cfg, err := os.ReadFile(filepath.Join(src, "config.json"))
			if err != nil {
				testmodels.Missing(t, "MODEL MISSING: %v (scripts/c6gold.py %s writes it under "+
					"$JITLLM_MODELS/hf) -- this gate proved nothing", err, tc.dir)
			}
			ran++
			stmt := renamedStatement(t, tc.class)
			renamed := renamedConfig(t, cfg, tc.class)

			// The library's answer for these weights, the bytes every arm
			// below is held to.
			want := filepath.Join(t.TempDir(), "library.jlm")
			if _, err := FromSafetensors(src, want, jlm.Fingerprint{}); err != nil {
				t.Fatalf("the library refused %s, so this gate has no baseline: %v", tc.dir, err)
			}

			// The control: the same directory under the renamed class, with
			// no statement. The library does not list gateClass, so this must
			// be refused by name -- otherwise the two arms below could be
			// reading the library and this gate would prove nothing.
			only := mirrorDir(t, src, renamed, nil)
			_, err = FromSafetensors(only, filepath.Join(t.TempDir(), "control.jlm"), jlm.Fingerprint{})
			switch {
			case err == nil:
				t.Fatalf("%s converted as %s with no statement: the library knows that class, so "+
					"neither arm below proves a statement was read", tc.dir, gateClass)
			case !strings.Contains(err.Error(), gateClass):
				t.Errorf("refused %s without naming it: %v", gateClass, err)
			case !errors.Is(err, ErrUnstated):
				t.Errorf("refused %s and not as unstated: %v", gateClass, err)
			}

			// Arm one: the caller's file, outside the model directory.
			at := filepath.Join(t.TempDir(), "model.json")
			if err := os.WriteFile(at, stmt, 0o644); err != nil {
				t.Fatal(err)
			}
			caller := filepath.Join(t.TempDir(), "caller.jlm")
			if _, err := FromSafetensors(only, caller, jlm.Fingerprint{}, WithModelJSON(at)); err != nil {
				t.Fatalf("WithModelJSON(%s): %v", at, err)
			}
			sameBytes(t, "the caller's model.json", want, caller)

			// Arm two: the model directory's own.
			beside := mirrorDir(t, src, renamed, map[string][]byte{"model.json": stmt})
			dir := filepath.Join(t.TempDir(), "dir.jlm")
			if _, err := FromSafetensors(beside, dir, jlm.Fingerprint{}); err != nil {
				t.Fatalf("the directory's model.json: %v", err)
			}
			sameBytes(t, "the directory's model.json", want, dir)
		})
	}
	if ran == 0 {
		testmodels.Missing(t, "no fixture of %v in %s/hf (set JITLLM_MODELS to the model "+
			"directory) -- this gate proved nothing (RULE 11: fetch one, do not record the absence)",
			suppliedStatements(), testmodels.Dir())
	}
}

// TestSuppliedModelJSONRefusesAnotherClass: a statement is held to the
// config.json beside it. A file naming a class the model does not declare is
// refused naming both, rather than converting the weights by a statement
// written for another model.
func TestSuppliedModelJSONRefusesAnotherClass(t *testing.T) {
	ran := 0
	for _, tc := range suppliedStatements() {
		t.Run(tc.dir, func(t *testing.T) {
			src := testmodels.Path(filepath.Join("hf", tc.dir))
			if _, err := os.Stat(filepath.Join(src, "config.json")); err != nil {
				testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
			}
			ran++
			stmt := renamedStatement(t, tc.class)
			at := filepath.Join(t.TempDir(), "model.json")
			if err := os.WriteFile(at, stmt, 0o644); err != nil {
				t.Fatal(err)
			}
			// The statement names gateClass; the directory still declares its
			// own class, so the two disagree.
			for _, arm := range []struct {
				name string
				run  func(dst string) error
			}{
				{"the caller's", func(dst string) error {
					_, err := FromSafetensors(src, dst, jlm.Fingerprint{}, WithModelJSON(at))
					return err
				}},
				{"the directory's", func(dst string) error {
					d := mirrorDir(t, src, mustConfig(t, src), map[string][]byte{"model.json": stmt})
					_, err := FromSafetensors(d, dst, jlm.Fingerprint{})
					return err
				}},
			} {
				err := arm.run(filepath.Join(t.TempDir(), "out.jlm"))
				switch {
				case err == nil:
					t.Errorf("%s model.json states %s and %s declares %s, and it converted anyway",
						arm.name, gateClass, tc.dir, tc.class)
				case !strings.Contains(err.Error(), gateClass) || !strings.Contains(err.Error(), tc.class):
					t.Errorf("%s model.json: refused without naming both %s and %s: %v",
						arm.name, gateClass, tc.class, err)
				}
			}
		})
	}
	if ran == 0 {
		testmodels.Missing(t, "no fixture of %v in %s/hf -- this gate proved nothing",
			suppliedStatements(), testmodels.Dir())
	}
}

// gateArch is the renamed GGUF architecture: a general.architecture no
// library file names, so a file converting under it ran on a statement from
// outside the library.
const gateArch = "jitllm-external-statement"

// suppliedGGUFs are the GGUFs this gate converts twice, by the architecture
// each declares: a dense model, a mixture, and one whose graph the library
// states for several architectures at once.
//
// The list does not shrink. Against a dropped statement -- one lookup on the
// path left reading the library instead of the file handed in -- the three
// after the first went red and stories260K did not: llama's container
// statement moves little enough that reading the wrong one still produces
// the same container. A one-fixture gate here proves the tiers are wired,
// not that every lookup on the path uses them.
func suppliedGGUFs() []struct{ file, arch string } {
	return []struct{ file, arch string }{
		{"stories260K.gguf", "llama"},
		{"synth-olmo2.gguf", "olmo2"},
		{"synth-ernie45moe.gguf", "ernie4_5-moe"},
		{"synth-glm4moe.gguf", "glm4moe"},
	}
}

// renamedArchStatement is the library file that states the container of GGUF
// architecture arch, with arch renamed to gateArch everywhere the file names
// it: the same statement, for an architecture the library does not hold.
func renamedArchStatement(t *testing.T, arch string) []byte {
	t.Helper()
	_, by, err := ggufStates(arch)
	if err != nil {
		t.Fatal(err)
	}
	if by == "" {
		names, _ := Architectures()
		t.Fatalf("no library file states the container of %s: pick one of %v", arch, names)
	}
	b, err := modelLibraryFS.ReadFile(strings.TrimPrefix(by, "convert/"))
	if err != nil {
		t.Fatal(err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		t.Fatal(err)
	}
	var list []string
	if err := json.Unmarshal(raw["gguf"], &list); err != nil {
		t.Fatal(err)
	}
	i := slices.Index(list, arch)
	if i < 0 {
		t.Fatalf("%s states the container of %s and names %v", by, arch, list)
	}
	list[i] = gateArch
	if raw["gguf"], err = json.Marshal(list); err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{"container", "describe"} {
		if raw[k] == nil {
			continue
		}
		var m map[string]json.RawMessage
		if err := json.Unmarshal(raw[k], &m); err != nil {
			t.Fatal(err)
		}
		if v, ok := m[arch]; ok {
			delete(m, arch)
			m[gateArch] = v
		}
		if raw[k], err = json.Marshal(m); err != nil {
			t.Fatal(err)
		}
	}
	out, err := json.Marshal(raw)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// renamedArch is f under gateArch: general.architecture and every key the old
// name prefixes (meta.File.Key reads them through the architecture), the same
// tensors and the same mapping.
func renamedArch(f *meta.File) *meta.File {
	kv := make(map[string]meta.Value, len(f.KV))
	for k, v := range f.KV {
		if rest, cut := strings.CutPrefix(k, f.Arch()+"."); cut {
			kv[gateArch+"."+rest] = v
			continue
		}
		kv[k] = v
	}
	kv["general.architecture"] = meta.MakeString(gateArch)
	out := *f
	out.KV = kv
	out.Reindex()
	return &out
}

// TestSuppliedModelJSONConvertsAGGUF: the same three tiers on the GGUF side.
// A GGUF declaring an architecture the library does not name converts by the
// statement handed in (WithModelJSON) or by the one beside the file, and
// builds the source the library builds for the same file under its own name.
func TestSuppliedModelJSONConvertsAGGUF(t *testing.T) {
	ran := 0
	for _, tc := range suppliedGGUFs() {
		t.Run(tc.file, func(t *testing.T) {
			p := testmodels.Path(tc.file)
			f, err := gguf.Open(p)
			if err != nil {
				testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model "+
					"directory) -- this gate proved nothing", err)
			}
			defer f.Close()
			if f.Arch() != tc.arch {
				t.Fatalf("%s declares %q and this gate expects %q", tc.file, f.Arch(), tc.arch)
			}
			ran++
			want, err := buildGGUF(f, nil, p, "", options{})
			if err != nil {
				t.Fatalf("the library refused %s, so this gate has no baseline: %v", tc.file, err)
			}
			stmt := renamedArchStatement(t, tc.arch)
			renamed := renamedArch(f)

			// The control: the same file under the renamed architecture with
			// no statement. The library does not name gateArch, so it must be
			// refused -- otherwise the arms below could be reading the library.
			_, err = buildGGUF(renamed, nil, p, "", options{})
			switch {
			case err == nil:
				t.Fatalf("%s converted as %s with no statement, so neither arm below proves "+
					"a statement was read", tc.file, gateArch)
			case !strings.Contains(err.Error(), gateArch):
				t.Errorf("refused %s without naming it: %v", gateArch, err)
			case !errors.Is(err, ErrUnstated):
				t.Errorf("refused %s and not as unstated: %v", gateArch, err)
			}

			// Arm one: the caller's file.
			at := filepath.Join(t.TempDir(), "model.json")
			if err := os.WriteFile(at, stmt, 0o644); err != nil {
				t.Fatal(err)
			}
			got, err := buildGGUF(renamed, nil, p, "", options{modelJSON: at})
			if err != nil {
				t.Fatalf("WithModelJSON(%s): %v", at, err)
			}
			sameSource(t, "the caller's model.json", want, got)

			// Arm two: the file's own, named for it. The GGUF is linked into
			// a directory of its own, so nothing is written beside the model
			// on a shared disk.
			link := filepath.Join(t.TempDir(), tc.file)
			if err := os.Link(p, link); err != nil {
				copyFile(t, p, link)
			}
			if err := os.WriteFile(link+".model.json", stmt, 0o644); err != nil {
				t.Fatal(err)
			}
			beside, err := gguf.Open(link)
			if err != nil {
				t.Fatal(err)
			}
			defer beside.Close()
			got, err = buildGGUF(renamedArch(beside), nil, link, "", options{})
			if err != nil {
				t.Fatalf("the model.json beside the file: %v", err)
			}
			sameSource(t, "the model.json beside the file", want, got)

			// And a statement that does not name this file's architecture is
			// refused naming both, rather than read and quietly unused: the
			// same file against the model under its own name.
			_, err = buildGGUF(f, nil, p, "", options{modelJSON: at})
			switch {
			case err == nil:
				t.Errorf("a model.json stating %s converted a %s", gateArch, tc.arch)
			case !strings.Contains(err.Error(), gateArch) || !strings.Contains(err.Error(), tc.arch):
				t.Errorf("refused without naming both %s and %s: %v", gateArch, tc.arch, err)
			}
		})
	}
	if ran == 0 {
		testmodels.Missing(t, "none of %v in %s -- this gate proved nothing (RULE 11: fetch one, "+
			"do not record the absence)", suppliedGGUFs(), testmodels.Dir())
	}
}

// sameSource holds two conversions of one file to the same container source:
// every config field, the whole tokenizer, and every tensor's role, place,
// type and shape. The bytes are the same bytes -- both read the same file --
// so what an architecture's statement can move is exactly what is compared.
func sameSource(t *testing.T, what string, want, got *source) {
	t.Helper()
	if !reflect.DeepEqual(want.Config, got.Config) {
		a, b := reflect.ValueOf(*want.Config), reflect.ValueOf(*got.Config)
		for i := 0; i < a.NumField(); i++ {
			if !a.Type().Field(i).IsExported() {
				continue
			}
			if x, y := a.Field(i).Interface(), b.Field(i).Interface(); !reflect.DeepEqual(x, y) {
				t.Errorf("%s: Config.%s: the library %s, this %s", what, a.Type().Field(i).Name, brief(x), brief(y))
			}
		}
		if !t.Failed() {
			t.Errorf("%s: the configs differ in an unexported field", what)
		}
	}
	if !reflect.DeepEqual(want.Vocab, got.Vocab) {
		t.Errorf("%s: the tokenizer differs", what)
	}
	type key struct {
		role         jlm.Role
		block, index int32
	}
	type shape struct {
		owner owner
		typ   jlm.Type
		ndim  uint8
		dims  [4]uint64
		name  string
	}
	a := map[key]shape{}
	for i := range want.Tensors {
		e := &want.Tensors[i]
		a[key{e.Role, e.Block, e.Index}] = shape{ownerOf(e.Role), e.Type, e.NDim, e.Dims, e.Name}
	}
	same := 0
	for i := range got.Tensors {
		e := &got.Tensors[i]
		k := key{e.Role, e.Block, e.Index}
		s, ok := a[k]
		if !ok {
			t.Errorf("%s: has %v block %d index %d and the library does not", what, e.Role, e.Block, e.Index)
			continue
		}
		delete(a, k)
		if s != (shape{ownerOf(e.Role), e.Type, e.NDim, e.Dims, e.Name}) {
			t.Errorf("%s: %v block %d: the library %+v, this %+v", what, e.Role, e.Block, s,
				shape{ownerOf(e.Role), e.Type, e.NDim, e.Dims, e.Name})
			continue
		}
		same++
	}
	for k := range a {
		t.Errorf("%s: the library has %v block %d index %d and this does not", what, k.role, k.block, k.index)
	}
	if same == 0 {
		t.Fatalf("%s: no tensor compared -- this gate proved nothing", what)
	}
	if !t.Failed() {
		t.Logf("%s: every config field, the tokenizer and %d tensors identical to the library's", what, same)
	}
}

// brief prints a config field for a message. A block graph holds its stored
// form, so printing one whole turns a one-field difference into a screen of
// gob; the name of the field is what sends the reader to the statement.
func brief(v any) string {
	s := fmt.Sprintf("%v", v)
	if len(s) > 120 {
		return s[:120] + fmt.Sprintf("... (%d bytes)", len(s))
	}
	return s
}

func mustConfig(t *testing.T, dir string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// sameBytes holds two containers to the same bytes, naming the first offset
// that differs: a statement read from outside the library writes the library's
// container or it is a second converter.
func sameBytes(t *testing.T, what, want, got string) {
	t.Helper()
	a, err := os.ReadFile(want)
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(got)
	if err != nil {
		t.Fatal(err)
	}
	if len(a) != len(b) {
		t.Fatalf("%s wrote %d bytes and the library %d", what, len(b), len(a))
	}
	if bytes.Equal(a, b) {
		t.Logf("%s: %d bytes identical to the library's container", what, len(a))
		return
	}
	for i := range a {
		if a[i] != b[i] {
			lo := max(i-16, 0)
			hi := min(i+16, len(a))
			t.Fatalf("%s differs from the library's container at byte %d of %d:\n library %x\n     got %x",
				what, i, len(a), a[lo:hi], b[lo:hi])
		}
	}
}
