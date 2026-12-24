package convert

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/convert/safetensors"
	"github.com/jitllm/jitllm/format/jlm"
)

// towerTree is the subtree a vision checkpoint carries beside its text
// weights, under the prefix its publisher names it by: a tower block and the
// projector that joins it to the text model. A statement with no picture side
// states nothing for any of it.
func towerTree() map[string]*synthTensor {
	ts := map[string]*synthTensor{}
	add := func(name string, shape ...uint64) {
		n := 1
		for _, d := range shape {
			n *= int(d)
		}
		ts[name] = &synthTensor{safetensors.F32, shape, f32Bytes(n, uint32(len(name)*11+n))}
	}
	add("model.visual.patch_embed.proj.weight", 16, 3, 2, 2)
	add("model.visual.pos_embed.weight", 4, 16)
	add("model.visual.blocks.0.attn.qkv.weight", 48, 16)
	add("model.visual.blocks.0.attn.proj.weight", 16, 16)
	add("model.visual.blocks.0.norm1.weight", 16)
	add("model.visual.blocks.0.norm2.weight", 16)
	add("model.visual.blocks.0.mlp.linear_fc1.weight", 32, 16)
	add("model.visual.blocks.0.mlp.linear_fc2.weight", 16, 32)
	add("model.visual.merger.linear_fc1.weight", sNEmbd, 16)
	add("model.visual.merger.norm.weight", 16)
	return ts
}

// synthWithTower lays out the synth llama with a vision tower beside it: a
// conditional-generation release of the same text model.
func synthWithTower(t *testing.T) string {
	t.Helper()
	m := newSynth()
	for n, s := range towerTree() {
		m.tensors[n] = s
	}
	return m.write(t)
}

// libraryStatement is one library file's bytes, read from what the binary
// carries rather than from the tree beside it: these gates run as a shipped
// test binary too.
func libraryStatement(t *testing.T, file string) []byte {
	t.Helper()
	b, err := modelLibraryFS.ReadFile("models/" + file)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// statementWith writes the class's library statement with extra entries in
// its tensor table, and gives back the path to pass as WithModelJSON. The
// statement is data, so a gate over what a statement means states its own.
func statementWith(t *testing.T, file string, add map[string]any) string {
	t.Helper()
	b := libraryStatement(t, file)
	var mj map[string]any
	if err := json.Unmarshal(b, &mj); err != nil {
		t.Fatal(err)
	}
	ts, ok := mj["tensors"].(map[string]any)
	if !ok {
		t.Fatalf("%s states no tensor table", file)
	}
	for k, v := range add {
		ts[k] = v
	}
	out, err := json.Marshal(mj)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "model.json")
	if err := os.WriteFile(path, out, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// TestAnUnstatedSubtreeIsRefusedByName converts a checkpoint that carries a
// vision tower under model.visual. by a statement that states no picture side
// for it, and holds the conversion refused by name -- the prefix, what the
// statement lacks, the tensor that reached it, and ErrUnstated -- on both the
// conversion and the plan, which decides the same thing from the headers
// alone.
//
// Before this, such a subtree was named in ignore_prefix and every tensor
// under it was dropped with no message: a vision checkpoint converted to a
// text-only container and reported success, with one integer in
// convert -plan's output as the only trace.
func TestAnUnstatedSubtreeIsRefusedByName(t *testing.T) {
	dir := synthWithTower(t)
	mj := statementWith(t, "llama.json", map[string]any{
		"unstated_prefix": []any{map[string]any{"prefix": "model.visual.", "lacks": "picture side"}},
	})
	for _, c := range []struct {
		what string
		run  func() error
	}{
		{"converting", func() error {
			_, err := FromSafetensors(dir, filepath.Join(t.TempDir(), "out.jlm"), jlm.Fingerprint{Host: "test"}, WithModelJSON(mj))
			return err
		}},
		{"planning", func() error {
			_, err := PlanSafetensors(dir, WithModelJSON(mj))
			return err
		}},
	} {
		err := c.run()
		if err == nil {
			t.Errorf("VIOLATION: %s a vision checkpoint by a statement with no picture side succeeded: "+
				"a text-only container out of a model that sees", c.what)
			continue
		}
		if !errors.Is(err, ErrUnstated) {
			t.Errorf("VIOLATION: %s: the refusal does not read as a missing statement: %v", c.what, err)
		}
		if !errors.Is(err, ErrNotImplemented) {
			t.Errorf("VIOLATION: %s: a sweep cannot tell this from a conversion break: %v", c.what, err)
		}
		for _, want := range []string{"model.visual.", "picture side"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("VIOLATION: %s: the refusal does not name %q: %v", c.what, want, err)
			}
		}
		// The tensor that reached it, so the person reading the refusal knows
		// what in the checkpoint it is about.
		named := false
		for n := range towerTree() {
			named = named || strings.Contains(err.Error(), n)
		}
		if !named {
			t.Errorf("VIOLATION: %s: the refusal names no tensor of the subtree: %v", c.what, err)
		}
	}

	// The control: the same checkpoint without the tower converts, so the
	// refusal is the subtree and not the fixture.
	plain := newSynth().write(t)
	if _, err := FromSafetensors(plain, filepath.Join(t.TempDir(), "out.jlm"), jlm.Fingerprint{Host: "test"}); err != nil {
		t.Fatalf("the control is refused: %v", err)
	}

	// A caller that asks for the text model alone gets it, and that is the
	// only way past the refusal: the container comes out with the text
	// model's blocks and no run that reads a picture.
	dst := filepath.Join(t.TempDir(), "text.jlm")
	if _, err := FromSafetensors(dir, dst, jlm.Fingerprint{Host: "test"}, WithModelJSON(mj), WithTextOnly()); err != nil {
		t.Fatalf("WithTextOnly is refused: %v", err)
	}
	f, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	for _, r := range f.BlockRuns() {
		if r.Decodes() == jlm.ReadsPixels {
			t.Error("VIOLATION: the text-only conversion states a run that reads a picture")
		}
	}
	p, err := PlanSafetensors(dir, WithModelJSON(mj), WithTextOnly())
	if err != nil {
		t.Fatalf("WithTextOnly is refused by the plan: %v", err)
	}
	var left int
	for _, ig := range p.Ignored {
		if ig.Named == "model.visual." {
			left = ig.Count
		}
	}
	if want := len(towerTree()); left != want {
		t.Errorf("VIOLATION: the text-only plan leaves %d tensor(s) under model.visual. behind and reports %v",
			want, p.Ignored)
	}
}

// TestTheLibraryStatesNoTowerItDrops holds the two library files whose
// classes are conditional-generation releases -- a text model published
// beside a tower -- to refusing that tower's subtree rather than dropping it,
// while the subtrees they genuinely do not carry stay named and dropped. A
// file that moves a tower back under ignore_prefix fails here.
func TestTheLibraryStatesNoTowerItDrops(t *testing.T) {
	lib, err := modelLibrary()
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		class   string
		refused []string
		dropped []string
	}{
		{"Inkling2LoopForConditionalGeneration",
			[]string{"model.visual.patch_embed.proj.weight", "model.visual.blocks.0.attn.qkv.weight"},
			[]string{"mtp.embed_tokens.weight"}},
		{"KimiK3ForConditionalGeneration",
			[]string{"vision_tower.encoder.blocks.0.attn.proj.weight", "mm_projector.linear_1.weight"},
			nil},
	} {
		mj := lib[c.class]
		if mj == nil {
			t.Fatalf("no %s in the library", c.class)
		}
		a, err := mj.hfArch()
		if err != nil {
			t.Fatal(err)
		}
		for _, n := range c.refused {
			_, _, _, ignored, err := a.identify(n, nil)
			if err == nil || ignored {
				t.Errorf("VIOLATION: %s: %s is dropped (ignored %v) and its class states no picture side: "+
					"the container comes out text-only from a checkpoint that sees", c.class, n, ignored)
				continue
			}
			if !errors.Is(err, ErrUnstated) {
				t.Errorf("VIOLATION: %s: %s is refused and not as a missing statement: %v", c.class, n, err)
			}
			if !strings.Contains(err.Error(), "convert/models") {
				t.Errorf("VIOLATION: %s: %s's refusal does not name where the statement goes: %v", c.class, n, err)
			}
		}
		for _, n := range c.dropped {
			if _, _, _, ignored, err := a.identify(n, nil); err != nil || !ignored {
				t.Errorf("%s: %s is not dropped (%v): a subtree the file states it does not carry is "+
					"named and not carried", c.class, n, err)
			}
		}
	}
}

// TestAMisspelledProjectorIsRefusedByName holds a statement naming a
// projector no entry states to a refusal by name, listing what is stated --
// a misspelling is one keystroke from a tower that converts, and before this
// it came out as no tower at all.
func TestAMisspelledProjectorIsRefusedByName(t *testing.T) {
	stated := func(err error, what, name string) {
		t.Helper()
		if err == nil {
			t.Errorf("VIOLATION: %s names the projector %q, which no entry states, and is not refused", what, name)
			return
		}
		if !errors.Is(err, ErrUnstated) {
			t.Errorf("VIOLATION: %s: the refusal does not read as a missing statement: %v", what, err)
		}
		for _, want := range []string{name, "qwen3vl_merger", "convert/projectors.json"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("VIOLATION: %s: the refusal does not name %q: %v", what, want, err)
			}
		}
	}

	const bad = "qwen3vl_mergr"
	_, err := projectorFor(Projector{Name: bad}, nil)
	stated(err, "the library lookup", bad)

	// The statement's own picture side, as a file states it: the refusal
	// names the file, where the statement goes.
	names, err := readTensorNames()
	if err != nil {
		t.Fatal(err)
	}
	var mj map[string]any
	if err := json.Unmarshal(libraryStatement(t, "qwen3_5.json"), &mj); err != nil {
		t.Fatal(err)
	}
	ps, ok := mj["pictures"].(map[string]any)
	if !ok {
		t.Fatal("qwen3_5.json states no picture side")
	}
	ps["projector"] = bad
	out, err := json.Marshal(mj)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "model.json")
	if err := os.WriteFile(path, out, 0o644); err != nil {
		t.Fatal(err)
	}
	// A conversion by that statement is refused where the file is read,
	// before a tensor: the person holding it is told which file and which
	// name.
	_, err = FromSafetensors(newSynth().write(t), filepath.Join(t.TempDir(), "out.jlm"),
		jlm.Fingerprint{Host: "test"}, WithModelJSON(path))
	stated(err, fmt.Sprintf("a conversion by %s", path), bad)
	if err != nil && !strings.Contains(err.Error(), path) {
		t.Errorf("VIOLATION: the refusal does not name the statement that misspelled it: %v", err)
	}

	// The control: the name the file ships parses and states a tower.
	ps["projector"] = "qwen3vl_merger"
	out, err = json.Marshal(mj)
	if err != nil {
		t.Fatal(err)
	}
	good, err := parseModelJSON(out, path, names)
	if err != nil {
		t.Fatalf("the control is refused: %v", err)
	}
	if _, err := good.hfArch(); err != nil {
		t.Fatalf("the control is refused: %v", err)
	}
}
