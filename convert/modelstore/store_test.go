package modelstore

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/localserver"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// storeLayer is one layer of a synthetic store: its kind and its bytes, or
// the file holding them.
type storeLayer struct {
	kind, text, file string
}

// synthStore writes a store holding name with layers, under a registry host
// and media types of a made-up vendor: the reader keys on neither.
func synthStore(t *testing.T, dir, name string, layers ...storeLayer) {
	t.Helper()
	r, err := ParseRef(name)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "blobs"), 0o755); err != nil {
		t.Fatal(err)
	}
	var mf struct {
		SchemaVersion int     `json:"schemaVersion"`
		Layers        []Layer `json:"layers"`
	}
	mf.SchemaVersion = 2
	for _, l := range layers {
		b := []byte(l.text)
		if l.file != "" {
			if b, err = os.ReadFile(l.file); err != nil {
				t.Fatal(err)
			}
		}
		sum := sha256.Sum256(b)
		hx := hex.EncodeToString(sum[:])
		if err := os.WriteFile(filepath.Join(dir, "blobs", "sha256-"+hx), b, 0o644); err != nil {
			t.Fatal(err)
		}
		mf.Layers = append(mf.Layers, Layer{MediaType: "application/vnd.example.image." + l.kind, Digest: "sha256:" + hx, Size: int64(len(b))})
	}
	p := filepath.Join(dir, "manifests", "registry.example", r.Namespace, r.Model, r.Tag)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(mf)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

func tinyGGUF(t *testing.T) string {
	t.Helper()
	src := testmodels.Path("stories260K.gguf")
	if _, err := os.Stat(src); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
	}
	return src
}

func importOnce(t *testing.T, store, name, models string) *Result {
	t.Helper()
	res, err := Import([]string{store}, name, models, jlm.Fingerprint{Host: "test"}, &sync.Mutex{})
	if err != nil {
		t.Fatal(err)
	}
	return res
}

// TestImportConvertsOnce: a tag is converted into the models folder under
// its name, a second import of the same layers converts nothing and leaves
// the container as it was, and a tag whose layers changed converts again.
func TestImportConvertsOnce(t *testing.T) {
	src := tinyGGUF(t)
	store, models := t.TempDir(), t.TempDir()
	synthStore(t, store, "tiny:q8", storeLayer{kind: "model", file: src})
	res := importOnce(t, store, "tiny:q8", models)
	if !res.Converted || filepath.Base(res.Path) != "tiny_q8.jlm" {
		t.Fatalf("first import: %+v", res)
	}
	fi, err := os.Stat(res.Path)
	if err != nil {
		t.Fatal(err)
	}
	if p, _, err := localserver.Find([]string{models}, "tiny:q8"); err != nil || p != res.Path {
		t.Errorf("tiny:q8 finds %q (%v), want %s", p, err, res.Path)
	}
	time.Sleep(10 * time.Millisecond)
	again := importOnce(t, store, "tiny:q8", models)
	if again.Converted {
		t.Errorf("the second import converted again")
	}
	if fi2, err := os.Stat(res.Path); err != nil || !fi2.ModTime().Equal(fi.ModTime()) {
		t.Errorf("the second import rewrote %s", res.Path)
	}
	synthStore(t, store, "tiny:q8", storeLayer{kind: "model", file: src}, storeLayer{kind: "params", text: `{"temperature":0.5}`})
	if changed := importOnce(t, store, "tiny:q8", models); !changed.Converted {
		t.Errorf("a tag whose layers changed was not converted again")
	}
	if p, err := Imported(models, "tiny:q8"); err != nil || p != res.Path {
		t.Errorf("Imported(tiny:q8) = %q (%v)", p, err)
	}
	if err := os.WriteFile(filepath.Join(models, "other_latest.jlm"), []byte("not ours"), 0o644); err != nil {
		t.Fatal(err)
	}
	synthStore(t, store, "other", storeLayer{kind: "model", file: src})
	if _, err := Import([]string{store}, "other", models, jlm.Fingerprint{Host: "test"}, &sync.Mutex{}); err == nil ||
		!strings.Contains(err.Error(), "no import of other:latest wrote it") {
		t.Errorf("a file no import wrote was not refused: %v", err)
	}
}

// TestParamsLandInTheContainer: the params layer's draw is the container's
// stated draw, a stop piece that is one token is a stop id, and what the
// container has no place for -- a stop of several tokens, num_ctx, the
// store's Go template and system prompt -- is named as not carried.
func TestParamsLandInTheContainer(t *testing.T) {
	src := tinyGGUF(t)
	store, models := t.TempDir(), t.TempDir()
	synthStore(t, store, "tiny:plain", storeLayer{kind: "model", file: src})
	f, err := jlm.Open(importOnce(t, store, "tiny:plain", models).Path)
	if err != nil {
		t.Fatal(err)
	}
	v := f.Vocab()
	piece := ""
	for id := 200; id < len(v.Tokens); id++ {
		if int32(id) != v.EOS && !slices.Contains(v.Stop, int32(id)) && slices.Index(v.Tokens, v.Tokens[id]) == id {
			piece = v.Tokens[id]
			break
		}
	}
	f.Close()
	if piece == "" {
		t.Fatal("no stop piece to state")
	}
	params, _ := json.Marshal(map[string]any{"temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.05,
		"repeat_penalty": 1.1, "num_ctx": 4096, "stop": []string{piece, "no such token anywhere"}})
	synthStore(t, store, "tiny:chat", storeLayer{kind: "model", file: src}, storeLayer{kind: "params", text: string(params)},
		storeLayer{kind: "template", text: "{{ .Prompt }}"}, storeLayer{kind: "system", text: "Be brief."},
		storeLayer{kind: "license", text: "MIT"})
	res := importOnce(t, store, "tiny:chat", models)
	f, err = jlm.Open(res.Path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	g := f.Config().Generation
	want := jlm.Generation{DoSample: true, Temperature: 0.6, TopK: 20, TopP: 0.95, MinP: 0.05, TypicalP: 1, RepetitionPenalty: 1.1}
	if g == nil || *g != want {
		t.Errorf("the container states the draw %+v, want %+v", g, want)
	}
	if id := int32(slices.Index(f.Vocab().Tokens, piece)); !slices.Contains(f.Vocab().Stop, id) {
		t.Errorf("stop %q (id %d) is not in the container's stop ids %v", piece, id, f.Vocab().Stop)
	}
	notes := strings.Join(res.Notes, "\n")
	for _, want := range []string{"num_ctx", `"no such token anywhere"`, "Go template", "system prompt", "license"} {
		if !strings.Contains(notes, want) {
			t.Errorf("the notes do not name %s:\n%s", want, notes)
		}
	}
	t.Logf("notes:\n%s", notes)
}

// TestAMissingBlobNamesItsDigest: a manifest whose blob is gone is refused
// naming the layer's digest, and nothing is written.
func TestAMissingBlobNamesItsDigest(t *testing.T) {
	src := tinyGGUF(t)
	store, models := t.TempDir(), t.TempDir()
	synthStore(t, store, "tiny", storeLayer{kind: "model", file: src}, storeLayer{kind: "params", text: `{"temperature":0}`})
	m, err := Find([]string{store}, "tiny")
	if err != nil {
		t.Fatal(err)
	}
	if m.Ref.Host != "registry.example" || m.Ref.Tag != "latest" {
		t.Errorf("Find: %+v", m.Ref)
	}
	var digest string
	for _, l := range m.Layers {
		if l.Kind() == "model" {
			digest = l.Digest
			p, err := m.Blob(l)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.Remove(p); err != nil {
				t.Fatal(err)
			}
		}
	}
	_, err = Import([]string{store}, "tiny", models, jlm.Fingerprint{Host: "test"}, &sync.Mutex{})
	if err == nil || !strings.Contains(err.Error(), digest) {
		t.Fatalf("a missing blob: %v, want an error naming %s", err, digest)
	}
	t.Log(err)
	if es, _ := os.ReadDir(models); len(es) != 0 {
		t.Errorf("a failed import wrote %v", es)
	}
	if _, err := Find([]string{store}, "absent:tag"); !errors.Is(err, ErrNotFound) {
		t.Errorf("an absent name: %v, want ErrNotFound", err)
	}
}

// TestANameTwoRegistriesHoldIsRefused: a name with no registry that two
// registries of a store hold is refused naming both, and the name with its
// registry finds that one.
func TestANameTwoRegistriesHoldIsRefused(t *testing.T) {
	store := t.TempDir()
	synthStore(t, store, "tiny:q8", storeLayer{kind: "params", text: `{}`})
	b, err := os.ReadFile(filepath.Join(store, "manifests", "registry.example", "library", "tiny", "q8"))
	if err != nil {
		t.Fatal(err)
	}
	other := filepath.Join(store, "manifests", "mirror.example", "library", "tiny", "q8")
	if err := os.MkdirAll(filepath.Dir(other), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(other, b, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Find([]string{store}, "tiny:q8"); err == nil || !strings.Contains(err.Error(), "mirror.example") ||
		!strings.Contains(err.Error(), "registry.example") {
		t.Errorf("a name two registries hold: %v", err)
	}
	m, err := Find([]string{store}, "mirror.example/library/tiny:q8")
	if err != nil || m.Ref.Host != "mirror.example" || m.Manifest != other {
		t.Errorf("the name with its registry: %+v %v", m, err)
	}
	if refs, err := List([]string{store}); err != nil || len(refs) != 1 || refs[0].String() != "tiny:q8" {
		t.Errorf("List: %v %v", refs, err)
	}
}
