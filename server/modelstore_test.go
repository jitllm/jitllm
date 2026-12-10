package server

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// writeStore writes a model store holding name (namespace library) whose one
// layer is the GGUF at src, beside a params layer.
func writeStore(t *testing.T, dir, model, tag, src, params string) {
	t.Helper()
	gguf, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	type layer struct {
		MediaType string `json:"mediaType"`
		Digest    string `json:"digest"`
		Size      int    `json:"size"`
	}
	var layers []layer
	for kind, b := range map[string][]byte{"model": gguf, "params": []byte(params)} {
		sum := sha256.Sum256(b)
		hx := hex.EncodeToString(sum[:])
		if err := os.MkdirAll(filepath.Join(dir, "blobs"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "blobs", "sha256-"+hx), b, 0o644); err != nil {
			t.Fatal(err)
		}
		layers = append(layers, layer{"application/vnd.example.image." + kind, "sha256:" + hx, len(b)})
	}
	b, err := json.Marshal(map[string]any{"schemaVersion": 2, "layers": layers})
	if err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(dir, "manifests", "registry.example", "library", model, tag)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

func apiTagNames(t *testing.T, url string) []string {
	t.Helper()
	resp := do(t, "GET", url+"/api/tags", "")
	defer resp.Body.Close()
	var tags struct{ Models []apiModel }
	if err := json.NewDecoder(resp.Body).Decode(&tags); err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, m := range tags.Models {
		names = append(names, m.Name)
	}
	return names
}

// TestAStoreModelServesOnFirstRequest: a model a store holds and the models
// folder does not is listed by /api/tags before it is converted, the first
// request naming model:tag imports it into the folder and answers, later
// requests and a pull convert nothing more, and a name no store holds is
// not found.
func TestAStoreModelServesOnFirstRequest(t *testing.T) {
	src := testmodels.Path("stories260K.gguf")
	if _, err := os.Stat(src); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
	}
	store, models := t.TempDir(), t.TempDir()
	writeStore(t, store, "tiny", "q8", src, `{"temperature":0.7,"top_k":30}`)
	e := New(admitConfig(Config{ModelDir: models, Probe: oneCardProbe, Version: "test", Stores: []string{store},
		OnDemand: LoadOptions{DeviceIDs: []string{"cpu"}}}))
	t.Cleanup(e.Close)
	c := serveEngine(t, e)

	if names := apiTagNames(t, c.url); !slices.Contains(names, "tiny:q8") {
		t.Fatalf("/api/tags lists %v before the import, want tiny:q8", names)
	}
	if es, _ := os.ReadDir(models); len(es) != 0 {
		t.Fatalf("listing wrote %v", es)
	}
	if code, body := completeBy(t, c.url, "tiny:q8"); code != http.StatusOK {
		t.Fatalf("the first request naming tiny:q8: %d %s", code, body)
	}
	jlmPath := filepath.Join(models, "tiny_q8.jlm")
	fi, err := os.Stat(jlmPath)
	if err != nil {
		t.Fatalf("the first request converted nothing into the models folder: %v", err)
	}
	if ms := e.Models(); len(ms) != 1 || ms[0].path != jlmPath {
		t.Fatalf("loaded %v, want the imported container", ms)
	}
	card, err := e.ShowModel("tiny:q8")
	if err != nil || card.Generation == nil || card.Generation.Temperature != 0.7 || card.Generation.TopK != 30 {
		t.Errorf("tiny:q8's card states %+v (%v), want the store's params", card.Generation, err)
	}
	resp := do(t, "POST", c.url+"/api/generate", `{"model":"tiny:q8","raw":true,"stream":false,"prompt":"`+story+`","options":{"num_predict":3}}`)
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Errorf("/api/generate tiny:q8: %d %s", resp.StatusCode, b)
	}
	resp = do(t, "POST", c.url+"/api/pull", `{"model":"tiny:q8","stream":false}`)
	b, _ = io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Errorf("/api/pull tiny:q8: %d %s", resp.StatusCode, b)
	}
	if fi2, err := os.Stat(jlmPath); err != nil || !fi2.ModTime().Equal(fi.ModTime()) {
		t.Errorf("a pull of the same layers converted again")
	}
	n := 0
	for _, name := range apiTagNames(t, c.url) {
		if name == "tiny:q8" {
			n++
		}
	}
	if n != 1 {
		t.Errorf("/api/tags lists tiny:q8 %d times after the import", n)
	}
	resp = do(t, "POST", c.url+"/api/pull", `{"model":"absent:tag","stream":false}`)
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Errorf("/api/pull of a name no store holds: %d", resp.StatusCode)
	}
	if code, body := completeBy(t, c.url, "absent:tag"); code != http.StatusNotFound {
		t.Errorf("a request naming absent:tag: %d %s", code, body)
	}
}
