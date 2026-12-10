package server

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// tagGoldTexts is the texts and the pipeline's redaction of the token
// classifier fixture name (scripts/tokclassgold.py).
func tagGoldTexts(t *testing.T, name string) (texts, redacted []string) {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("..", "testdata", "golden", "tokclass", name+".json"))
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		Texts []struct {
			Text     string `json:"text"`
			Redacted string `json:"redacted"`
		} `json:"texts"`
	}
	if err := json.Unmarshal(b, &g); err != nil {
		t.Fatal(err)
	}
	for _, x := range g.Texts {
		texts, redacted = append(texts, x.Text), append(redacted, x.Redacted)
	}
	return texts, redacted
}

// tagServer converts the fixture name and serves it as model "tag".
func tagServer(t *testing.T, name string) (*LoadedModel, string) {
	t.Helper()
	dir := testmodels.Path(name)
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS; scripts/tokclassgold.py fixtures) -- this gate proved nothing", dir)
	}
	out := t.TempDir()
	dst := filepath.Join(out, "tag"+jlm.Ext)
	if _, err := convert.FromSafetensors(dir, dst, jlm.Fingerprint{Host: "test"}); err != nil {
		t.Fatal(err)
	}
	e := New(admitConfig(Config{ModelDir: out, Probe: noProbe}))
	t.Cleanup(e.Close)
	lm, err := e.LoadModel(LoadOptions{Path: dst, ModelID: "tag", DeviceIDs: []string{CPUGateID}})
	if err != nil {
		t.Fatal(err)
	}
	s := httptest.NewServer(e.Handler())
	t.Cleanup(s.Close)
	return lm, s.URL
}

func postTag(t *testing.T, url, route string, body any) (int, tagResponse, []byte) {
	t.Helper()
	b, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.Post(url+route, "application/json", bytes.NewReader(b))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	var out tagResponse
	if resp.StatusCode == http.StatusOK {
		if err := json.Unmarshal(raw, &out); err != nil {
			t.Fatalf("%s: %v", raw, err)
		}
	}
	return resp.StatusCode, out, raw
}

// TestTagMatchesTheTagger holds /v1/tag and /v1/redact to an
// engine.Tagger of its own on the same container, which is what `jitllm
// tag` prints, and the redaction to the pipeline's.
func TestTagMatchesTheTagger(t *testing.T) {
	for _, name := range []string{"synth-bert-tokclass", "synth-modernbert-tokclass"} {
		t.Run(name, func(t *testing.T) {
			lm, url := tagServer(t, name)
			texts, redacted := tagGoldTexts(t, name)
			want := tagReference(t, lm.m, texts)
			code, got, raw := postTag(t, url, "/v1/tag", map[string]any{"model": "tag", "input": texts})
			if code != http.StatusOK || len(got.Data) != len(texts) {
				t.Fatalf("%d: %s", code, raw)
			}
			spans := 0
			for i, d := range got.Data {
				if d.Index != i || len(d.Spans) != len(want[i]) {
					t.Fatalf("input %d: %d spans at index %d, the tagger %d", i, len(d.Spans), d.Index, len(want[i]))
				}
				for k, s := range d.Spans {
					w := want[i][k]
					if s.Start != w.Start || s.End != w.End || s.Label != w.Label || s.Score != w.Score || s.Text != texts[i][w.Start:w.End] {
						t.Errorf("input %d span %d: %+v, the tagger %+v", i, k, s, w)
					}
				}
				spans += len(d.Spans)
			}
			if spans == 0 {
				t.Fatal("no spans at all: the gate compared nothing")
			}
			code, got, raw = postTag(t, url, "/v1/redact", map[string]any{"model": "tag", "input": texts})
			if code != http.StatusOK {
				t.Fatalf("%d: %s", code, raw)
			}
			for i, d := range got.Data {
				if d.Redacted == nil || *d.Redacted != redacted[i] {
					t.Errorf("input %d: redacted %v, the pipeline %q", i, d.Redacted, redacted[i])
				}
			}
			code, got, raw = postTag(t, url, "/v1/redact", map[string]any{"model": "tag", "input": texts[0], "mask": "*"})
			if code != http.StatusOK || got.Data[0].Redacted == nil || len([]rune(*got.Data[0].Redacted)) != len([]rune(texts[0])) {
				t.Fatalf("masked: %d %s", code, raw)
			}
			for _, bad := range []map[string]any{
				{"model": "tag", "input": ""},
				{"model": "tag", "input": "x", "aggregation": "first"},
				{"model": "tag", "input": "x", "mask": "**"},
			} {
				if code, _, raw := postTag(t, url, "/v1/redact", bad); code != http.StatusBadRequest {
					t.Errorf("%v: %d %s, want 400", bad, code, raw)
				}
			}
		})
	}
}

func tagReference(t *testing.T, m *model.Model, texts []string) [][]engine.Span {
	t.Helper()
	tg, err := engine.NewTagger(m)
	if err != nil {
		t.Fatal(err)
	}
	defer tg.Close()
	var out [][]engine.Span
	for _, s := range texts {
		sp, err := tg.Tag(s)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, sp)
	}
	return out
}
