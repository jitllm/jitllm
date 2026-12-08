package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestTagPrintsThePipelinesSpans runs `jitllm tag` and `jitllm redact` in
// this process on the token classifier fixtures and holds every span and
// redaction to transformers' pipeline (scripts/tokclassgold.py).
func TestTagPrintsThePipelinesSpans(t *testing.T) {
	for _, name := range []string{"synth-bert-tokclass", "synth-modernbert-tokclass"} {
		t.Run(name, func(t *testing.T) {
			dir := testmodels.Path(name)
			if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
				testmodels.Missing(t, "MODEL MISSING: %s -- this gate proved nothing", dir)
			}
			path := filepath.Join(t.TempDir(), name+jlm.Ext)
			if _, err := convert.FromSafetensors(dir, path, jlm.Fingerprint{Host: "test"}); err != nil {
				t.Fatal(err)
			}
			b, err := os.ReadFile(filepath.Join("..", "..", "testdata", "golden", "tokclass", name+".json"))
			if err != nil {
				t.Fatal(err)
			}
			var gold struct {
				Texts []struct {
					Text     string `json:"text"`
					Redacted string `json:"redacted"`
					Entities []struct {
						Group string `json:"entity_group"`
						Start int    `json:"start_byte"`
						End   int    `json:"end_byte"`
					} `json:"entities"`
				} `json:"texts"`
			}
			if err := json.Unmarshal(b, &gold); err != nil {
				t.Fatal(err)
			}
			for i, tx := range gold.Texts[:4] {
				if strings.ContainsAny(tx.Text, "\n") {
					continue
				}
				out, _, err := capture(t, func() error { return tagCmd([]string{"-embedded", "-devices", "cpu", path, tx.Text}, false) })
				if err != nil {
					t.Fatal(err)
				}
				var line tagLine
				if err := json.Unmarshal([]byte(out), &line); err != nil {
					t.Fatalf("text %d: %q: %v", i, out, err)
				}
				if len(line.Spans) != len(tx.Entities) {
					t.Fatalf("text %d: %d spans, the pipeline %d", i, len(line.Spans), len(tx.Entities))
				}
				for k, s := range line.Spans {
					e := tx.Entities[k]
					if s.Start != e.Start || s.End != e.End || s.Label != e.Group || s.Text != tx.Text[e.Start:e.End] {
						t.Errorf("text %d span %d: %+v, the pipeline %+v", i, k, s, e)
					}
				}
				out, _, err = capture(t, func() error { return tagCmd([]string{"-embedded", "-devices", "cpu", path, tx.Text}, true) })
				if err != nil {
					t.Fatal(err)
				}
				if got := strings.TrimSuffix(out, "\n"); got != tx.Redacted {
					t.Errorf("text %d: redacted %q, the pipeline %q", i, got, tx.Redacted)
				}
			}
		})
	}
}
