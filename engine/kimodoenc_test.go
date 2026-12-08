package engine

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// kimodoEncoderGolden is scripts/kimodo/encgold.py's output: each text's
// token ids and its pooled feature from the publisher's LLM2Vec, the base
// merged with both adapters in f32 and rounded once to bf16, run in f32.
type kimodoEncoderGolden struct {
	Texts []struct {
		Text   string    `json:"text"`
		IDs    []int32   `json:"ids"`
		Pooled []float32 `json:"pooled"`
		// Pub is the publisher's own default run (bf16, the second
		// adapter unmerged), the deviation its arithmetic makes.
		Pub []float32 `json:"publisher_bf16"`
	} `json:"texts"`
}

// kimodoEncoder is the LLM2Vec encoder Kimodo reads its prompt through,
// converted from its base and adapters (convert.WithWeights,
// convert.WithAdapters) to a container beside them, reconverted when this
// build or a source is newer.
func kimodoEncoder(t *testing.T) string { return kimodoContainer(t, "llm2vec-kimodo-test", "") }

// kimodoContainer is the encoder converted into dir/name.jlm, with the
// motion checkpoint motion (under the kimodo directory) as its tower where
// that is not "".
func kimodoContainer(t *testing.T, name, motion string) string {
	dir := testmodels.Path("kimodo")
	base, mntp, sup := filepath.Join(dir, "Meta-Llama-3-8B-Instruct"), filepath.Join(dir, "llm2vec-mntp"), filepath.Join(dir, "llm2vec-supervised")
	dst := filepath.Join(dir, name+jlm.Ext)
	srcs := []string{base, mntp, sup}
	opts := []convert.Option{convert.WithWeights(base), convert.WithAdapters(mntp, sup)}
	if motion != "" {
		srcs = append(srcs, filepath.Join(dir, motion))
		opts = append(opts, convert.WithMotion(filepath.Join(dir, motion)))
	}
	if !sourcePresent(srcs...) {
		p, err := containerAlone(dst, base)
		if err != nil {
			testmodels.Missing(t, "%v (RULE 11)", err)
		}
		return p
	}
	var newest time.Time
	for _, d := range srcs {
		ents, err := os.ReadDir(d)
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range ents {
			if fi, err := e.Info(); err == nil && fi.ModTime().After(newest) {
				newest = fi.ModTime()
			}
		}
	}
	if writtenByThisBuild(dst, newest) {
		return dst
	}
	tmp, err := servedName(dst)
	if err != nil {
		t.Fatal(err)
	}
	sweepServedCopies(dst)
	if _, err := convert.FromSafetensors(mntp, tmp, jlm.Fingerprint{Host: "test", Writer: BuildIDForTest()}, opts...); err != nil {
		os.Remove(tmp)
		t.Fatal(err)
	}
	p, err := place(tmp, dst)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// TestKimodoEncoderMatchesThePublisher embeds each golden text, wrapped in
// the encoder's instruction, through the container's tokenizer and blocks
// on the CPU device and on the card, and holds the raw pooled feature --
// the mean over the rows past the instruction -- to the publisher's
// pipeline over the same merged weights. The ids are the golden's. The
// publisher's own bf16 run is reported beside it, the band its arithmetic
// moves the feature by.
func TestKimodoEncoderMatchesThePublisher(t *testing.T) {
	gp := testmodels.Path("kimodo/goldens/enc.json")
	b, err := os.ReadFile(gp)
	if err != nil {
		testmodels.Missing(t, "GOLDEN MISSING: %v -- run scripts/kimodo/encgold.py (RULE 11)", err)
	}
	var g kimodoEncoderGolden
	if err := json.Unmarshal(b, &g); err != nil {
		t.Fatal(err)
	}
	m, err := model.Open(kimodoEncoder(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if m.Container.Config().PoolFrom != 5 || !m.Cfg.NonCausal {
		t.Fatalf("the encoder pools from row %d, bidirectional %v", m.Container.Config().PoolFrom, m.Cfg.NonCausal)
	}
	nmse := func(got, want []float32) float64 {
		var d, n float64
		for i := range want {
			e := float64(got[i]) - float64(want[i])
			d, n = d+e*e, n+float64(want[i])*float64(want[i])
		}
		return d / n
	}
	arm := func(t *testing.T, e *Embedder) {
		for _, c := range g.Texts {
			ids := m.EmbedIDs("<|start_header_id|>user<|end_header_id|>\n\n" + c.Text + "<|eot_id|>")
			if !slices.Equal(ids, c.IDs) {
				t.Fatalf("%q: ids %v, the publisher's %v", c.Text, ids, c.IDs)
			}
			v, err := e.EmbedNorm(ids, -1)
			if err != nil {
				t.Fatal(err)
			}
			for _, x := range v {
				if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
					t.Fatalf("%q: a non-finite feature", c.Text)
				}
			}
			got, pub := nmse(v, c.Pooled), nmse(c.Pub, c.Pooled)
			t.Logf("%q: %d ids, NMSE %.3e against the golden (the publisher's bf16 run: %.3e)", c.Text, len(ids), got, pub)
			if !(got < 1e-5) {
				t.Errorf("%q: NMSE %.3e against the publisher's feature", c.Text, got)
			}
		}
	}
	t.Run("cpu", func(t *testing.T) {
		e, err := NewEmbedder(m)
		if err != nil {
			t.Fatal(err)
		}
		defer e.Close()
		arm(t, e)
	})
	t.Run("card", func(t *testing.T) {
		gd, err := openGPU(t)
		if err != nil || gd == nil {
			noDevice(t, "device", err)
		}
		defer gd.Close()
		e, err := NewEmbedder(m)
		if err != nil {
			t.Fatal(err)
		}
		defer e.Close()
		if err := e.SetDeviceLayers(gd, -1); err != nil {
			t.Fatal(err)
		}
		if e.DeviceBlocks() < 1 {
			t.Fatalf("no block of the encoder placed on the card: %v", e.DeviceDeclines())
		}
		t.Logf("%d of %d blocks on the card", e.DeviceBlocks(), m.Cfg.NLayer)
		arm(t, e)
	})
}
