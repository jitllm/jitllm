package convert

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/convert/safetensors"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestShardsReadInPlaceWriteTheSameContainer converts one model twice: from its
// directory, and from shards handed over as byte-range readers with no file
// behind them -- what a streamed conversion is. The two containers must be the
// same bytes, with and without Q8.
func TestShardsReadInPlaceWriteTheSameContainer(t *testing.T) {
	dir := testmodels.Path("synth-kimilinear")
	_, shards, err := hfShards(dir)
	if err != nil {
		testmodels.Missing(t, "MODEL MISSING: %s: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", dir, err)
	}
	for _, q8 := range []bool{false, true} {
		var opts []Option
		if q8 {
			opts = append(opts, WithQ8())
		}
		tmp := t.TempDir()
		a, b := filepath.Join(tmp, "a.jlm"), filepath.Join(tmp, "b.jlm")
		if _, err := FromSafetensors(dir, a, jlm.Fingerprint{Host: "t"}, opts...); err != nil {
			t.Fatal(err)
		}
		var open []*safetensors.File
		for _, p := range shards {
			raw, err := os.ReadFile(p)
			if err != nil {
				t.Fatal(err)
			}
			f, err := safetensors.OpenAt(p, bytes.NewReader(raw), int64(len(raw)))
			if err != nil {
				t.Fatal(err)
			}
			open = append(open, f)
		}
		if _, err := FromShards(os.DirFS(dir), dir, open, b, jlm.Fingerprint{Host: "t"}, opts...); err != nil {
			t.Fatal(err)
		}
		ab, _ := os.ReadFile(a)
		bb, _ := os.ReadFile(b)
		if len(ab) == 0 || !bytes.Equal(ab, bb) {
			t.Fatalf("q8=%v: %d bytes from the directory, %d from the readers, and they differ",
				q8, len(ab), len(bb))
		}
	}
}

// TestUnindexedShardsNameTheMissingIndex: a directory of several .safetensors
// files and no index is refused for that reason by every reader a caller can
// reach it through. Handed to the GGUF reader it once said only that it could
// not map a directory.
func TestUnindexedShardsNameTheMissingIndex(t *testing.T) {
	dir := t.TempDir()
	for _, n := range []string{"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"} {
		writeSafetensorsFile(t, filepath.Join(dir, n), map[string]*synthTensor{
			"w": {safetensors.F32, []uint64{2}, f32Bytes(2, 1)},
		})
	}
	if !IsSafetensors(dir) {
		t.Fatalf("IsSafetensors(%s) = false: the directory is routed to the GGUF reader", dir)
	}
	dst := filepath.Join(t.TempDir(), "out.jlm")
	_, fromST := FromSafetensors(dir, dst, jlm.Fingerprint{})
	_, plan := PlanSafetensors(dir)
	_, fromGGUF := FromGGUFs(dir, "", dst, jlm.Fingerprint{})
	_, feats := FeaturesOf(dir, "")
	for name, err := range map[string]error{"FromSafetensors": fromST, "PlanSafetensors": plan,
		"FromGGUFs": fromGGUF, "FeaturesOf": feats} {
		switch {
		case err == nil:
			t.Errorf("%s converted a directory of unindexed shards", name)
		case !strings.Contains(err.Error(), "no model.safetensors.index.json"):
			t.Errorf("%s: %v -- does not name the missing index", name, err)
		case strings.Contains(err.Error(), "gguf") || strings.Contains(err.Error(), "mmap"):
			t.Errorf("%s: %v -- reached the GGUF reader", name, err)
		}
	}
}
