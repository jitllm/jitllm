package convert

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/convert/gguf"
	"github.com/jitllm/jitllm/convert/meta"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestHeadJoinsAsIfTheTrunkCarriedIt converts scripts/qwen4expgold.py's
// synth-qwen4exp-mtp three ways, all written by convert_hf_to_gguf.py from
// one checkpoint: the model with its prediction block in one GGUF, and
// the trunk alone (--no-mtp) joined to the block alone (--mtp, the shape the
// release's head is published in). The two containers must be the same bytes.
//
// The violations: a head joined to a trunk it was not exported beside (the
// plain synth-qwen4exp, another checkpoint), a head whose hyperparameter
// differs from the trunk's, and a trunk that already carries its block.
func TestHeadJoinsAsIfTheTrunkCarriedIt(t *testing.T) {
	full := testmodels.Path("synth-qwen4exp-mtp.gguf")
	trunk := testmodels.Path("synth-qwen4exp-mtp-trunk.gguf")
	head := testmodels.Path("synth-qwen4exp-mtp-head.gguf")
	for _, p := range []string{full, trunk, head} {
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "%s (scripts/qwen4expgold.py synth-qwen4exp-mtp)", p)
		}
	}
	dir := t.TempDir()
	fp := jlm.Fingerprint{Writer: "test"}
	a, b := filepath.Join(dir, "full.jlm"), filepath.Join(dir, "joined.jlm")
	if _, err := FromGGUF(full, a, fp); err != nil {
		t.Fatal(err)
	}
	if _, err := FromGGUF(trunk, b, fp, WithHead(head)); err != nil {
		t.Fatal(err)
	}
	ab, err := os.ReadFile(a)
	if err != nil {
		t.Fatal(err)
	}
	bb, err := os.ReadFile(b)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(ab, bb) {
		t.Fatalf("the joined container (%d bytes) is not the one-file conversion (%d bytes)", len(bb), len(ab))
	}
	f, err := jlm.Open(a)
	if err != nil {
		t.Fatal(err)
	}
	c := f.Config()
	nmtp, nlayer := c.PredictionBlocks(), c.NLayer
	_, own := f.Find(jlm.RoleHCHeadNorm, int32(nlayer), -1)
	f.Close()
	if nmtp != 1 || !own {
		t.Fatalf("the container has %d prediction blocks and the block's own head mixer: %v", nmtp, own)
	}
	t.Logf("joined = one file: %d bytes, %d trunk blocks and %d prediction block", len(ab), nlayer, nmtp)

	// Another checkpoint's trunk: the shapes agree, the weights do not, and
	// the head's copy of the embedding says so.
	other := testmodels.Path("synth-qwen4exp.gguf")
	if _, err := os.Stat(other); err == nil {
		if _, err := FromGGUF(other, filepath.Join(dir, "other.jlm"), fp, WithHead(head)); err == nil {
			t.Errorf("a head joined to a trunk it was not exported beside")
		} else {
			t.Logf("another trunk: %v -- refused", err)
		}
	}
	if _, err := FromGGUF(full, filepath.Join(dir, "twice.jlm"), fp, WithHead(head)); err == nil {
		t.Errorf("a head joined to a file that carries its block already")
	}
	tf, err := gguf.Open(trunk)
	if err != nil {
		t.Fatal(err)
	}
	defer tf.Close()
	hf, err := gguf.Open(head)
	if err != nil {
		t.Fatal(err)
	}
	defer hf.Close()
	// unsloth's published head states a compress ratio of 0 for its block
	// where convert_hf_to_gguf.py writes the model's: the block carries the
	// indexer, so it is the same QSA block and the same container.
	cr := hf.Arch() + ".attention.compress_ratios"
	zero := hf.KV[cr]
	if zero.N == 0 {
		t.Fatalf("the head states no %s", cr)
	}
	w := len(zero.Raw) / int(zero.N)
	zraw := append([]byte(nil), zero.Raw...)
	clear(zraw[len(zraw)-w:])
	zero.Raw = zraw
	kept := hf.KV[cr]
	hf.KV[cr] = zero
	jm, err := withHead(tf, hf, trunk, head)
	if err != nil {
		t.Fatal(err)
	}
	src, err := buildGGUF(jm, nil, trunk, "", options{})
	if err != nil {
		t.Fatalf("a head stating ratio 0 for its QSA block: %v", err)
	}
	zp := filepath.Join(dir, "zero.jlm")
	if _, err := jlm.Write(zp, mustStated(t, src), fp); err != nil {
		t.Fatal(err)
	}
	if zb, err := os.ReadFile(zp); err != nil {
		t.Fatal(err)
	} else if !bytes.Equal(zb, ab) {
		t.Errorf("a head stating ratio 0 for its QSA block converts to another container")
	}
	hf.KV[cr] = kept
	k := hf.Arch() + ".attention.head_count"
	v := hf.KV[k]
	raw := append([]byte(nil), v.Raw...)
	raw[0]++
	v.Raw = raw
	hf.KV[k] = v
	if _, err := withHead(tf, hf, trunk, head); err == nil {
		t.Errorf("a head stating another head count joined")
	}
	// The head alone is part of a model, said as such; the trunk and the
	// whole model are not.
	if _, err := FromGGUF(head, filepath.Join(dir, "head.jlm"), fp); !errors.Is(err, ErrPart) {
		t.Errorf("the head converted alone: %v, want ErrPart", err)
	}
	for _, p := range []string{full, trunk} {
		if err := headAlone(mustOpen(t, p), p); err != nil {
			t.Errorf("%s reads as a head alone: %v", filepath.Base(p), err)
		}
	}
	if _, err := FeaturesOf(head, ""); !errors.Is(err, ErrPart) {
		t.Errorf("the head's features read alone: %v, want ErrPart", err)
	}
	if _, err := StreamGGUFs(openFileRemote(t, head), nil, filepath.Join(dir, "streamed.jlm"),
		fp); !errors.Is(err, ErrPart) {
		t.Errorf("the head streamed alone: %v, want ErrPart", err)
	}
	// The trunk with its head states what the model in one file does, and
	// the features join the head as the conversion does: refusing it beside
	// a file that carries its block already.
	want, err := FeaturesOf(full, "")
	if err != nil {
		t.Fatal(err)
	}
	got, err := FeaturesOf(trunk, "", WithHead(head))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		t.Errorf("the trunk with its head takes %d features, the one-file model %d", len(got), len(want))
	}
	if _, err := FeaturesOf(full, "", WithHead(head)); err == nil {
		t.Errorf("the features of a head joined to a file that carries its block already")
	}
}

func mustOpen(t *testing.T, p string) *meta.File {
	t.Helper()
	f, err := gguf.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })
	return f
}

// TestTrunkOfIsTheJoinTheConverterTakes: among the GGUFs beside a head
// published alone, the trunk is the one file WithHead joins it to -- not the
// model that carries its block already, nor another checkpoint of the same
// shapes -- and a file that is not a head alone has none.
func TestTrunkOfIsTheJoinTheConverterTakes(t *testing.T) {
	full := testmodels.Path("synth-qwen4exp-mtp.gguf")
	trunk := testmodels.Path("synth-qwen4exp-mtp-trunk.gguf")
	head := testmodels.Path("synth-qwen4exp-mtp-head.gguf")
	other := testmodels.Path("synth-qwen4exp.gguf")
	for _, p := range []string{full, trunk, head, other} {
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "%s (scripts/qwen4expgold.py)", p)
		}
	}
	all := []string{full, other, head, trunk}
	if got, err := TrunkOf(head, all); err != nil || got != trunk {
		t.Fatalf("TrunkOf: %q, %v; want %s", got, err, trunk)
	}
	if got, err := TrunkOf(head, []string{full, other, head}); !errors.Is(err, ErrPart) {
		t.Fatalf("no trunk beside it: %q, %v; want ErrPart", got, err)
	}
	if got, err := TrunkOf(trunk, all); err != nil || got != "" {
		t.Fatalf("a trunk is no head: %q, %v", got, err)
	}
}
