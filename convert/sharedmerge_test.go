package convert

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/convert/gguf"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestMergedWeightsConvertAsTheirHalves converts synth-qwen4exp twice, as
// the converter writes it with each pair of matrices that read one input
// apart and merged into one weight (scripts/qwen4expgold.py
// synth-qwen4exp-fused): the two containers hold the same tensors, role by
// role, byte for byte.
func TestMergedWeightsConvertAsTheirHalves(t *testing.T) {
	apart, merged := testmodels.Path("synth-qwen4exp.gguf"), testmodels.Path("synth-qwen4exp-fused.gguf")
	for _, p := range []string{apart, merged} {
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "MODEL MISSING: %s (scripts/qwen4expgold.py %s) -- this gate proved nothing",
				p, strings.TrimSuffix(filepath.Base(p), ".gguf"))
		}
	}
	src, err := gguf.Open(merged)
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	for _, x := range src.Tensors {
		if rest, ok := ggufBlockRest(x.Name); ok {
			seen[rest] = true
		}
	}
	src.Close()
	for _, n := range []string{"attn_qkv_gate.weight", "ssm_beta_alpha.weight", "hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"} {
		if !seen[n] {
			t.Fatalf("%s holds no %s: the merged layout was not what was converted", merged, n)
		}
	}
	dir := t.TempDir()
	var files [2]*jlm.File
	for i, p := range []string{apart, merged} {
		dst := filepath.Join(dir, filepath.Base(p)+".jlm")
		if _, err := FromGGUF(p, dst, jlm.Fingerprint{Host: "t"}); err != nil {
			t.Fatal(err)
		}
		if files[i], err = jlm.Open(dst); err != nil {
			t.Fatal(err)
		}
		defer files[i].Close()
	}
	want, got := files[0].Entries(), files[1].Entries()
	if len(want) == 0 || len(want) != len(got) {
		t.Fatalf("%d tensors apart, %d merged", len(want), len(got))
	}
	for i := range want {
		w := &want[i]
		g, ok := files[1].Find(w.Role, w.Block, w.Index)
		if !ok {
			t.Fatalf("the merged container has no %v of block %d", w.Role, w.Block)
		}
		if g.Type != w.Type || g.NDim != w.NDim || g.Dims != w.Dims {
			t.Fatalf("%v of block %d is %v %v merged, %v %v apart", w.Role, w.Block, g.Type, g.Dims[:g.NDim], w.Type, w.Dims[:w.NDim])
		}
		a, err := files[0].ReadPayload(w)
		if err != nil {
			t.Fatal(err)
		}
		b, err := files[1].ReadPayload(g)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(a, b) {
			t.Fatalf("%v of block %d differs between the two layouts", w.Role, w.Block)
		}
	}
	t.Logf("%d tensors, each the same in both layouts", len(want))
}
