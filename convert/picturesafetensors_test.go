package convert

import (
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestPictureBlocksConvertFromSafetensors converts a model whose safetensors
// carry the blocks that read a picture, and holds that the container comes out
// with those blocks and the graphs that run them. Nothing in the path reads
// another file format: the numbers are the source's own configuration, under
// the paths its publisher wrote, and the tensors are named by the statement's
// own run of blocks.
//
// Before this, such a source converted to a text-only container and reported
// success: the statement named the picture blocks' subtree in ignore_prefix and
// every one of their tensors was dropped.
func TestPictureBlocksConvertFromSafetensors(t *testing.T) {
	dir := testmodels.Path("synth-hf-qwen35")
	if _, err := dirFiles(dir).read("config.json"); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
	}
	dst := filepath.Join(t.TempDir(), "out.jlm")
	if _, err := FromSafetensors(dir, dst, jlm.Fingerprint{Host: "test"}); err != nil {
		t.Fatalf("converting %s: %v", dir, err)
	}
	f, err := jlm.Open(dst)
	if err != nil {
		t.Fatalf("opening what it wrote: %v", err)
	}
	defer f.Close()

	runs := f.BlockRuns()
	var pic *jlm.BlockRun
	for i := range runs {
		if runs[i].Reads == jlm.ReadsPixels {
			pic = &runs[i]
		}
	}
	if pic == nil {
		t.Fatal("VIOLATION: the container states no run of blocks that reads a picture")
	}
	if pic.Stated == nil {
		t.Fatal("VIOLATION: the picture's blocks are held and no graphs state what runs them")
	}
	if pic.Blocks == 0 {
		t.Error("VIOLATION: the picture's run holds no blocks")
	}
	// The source states one block of width 32, four heads' worth of qkv in one
	// matrix, and a merger of two matrices; the container must agree.
	if pic.NEmbd != 32 {
		t.Errorf("VIOLATION: the picture's blocks are %d wide, and the source states 32", pic.NEmbd)
	}
	if pic.NFFN != 64 {
		t.Errorf("VIOLATION: the picture's feed-forward width is %d, and the source states 64", pic.NFFN)
	}

	// Every tensor its statement requires is bound, the fused qkv among them:
	// the source carries one matrix and the container three.
	for _, want := range []jlm.Role{jlm.RoleVPatchEmbd, jlm.RoleVPosEmbd, jlm.RoleVAttnQ, jlm.RoleVAttnK,
		jlm.RoleVAttnV, jlm.RoleVAttnOut, jlm.RoleVFC1, jlm.RoleVFC2, jlm.RoleVPostNorm, jlm.RoleVProj} {
		found := false
		for _, e := range f.Entries() {
			found = found || e.Role == want
		}
		if !found {
			t.Errorf("VIOLATION: the container holds no %s, which the picture's statement binds", want)
		}
	}
}
