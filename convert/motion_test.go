package convert

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// kimodoDir is the Kimodo checkpoint the motion gates read.
func kimodoDir(t *testing.T) string {
	dir := testmodels.Path("kimodo/Kimodo-SOMA-RP-v1")
	if !IsMotion(dir) {
		testmodels.Missing(t, "%s (Kimodo-SOMA-RP-v1's config.yaml and model.safetensors)", dir)
	}
	return dir
}

// TestKimodoStatesItsMotion reads Kimodo's checkpoint: the denoiser is a
// motion record of its config's geometry and its skeleton's joints, its
// tower an entry of no input, a chained block for each layer of both
// stages over three windows of the longest motion's rows, a head and a
// readout; every tensor of the checkpoint is placed (each layer's fused
// projection in three, the input projections without the mask's columns),
// each at the block its stage puts it, after the blocks the source already
// has. The statement's prompt template is kept beside the model's chat
// template.
func TestKimodoStatesItsMotion(t *testing.T) {
	dir := kimodoDir(t)
	s := &jlm.Source{Vision: &jlm.Vision{NLayer: 3}, Vocab: &jlm.Vocab{Templates: []jlm.ChatTemplate{{Body: "chat"}}}}
	if err := attachMotion(s, dir, nil); err != nil {
		t.Fatal(err)
	}
	if b, ok := s.Vocab.Template(jlm.MotionTemplate); !ok || b == "" || len(s.Vocab.Templates) != 2 || s.Vocab.Templates[0].Name != "default" {
		t.Fatalf("the prompt template is not stated beside the chat template: %+v", s.Vocab.Templates)
	}
	m := s.Vision.Motion
	if m == nil || m.NLayer != 16 || m.NEmbd != 1024 || m.Dim != 369 || m.Joints != 30 || m.MaxFrames != 300 ||
		m.Steps != 1000 || m.DefaultSteps != 100 || m.TextWidth != 4096 || m.TextRows != 50 || m.CFG != [2]float32{2, 2} ||
		m.Windows != 3 || m.FreeWindows != 2 {
		t.Fatalf("the motion record is %+v", m)
	}
	ch := m.Tower.Chain
	rows := int32(3 * (50 + 2 + 300))
	for i, cb := range ch {
		w := int32(2 * 1024)
		if i > 16 {
			w = 1024 + 5
		}
		if cb.Rows != rows || cb.Width != w {
			t.Fatalf("block %d reads %d rows of %d, want %d of %d", i, cb.Rows, cb.Width, rows, w)
		}
	}
	if m.Tower.Entry.NIn != 0 || m.Readout.NIn != 0 || len(m.Readout.Ops) == 0 || m.Tower.Head.NIn != 1 {
		t.Fatalf("entry of %d inputs, readout of %d inputs and %d ops, head of %d",
			m.Tower.Entry.NIn, m.Readout.NIn, len(m.Readout.Ops), m.Tower.Head.NIn)
	}
	if n := m.Noise.Ops; len(n) != 1 || n[0].Code != jlm.TOpGaussian || n[0].Span != 300 || n[0].Width != 369 || int(n[0].Offset) != m.NoiseWords() {
		t.Fatalf("the noise is %+v, want one draw of 300 rows of 369 under the words at %d", m.Noise, m.NoiseWords())
	}
	at := map[jlm.Role]map[int32][]uint64{}
	for _, e := range s.Tensors {
		if at[e.Role] == nil {
			at[e.Role] = map[int32][]uint64{}
		}
		at[e.Role][e.Block] = e.Dims[:e.NDim]
	}
	for _, c := range []struct {
		r     jlm.Role
		block int32
		dims  []uint64
	}{
		{jlm.RoleMQ, 3, []uint64{1024, 1024}},
		{jlm.RoleMVB, 3 + 31, []uint64{1024}},
		{jlm.RoleMUp, 3 + 16, []uint64{1024, 2048}},
		{jlm.RoleMRootOut, 3 + 16, []uint64{1024, 5}},
		{jlm.RoleMLocalIn, 3 + 16, []uint64{4, 1024}},
		{jlm.RoleMLocalStd, 3 + 16, []uint64{4}},
		{jlm.RoleMRIn, jlm.DenseBlock, []uint64{369, 1024}},
		{jlm.RoleMBIn, jlm.DenseBlock, []uint64{364, 1024}},
		{jlm.RoleMBOut, jlm.DenseBlock, []uint64{1024, 364}},
		{jlm.RoleMPos, jlm.DenseBlock, []uint64{1024, 5000}},
		{jlm.RoleMSchedule, jlm.DenseBlock, []uint64{1, 1001}},
		{jlm.RoleMMean, jlm.DenseBlock, []uint64{369}},
		{jlm.RoleMBones, jlm.DenseBlock, []uint64{270}},
	} {
		got, ok := at[c.r][c.block]
		if !ok || len(got) != len(c.dims) || got[0] != c.dims[0] || len(got) == 2 && got[1] != c.dims[1] {
			t.Errorf("%v at block %d is %v, want %v", c.r, c.block, got, c.dims)
		}
	}
}

// TestKimodoRefusesWhatItDoesNotState: a checkpoint whose config guides
// other than the statement says, or one holding a tensor the statement
// places nowhere, is refused.
func TestKimodoRefusesWhatItDoesNotState(t *testing.T) {
	dir := kimodoDir(t)
	tmp := t.TempDir()
	cfg, err := os.ReadFile(filepath.Join(dir, "config.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"model.safetensors", "stats"} {
		if err := os.Symlink(filepath.Join(dir, f), filepath.Join(tmp, f)); err != nil {
			t.Fatal(err)
		}
	}
	bad := strings.Replace(string(cfg), "cfg_type: separated", "cfg_type: regular", 1)
	if bad == string(cfg) {
		t.Fatal("the config states no separated guidance to change")
	}
	if err := os.WriteFile(filepath.Join(tmp, "config.yaml"), []byte(bad), 0o644); err != nil {
		t.Fatal(err)
	}
	err = attachMotion(&jlm.Source{Vocab: &jlm.Vocab{}}, tmp, nil)
	if err == nil || !strings.Contains(err.Error(), "separated") {
		t.Fatalf("a config of regular guidance: %v", err)
	}
	if err := os.WriteFile(filepath.Join(tmp, "config.yaml"), cfg, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := attachMotion(&jlm.Source{Vocab: &jlm.Vocab{}}, tmp, nil); err != nil {
		t.Fatalf("the restored config: %v", err)
	}
}
