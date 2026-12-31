package convert

import (
	"os"
	"testing"

	"github.com/jitllm/jitllm/convert/gguf"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestD1OmniStatesItsAudio reads d1-omni's mmproj: the audio tower is stated
// -- an entry that frames the clip and reads no value, a chained block for
// each of its blocks over the longest clip's rows, a head -- and every role
// its programs bind is a tensor the conversion wrote, at the shape it binds
// it: the front end's tables, the subsampling's convolutions at F32, each
// block's position table for the positions its rows reach, and its
// depthwise taps channel-major.
func TestD1OmniStatesItsAudio(t *testing.T) {
	src := testmodels.Path("d1-omni/mmproj-d1-omni-600M-F16.gguf")
	if _, err := os.Stat(src); err != nil {
		testmodels.Missing(t, "%s (d1-omni's mmproj)", src)
	}
	f, err := gguf.Open(src)
	if err != nil {
		t.Fatal(err)
	}
	a, ts, err := audioOf(f, 12, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if a == nil || a.Statement == nil {
		t.Fatal("the mmproj's audio tower is not stated")
	}
	tw, gs := a.Statement, a.Graphs
	entry, head := storedKinds(t, gs.Entry()), storedKinds(t, gs.Head())
	if len(entry) == 0 || entry[0] != "gather_elems" || len(tw.Chain) != int(a.NLayer) || len(head) == 0 {
		t.Fatalf("an entry of %v, %d chained blocks of %d, a head of %v", entry, len(tw.Chain), a.NLayer, head)
	}
	rows := audioRows(a)
	if rows != 376 || tw.Chain[0].Rows != int32(rows) {
		t.Fatalf("blocks over %d rows, the longest clip's %d", tw.Chain[0].Rows, rows)
	}
	shape := map[[2]int32][2]uint64{}
	typ := map[[2]int32]jlm.Type{}
	for _, e := range ts {
		k := [2]int32{int32(e.Role), e.Block}
		shape[k], typ[k] = [2]uint64{e.Dims[0], e.Dims[1]}, e.Type
	}
	d, bins := uint64(a.NEmbd), uint64(a.NFFT/2+1)
	for _, c := range []struct {
		role  jlm.Role
		block int32
		dims  [2]uint64
	}{
		{jlm.RoleDFTCos, jlm.DenseBlock, [2]uint64{uint64(a.NFFT), bins}},
		{jlm.RoleDFTSin, jlm.DenseBlock, [2]uint64{uint64(a.NFFT), bins}},
		{jlm.RoleMelBank, jlm.DenseBlock, [2]uint64{bins, uint64(a.MelBins)}},
		{jlm.RoleSubsampleConv0, jlm.DenseBlock, [2]uint64{9, uint64(a.SubChannels)}},
		{jlm.RoleSubsamplePW1, jlm.DenseBlock, [2]uint64{uint64(a.SubChannels), uint64(a.SubChannels)}},
		{jlm.RoleRelPosTable, 12, [2]uint64{d, uint64(2*rows - 1)}},
		{jlm.RoleRelPosTable, 12 + int32(a.NLayer) - 1, [2]uint64{d, uint64(2*rows - 1)}},
		{jlm.RoleConvDW, 12, [2]uint64{uint64(a.ConvKernel), d}},
	} {
		k := [2]int32{int32(c.role), c.block}
		if shape[k] != c.dims || typ[k] != jlm.TypeF32 {
			t.Errorf("%v of block %d: %v %v, want %v F32", c.role, c.block, shape[k], typ[k], c.dims)
		}
	}
	bound := map[jlm.Role]bool{}
	for _, e := range ts {
		bound[e.Role] = true
	}
	stored := []string{gs.Entry(), gs.Head()}
	for i := range tw.Chain {
		stored = append(stored, gs.Graph(i))
	}
	for _, raw := range stored {
		g, err := graph.DecodeUnverified([]byte(raw), -1)
		if err != nil {
			t.Fatal(err)
		}
		for i := range g.Ops {
			for _, w := range g.Ops[i].Weight {
				if !bound[w.Role] {
					t.Errorf("a graph binds %v, which the conversion did not write", w.Role)
				}
			}
		}
	}
	t.Logf("%d blocks over %d rows, %d entry ops, %d head ops", len(tw.Chain), rows, len(entry), len(head))
}
