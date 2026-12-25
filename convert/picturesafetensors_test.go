package convert

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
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
		if runs[i].Decodes() == jlm.ReadsPixels {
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
	// the source carries one matrix and the container three. Each carries the
	// identity this container addresses it by, which a GGUF of the same family
	// holds too: a per-block one is block i of the run with no index, and a
	// run-wide one is of no block. A role bound at the other identity holds
	// the same bytes and answers no lookup, which searching by role alone
	// cannot see.
	for _, want := range []struct {
		role    jlm.Role
		ofBlock bool
	}{{jlm.RoleVPatchEmbd, false}, {jlm.RoleVPosEmbd, false}, {jlm.RoleVAttnQ, true}, {jlm.RoleVAttnK, true},
		{jlm.RoleVAttnV, true}, {jlm.RoleVAttnOut, true}, {jlm.RoleVFC1, true}, {jlm.RoleVFC2, true},
		{jlm.RoleVPostNorm, false}, {jlm.RoleVProj, false}} {
		var e *jlm.Entry
		for i := range f.Entries() {
			if f.Entries()[i].Role == want.role {
				e = &f.Entries()[i]
			}
		}
		if e == nil {
			t.Errorf("VIOLATION: the container holds no %s, which the picture's statement binds", want.role)
			continue
		}
		if e.Index != -1 {
			t.Errorf("VIOLATION: %s carries index %d; this container addresses the run's blocks by block",
				want.role, e.Index)
		}
		switch {
		case want.ofBlock && e.Block < 0:
			t.Errorf("VIOLATION: %s is one block's of the run and carries no block", want.role)
		case !want.ofBlock && e.Block >= 0:
			t.Errorf("VIOLATION: %s is the run's own and carries block %d", want.role, e.Block)
		}
	}
}

// TestTheFusedProjectionIsCutAsTheSourceHoldsIt reads the three projections
// the container holds back against the one matrix the source carries, and the
// patch convolution back against its five-dimensional source. Both are
// transforms the statement asks for -- three slices and a reshape -- and a
// slice taken at the wrong offset is a model that loads, runs, and answers
// wrongly, which no shape or role check can see.
func TestTheFusedProjectionIsCutAsTheSourceHoldsIt(t *testing.T) {
	dir := testmodels.Path("synth-hf-qwen35")
	if _, err := dirFiles(dir).read("config.json"); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
	}
	src, err := readSTFloats(t, filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(t.TempDir(), "out.jlm")
	if _, err := FromSafetensors(dir, dst, jlm.Fingerprint{Host: "test"}); err != nil {
		t.Fatalf("converting %s: %v", dir, err)
	}
	f, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	held := func(r jlm.Role) []float32 {
		for i := range f.Entries() {
			e := &f.Entries()[i]
			if e.Role != r {
				continue
			}
			b, err := f.ReadPayload(e)
			if err != nil {
				t.Fatalf("reading %v: %v", r, err)
			}
			// Dims is four slots and a tensor fills the ones it has.
			n := 1
			for _, d := range e.Dims {
				if d != 0 {
					n *= int(d)
				}
			}
			xs, err := floatsOf(e.Type, b, n)
			if err != nil {
				t.Fatalf("reading %v as floats: %v", r, err)
			}
			return xs
		}
		t.Fatalf("the container holds no %v", r)
		return nil
	}

	// qkv is one matrix of 3*W rows; q is its first W, k the next, v the last.
	qkv := src["model.visual.blocks.0.attn.qkv.weight"]
	if len(qkv) == 0 {
		t.Fatal("the source carries no fused projection, so this gate proved nothing")
	}
	w := len(qkv) / 3
	for i, c := range []struct {
		role jlm.Role
		from int
	}{{jlm.RoleVAttnQ, 0}, {jlm.RoleVAttnK, w}, {jlm.RoleVAttnV, 2 * w}} {
		got := held(c.role)
		if len(got) != w {
			t.Errorf("VIOLATION: %v holds %d floats and the source's third is %d", c.role, len(got), w)
			continue
		}
		for j := range got {
			if got[j] != qkv[c.from+j] {
				t.Errorf("VIOLATION: %v element %d is %v and the source's row %d is %v (cut %d of three)",
					c.role, j, got[j], c.from+j, qkv[c.from+j], i)
				break
			}
		}
	}

	// The patch convolution is the source's two temporal planes ADDED, read
	// as a matrix: a still picture feeds both, and x*W0 + x*W1 = x*(W0+W1),
	// so the container holds one plane's worth of floats and each is the sum
	// of the two the source gives. Concatenating them instead leaves a matrix
	// twice as wide as the patch gather's row, which the engine zero-pads --
	// every picture then runs through plane 0 alone.
	pe, got := src["model.visual.patch_embed.proj.weight"], held(jlm.RoleVPatchEmbd)
	if 2*len(got) != len(pe) {
		t.Fatalf("VIOLATION: the patch convolution holds %d floats and the source's two planes %d",
			len(got), len(pe))
	}
	// The source is [out, channels, temporal, py, px] and the container
	// [out, channels*py*px], so element (o, c, k) of the matrix is the sum of
	// the source's (o, c, 0, k) and (o, c, 1, k).
	v := statedFor(f, jlm.ReadsPixels)
	p2 := int(uint32(v.Shape.Patch)) * int(uint32(v.Shape.Patch))
	perOut := len(got) / int(embdFor(f, jlm.ReadsPixels))
	if p2 == 0 || perOut == 0 || perOut%p2 != 0 {
		t.Fatalf("the patch convolution is %d floats over %d rows of patches of %d",
			len(got), embdFor(f, jlm.ReadsPixels), uint32(v.Shape.Patch))
	}
	for g := range got {
		o, rest := g/perOut, g%perOut
		c, k := rest/p2, rest%p2
		at := o*2*perOut + c*2*p2 + k
		if want := pe[at] + pe[at+p2]; got[g] != want {
			t.Errorf("VIOLATION: the patch convolution's element %d (row %d, channel %d, cell %d) is %v "+
				"and the source's two planes add to %v (%v + %v)", g, o, c, k, got[g], want, pe[at], pe[at+p2])
			break
		}
	}
}

// readSTFloats is every f32 tensor a safetensors file holds, by name: the
// source's own bytes, read without the converter, so a gate compares what it
// wrote against what it was given rather than against itself.
func readSTFloats(t *testing.T, path string) (map[string][]float32, error) {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	short := func() error { return fmt.Errorf("convert: the safetensors file ends inside its header") }
	if len(b) < 8 {
		return nil, short()
	}
	n := binary.LittleEndian.Uint64(b[:8])
	if uint64(len(b)) < 8+n {
		return nil, short()
	}
	var head map[string]struct {
		DType   string  `json:"dtype"`
		Shape   []int64 `json:"shape"`
		Offsets []int64 `json:"data_offsets"`
	}
	if err := json.Unmarshal(b[8:8+n], &head); err != nil {
		return nil, err
	}
	out := map[string][]float32{}
	for name, e := range head {
		if e.DType != "F32" || len(e.Offsets) != 2 {
			continue
		}
		raw := b[8+n+uint64(e.Offsets[0]) : 8+n+uint64(e.Offsets[1])]
		xs := make([]float32, len(raw)/4)
		for i := range xs {
			xs[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
		out[name] = xs
	}
	return out, nil
}

// TestTwoInventoriesShareBlockNumbers holds that a model's two inventories of
// weights -- the blocks a token runs and the blocks a picture runs -- both use
// block 0, and that what tells them apart is the inventory that binds them,
// not what their weights are called. A reader that asks the second question
// resolves one of the two to the other's bytes: same block, same shapes, and
// an answer from the wrong weights.
func TestTwoInventoriesShareBlockNumbers(t *testing.T) {
	dir := testmodels.Path("synth-hf-qwen35")
	if _, err := dirFiles(dir).read("config.json"); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
	}
	dst := filepath.Join(t.TempDir(), "two.jlm")
	if _, err := FromSafetensors(dir, dst, jlm.Fingerprint{Host: "test"}); err != nil {
		t.Fatal(err)
	}
	f, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	var tokens, other []*jlm.Entry
	for i := range f.Entries() {
		e := &f.Entries()[i]
		if e.Block != 0 {
			continue
		}
		switch e.Owner {
		case jlm.OwnerTokens:
			tokens = append(tokens, e)
		case jlm.OwnerOther:
			other = append(other, e)
		}
	}
	if len(tokens) == 0 || len(other) == 0 {
		t.Fatalf("VIOLATION: block 0 is held by %d of the token blocks' tensors and %d of the others'; "+
			"this gate needs both inventories to prove they are told apart", len(tokens), len(other))
	}
	t.Logf("block 0 holds %d of the token blocks' tensors and %d of the other blocks'", len(tokens), len(other))

	// Their pages are different, which is what the inventory decides: the
	// second array's follow the first's.
	for _, a := range tokens {
		for _, b := range other {
			if f.BlockOf(a) == f.BlockOf(b) {
				t.Fatalf("VIOLATION: %v and %v are both page %d; the two inventories' block 0 is one page",
					a.Role, b.Role, f.BlockOf(a))
			}
		}
	}
	if got, want := f.BlockOf(other[0]), f.TextPages(); got < want {
		t.Errorf("VIOLATION: the other blocks' page %d is inside the token blocks' %d pages", got, want)
	}
}

// TestThePictureRunCarriesItsBlocksGraphs holds that the graphs the statement
// builds for a picture's blocks are in the container, one named per block the
// run covers, and that each decodes at the block's place in the model's block
// space. A statement that is built and not written is a statement nothing
// reads, and a run that names fewer graphs than it covers blocks is a
// container that is wrong rather than one to be built some other way.
func TestThePictureRunCarriesItsBlocksGraphs(t *testing.T) {
	dir := testmodels.Path("synth-hf-qwen35")
	if _, err := dirFiles(dir).read("config.json"); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v -- this gate proved nothing", err)
	}
	dst := filepath.Join(t.TempDir(), "runs.jlm")
	if _, err := FromSafetensors(dir, dst, jlm.Fingerprint{Host: "test"}); err != nil {
		t.Fatal(err)
	}
	f, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	var pic *jlm.BlockRun
	for _, r := range f.BlockRuns() {
		if r.Use == jlm.UseReads && r.Decodes() == jlm.ReadsPixels {
			pic = &r
		}
	}
	if pic == nil {
		t.Fatal("VIOLATION: the container states no run that reads a picture")
	}
	if pic.Graphs == nil {
		t.Fatal("VIOLATION: the picture's run names no graphs for the blocks it covers")
	}
	if got, want := len(pic.Graphs.Of), int(pic.Blocks); got != want {
		t.Fatalf("VIOLATION: the picture's run covers %d blocks and names %d graphs", want, got)
	}
	if len(pic.Graphs.Graphs) == 0 {
		t.Fatal("VIOLATION: the picture's run names graphs and holds none")
	}
	for j := range pic.Graphs.Of {
		enc := pic.Graphs.Graph(j)
		if enc == "" {
			t.Fatalf("VIOLATION: the picture's block %d names a graph the run does not hold", j)
		}
		at := f.TextSpace() + int(pic.First) + j
		g, err := graph.DecodeUnverified([]byte(enc), at)
		if err != nil {
			t.Fatalf("the picture's block %d: %v", j, err)
		}
		if g.Block != at {
			t.Errorf("VIOLATION: the picture's block %d decodes as block %d of the model, wants %d", j, g.Block, at)
		}
		if len(g.Ops) == 0 {
			t.Errorf("VIOLATION: the picture's block %d states no ops", j)
		}
	}
	t.Logf("the picture's run covers %d blocks and names %d graphs of %d distinct",
		pic.Blocks, len(pic.Graphs.Of), len(pic.Graphs.Graphs))
}
