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

	runs := stagedIn(f)
	var pic *blockRun
	for i := range runs {
		if runs[i].decodes() == readsPixels {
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
	}{{jlm.RolePatchEmbd, false}, {jlm.RolePatchPosEmbd, false}, {roleVAttnQ, true}, {roleVAttnK, true},
		{roleVAttnV, true}, {roleVAttnOut, true}, {roleVFC1, true}, {roleVFC2, true},
		{jlm.RolePatchOutNorm, false}, {jlm.RoleProj, false}} {
		e := pictureEntry(f, pic, want.role)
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

	pic := runFor(f, readsPixels)
	held := func(r jlm.Role) []float32 {
		if e := pictureEntry(f, &pic, r); e != nil {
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
	}{{roleVAttnQ, 0}, {roleVAttnK, w}, {roleVAttnV, 2 * w}} {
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
	pe, got := src["model.visual.patch_embed.proj.weight"], held(jlm.RolePatchEmbd)
	if 2*len(got) != len(pe) {
		t.Fatalf("VIOLATION: the patch convolution holds %d floats and the source's two planes %d",
			len(got), len(pe))
	}
	// The source is [out, channels, temporal, py, px] and the container
	// [out, channels*py*px], so element (o, c, k) of the matrix is the sum of
	// the source's (o, c, 0, k) and (o, c, 1, k).
	v := statedFor(f, readsPixels)
	p2 := int(uint32(v.Shape.Patch)) * int(uint32(v.Shape.Patch))
	perOut := len(got) / int(embdFor(f, readsPixels))
	if p2 == 0 || perOut == 0 || perOut%p2 != 0 {
		t.Fatalf("the patch convolution is %d floats over %d rows of patches of %d",
			len(got), embdFor(f, readsPixels), uint32(v.Shape.Patch))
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

// TestThePictureBlocksTakeBlocksOfTheirOwn holds that the blocks a picture
// runs are blocks of the one block space, after the blocks that keep a
// history: the picture's first block is never block 0, its weights are its
// own page's, and a tensor of the picture's blocks and one of the token
// blocks of the same role are told apart by the block they name, never by
// what their weights are called.
func TestThePictureBlocksTakeBlocksOfTheirOwn(t *testing.T) {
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
	pic := runFor(f, readsPixels)
	hist := f.Config().HistoryBlocks()
	if pic.Blocks == 0 || int(pic.First) < hist {
		t.Fatalf("VIOLATION: the picture's %d blocks begin at %d, inside the %d blocks keeping a history",
			pic.Blocks, pic.First, hist)
	}
	var tok *jlm.Entry
	for b := 0; b < hist && tok == nil; b++ {
		tok, _ = f.Find(jlm.RoleAttnQ, int32(f.PageOf(b)), -1)
	}
	if tok == nil {
		t.Fatal("no token block has a query")
	}
	own, ok := f.Find(jlm.RoleAttnQ, int32(f.PageOf(int(pic.First))), -1)
	if !ok {
		t.Fatalf("the picture's first block %d has no query: its weights bind another role", pic.First)
	}
	if f.BlockOf(tok) == f.BlockOf(own) {
		t.Fatalf("VIOLATION: a token block's query and the picture's are both page %d", f.BlockOf(tok))
	}
	for i := range f.Entries() {
		e := &f.Entries()[i]
		if e.Block >= 0 && !e.Role.Expanded() && f.BlockOf(e) != f.PageOf(int(e.Block)) {
			t.Errorf("VIOLATION: %v of block %d is on page %d, not its block's %d", e.Role, e.Block, f.BlockOf(e), f.PageOf(int(e.Block)))
		}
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

	var pic *blockRun
	for _, r := range stagedIn(f) {
		if r.decodes() == readsPixels {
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
		enc := pic.Graphs.Block(j)
		if enc == "" {
			t.Fatalf("VIOLATION: the picture's block %d names a graph the run does not hold", j)
		}
		at := int(pic.First) + j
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

// pictureEntry is the tensor of staging role r the picture's blocks hold: a
// block's role is written as the block role it is (blockRole), on one of
// the picture's pages; any other is the input's own, on no page.
func pictureEntry(f *jlm.File, pic *blockRun, r jlm.Role) *jlm.Entry {
	to := blockRole(r)
	pages := map[int32]bool{}
	for j := range pic.Blocks {
		pages[int32(f.PageOf(int(pic.First+j)))] = true
	}
	for i := range f.Entries() {
		e := &f.Entries()[i]
		if e.Role == to && (to == r || pages[e.Block]) {
			return e
		}
	}
	return nil
}
