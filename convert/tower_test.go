package convert

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"unsafe"

	"github.com/jitllm/jitllm/convert/gguf"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/tok"
)

// TestSmolVLMStatesItsTower converts SmolVLM-256M's two files and holds the
// container's stated tower (jlm.Statement) to what the converter knows of
// idefics3: it validates, every weight its programs bind is a tensor of the
// container, its square and patch grid are the tower's, its shuffle the
// file's; the picture cut as Idefics3's processor cuts it (long_tiles, the
// longer side to four squares, its "\n\n" one token of this vocabulary)
// and resized by torchvision's Lanczos; the head writing its markers
// (a marker gather) from a table whose rows are the text table's rows of
// Idefics3Processor's tokens, and none around the span. The record read
// back from the file is the one the conversion stated.
// statedSteps records each picture step the tower's stater writes, before
// the converter states the geometry from them and lowers them.
func statedSteps(steps *[]jlm.PreStep) Option {
	return WithPictureStep(func(s *jlm.PreStep) { *steps = append(*steps, *s) })
}

func TestSmolVLMStatesItsTower(t *testing.T) {
	src := testmodels.Path("SmolVLM-256M-Instruct-Q8_0.gguf")
	mm := testmodels.Path("mmproj-SmolVLM-256M-Instruct-Q8_0.gguf")
	for _, p := range []string{src, mm} {
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "MODEL MISSING: %v (see docs/testing.md) -- this gate proved nothing", err)
		}
	}
	dst := filepath.Join(t.TempDir(), "smolvlm.jlm")
	var steps []jlm.PreStep
	if _, err := FromGGUFs(src, mm, dst, jlm.Fingerprint{Writer: "gate"}, statedSteps(&steps)); err != nil {
		t.Fatal(err)
	}
	f, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	v := statedFor(f, jlm.ReadsPixels)
	if v == nil {
		t.Fatal("the container states no tower")
	}
	tw, gs := v, tableFor(f, jlm.ReadsPixels)
	if err := tw.Valid(); err != nil {
		t.Fatal(err)
	}
	for _, r := range storedRoles(t, tw, gs) {
		if !f.Has(r, jlm.DenseBlock, -1) {
			t.Errorf("the tower binds %v, which the container does not hold", r)
		}
	}
	side := int32((v.Side * uint32(v.Shape.Patch)))
	if got := tw.Pre[0].Ints; got[0] != side || got[1] != side || jlm.Filter(got[2]) != jlm.FilterPILLanczos ||
		jlm.Precision(got[3]) != jlm.PrecTorch {
		t.Errorf("the picture is resized as %v, want the tower's %d square by torchvision's Lanczos", got, side)
	}
	// The picture's steps come first, then the video frames': a frame's
	// longer side goes to the picture's longest edge too, then the frame is
	// one square at the tower's size.
	var cuts [][]int32
	for _, s := range steps {
		if s.Kind == kindOf(t, "long_tiles") {
			cuts = append(cuts, s.Ints)
		}
	}
	if want := [][]int32{{4 * side, 1, smolvlmGrid, 0}, {4 * side, 1, smolvlmGrid, 1}}; !reflect.DeepEqual(cuts, want) ||
		tw.Geometry == nil {
		t.Errorf("the cuts are %v (geometry %v), want the picture's and a frame's longer side to %d, a frame one square, a double newline of one token, a grid of %d",
			cuts, tw.Geometry != nil, 4*side, smolvlmGrid)
	}
	if g := tw.Geometry; g != nil && len(g.Stages) != 2 {
		t.Errorf("the picture is resized in %d stages before its cut, want the processor's two", len(g.Stages))
	}
	if v := tw.Video; v == nil || v.Frames == nil || len(v.Frames.Stages) != 1 {
		t.Error("a frame is not resized once before its square, as SmolVLMVideoProcessor resizes it")
	}
	if got := int32(tw.Shape.Patch); got != int32(uint32(v.Shape.Patch)) {
		t.Errorf("patches of %d, want the tower's %d", got, uint32(v.Shape.Patch))
	}
	shuffle := fileScale(t, mm, 0)
	if got := storedAttrs(t, gs.Head(), "regroup"); shuffle < 2 || got.Span != shuffle {
		t.Errorf("the head regroups by %d, want the file's shuffle of %d", got.Span, shuffle)
	}
	rasterRows(t, tw)
	if got := tw.Shape.Marks; got != 4 {
		t.Errorf("the head writes %d marker rows, want the markers' runs of at most 3 before and 1 after", got)
	}
	if len(tw.Span.Before) != 0 || len(tw.Span.After) != 0 {
		t.Errorf("markers %v / %v around the span, want the head's alone", tw.Span.Before, tw.Span.After)
	}
	voc, err := tok.New(f.Vocab())
	if err != nil {
		t.Fatal(err)
	}
	// A special token decodes to nothing, so each marker is held to the id
	// its piece looks up, and the table's row to that id's text row.
	names := []string{"\n", "\n\n", "<fake_token_around_image>", "<global-img>"}
	for r := range smolvlmGrid {
		for c := range smolvlmGrid {
			names = append(names, "<fake_token_around_image>", fmt.Sprintf("<row_%d_col_%d>", r+1, c+1))
		}
	}
	gf, err := gguf.Open(src)
	if err != nil {
		t.Fatal(err)
	}
	defer gf.Close()
	vf, err := gguf.Open(mm)
	if err != nil {
		t.Fatal(err)
	}
	defer vf.Close()
	s, err := buildGGUF(gf, vf, src, mm, options{})
	if err != nil {
		t.Fatal(err)
	}
	var table []float32
	for i := range s.Tensors {
		if e := &s.Tensors[i]; e.Role == jlm.RoleVTileMarks {
			b, err := e.Bytes()
			if err != nil {
				t.Fatal(err)
			}
			table = unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4)
		}
	}
	k := int(s.Config.NEmbd)
	if len(table) != len(names)*k {
		t.Fatalf("a marker table of %d values, want %d rows of %d", len(table), len(names), k)
	}
	for i, p := range names {
		id, ok := voc.ID(p)
		if !ok {
			t.Fatalf("%q is no token of SmolVLM's vocabulary", p)
		}
		row, err := tokenRow(s, int(id))
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(table[i*k:(i+1)*k], row) {
			t.Errorf("marker row %d is not %q's text row (token %d)", i+1, p, id)
		}
	}
	t.Logf("%d steps, %d entry ops, %d head ops, %d weights bound, %d marker rows",
		len(tw.Pre), len(storedKinds(t, gs.Entry())), len(storedKinds(t, gs.Head())), len(names), len(names))
}

// TestGemma3StatesItsTower converts Gemma 3 4B's two files and holds the
// stated tower to Gemma3ImageProcessor and the projector: Pillow's BILINEAR
// resize to the tower's square, SigLIP's patches, the post-norm, a pool of
// the file's scale, the soft-embedding RMS norm and the input projection;
// every bound weight a tensor of the container; the picture written as
// Gemma3Processor writes it, its rows attending both ways.
func TestGemma3StatesItsTower(t *testing.T) {
	src := testmodels.Path("gemma-3-4b-it-Q4_K_M.gguf")
	mm := testmodels.Path("vlm/mmproj-gemma-3-4b-it-f16.gguf")
	for _, p := range []string{src, mm} {
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "MODEL MISSING: %v (see docs/testing.md) -- this gate proved nothing", err)
		}
	}
	dst := filepath.Join(t.TempDir(), "gemma3.jlm")
	if _, err := FromGGUFs(src, mm, dst, jlm.Fingerprint{Writer: "gate"}); err != nil {
		t.Fatal(err)
	}
	f, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	v := statedFor(f, jlm.ReadsPixels)
	if v == nil {
		t.Fatal("the container states no tower")
	}
	tw, gs := v, tableFor(f, jlm.ReadsPixels)
	if err := tw.Valid(); err != nil {
		t.Fatal(err)
	}
	for _, r := range storedRoles(t, tw, gs) {
		if !f.Has(r, jlm.DenseBlock, -1) {
			t.Errorf("the tower binds %v, which the container does not hold", r)
		}
	}
	if got := tw.Pre[0].Ints; got[0] != int32((v.Side*uint32(v.Shape.Patch))) || got[1] != int32((v.Side*uint32(v.Shape.Patch))) ||
		jlm.Filter(got[2]) != jlm.FilterPILBilinear || jlm.Precision(got[3]) != jlm.PrecPIL {
		t.Errorf("the picture is resized by %v, want Pillow's bilinear to the tower's %d square", got, (v.Side * uint32(v.Shape.Patch)))
	}
	codes := storedKinds(t, gs.Head())
	// A pool is a regroup of the grid's rows, a slice per slot, their sum
	// and a scale: the head's ops are those, not a step called "pool".
	pool := fileScale(t, mm, 4)
	if want := 4 + 2*pool*pool; len(codes) != want || codes[0] != "layer_norm" || codes[1] != "regroup" {
		t.Errorf("the head is %v, want a norm, a pool of %d and a norm and a projection", codes, pool)
	}
	if got := storedAttrs(t, gs.Head(), "regroup"); got.Span != pool || pool != 4 {
		t.Errorf("a pool of %d over the file's %d, want 4", got.Span, pool)
	}
	rasterRows(t, tw)
	if s := tw.Span; s.BeforeText != "\n\n<start_of_image>" || s.AfterText != "<end_of_image>\n\n" || !s.Bidir ||
		len(s.Before) != 0 || len(s.After) != 0 {
		t.Errorf("the picture's span is %+v, want Gemma3Processor's text and rows attending both ways", s)
	}
	if (v.Side*uint32(v.Shape.Patch)) != 896 || uint32(v.Shape.Patch) != 14 || outFor(f, jlm.ReadsPixels) != 2560 {
		t.Errorf("a %d square of %d patches into %d, want 896, 14 and 2560", (v.Side * uint32(v.Shape.Patch)), uint32(v.Shape.Patch), outFor(f, jlm.ReadsPixels))
	}
}

// TestLlavaStatesItsTower converts llava-phi-3-mini's two files and holds the
// stated tower to CLIPImageProcessor and LlavaForConditionalGeneration:
// Pillow's BICUBIC resize of the shorter side to the tower's square and its
// centre cropped, CLIP's patches after a class row and the pre-norm, the
// file's 23 blocks, the class row dropped and the two-layer projector with
// transformers' exact GELU; every bound weight a tensor of the container;
// the picture the processor's "<image>" then a newline.
func TestLlavaStatesItsTower(t *testing.T) {
	src := testmodels.Path("llava-phi-3-mini-int4.gguf")
	mm := testmodels.Path("llava-phi-3-mini-mmproj-f16.gguf")
	for _, p := range []string{src, mm} {
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "MODEL MISSING: %v (see docs/testing.md) -- this gate proved nothing", err)
		}
	}
	dst := filepath.Join(t.TempDir(), "llava.jlm")
	var stated []jlm.PreStep
	if _, err := FromGGUFs(src, mm, dst, jlm.Fingerprint{Writer: "gate"}, statedSteps(&stated)); err != nil {
		t.Fatal(err)
	}
	f, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	v := statedFor(f, jlm.ReadsPixels)
	if v == nil {
		t.Fatal("the container states no tower")
	}
	tw, gs := v, tableFor(f, jlm.ReadsPixels)
	if err := tw.Valid(); err != nil {
		t.Fatal(err)
	}
	for _, r := range storedRoles(t, tw, gs) {
		if !f.Has(r, jlm.DenseBlock, -1) {
			t.Errorf("the tower binds %v, which the container does not hold", r)
		}
	}
	if len(stated) != 3 || stated[0].Kind != kindOf(t, "resize_short") || stated[1].Kind != kindOf(t, "center_crop") ||
		stated[0].Ints[0] != 336 || jlm.Filter(stated[0].Ints[1]) != jlm.FilterPILBicubic ||
		stated[1].Ints[0] != 336 || stated[1].Ints[1] != 336 {
		t.Errorf("the processor's steps are %+v, want Pillow's bicubic of the shorter side to 336 and its 336 centre", stated)
	}
	if len(tw.Pre) != 2 || tw.Pre[0].Kind != jlm.PreResize || tw.Pre[0].Ints[0] != 336 || tw.Pre[0].Ints[1] != 336 ||
		jlm.Filter(tw.Pre[0].Ints[2]) != jlm.FilterPILBicubic || tw.Geometry == nil {
		t.Errorf("the container's steps are %+v, want Pillow's bicubic onto the 336 window, the geometry stated", tw.Pre)
	}
	entry := storedKinds(t, gs.Entry())
	head := storedKinds(t, gs.Head())
	if want := []string{"patchify", "matvec", "gather_rows", "embed", "add", "layer_norm"}; !reflect.DeepEqual(entry, want) {
		t.Errorf("the entry is %v, want %v", entry, want)
	}
	if want := []string{"gather_rows", "matvec", "expr", "matvec"}; !reflect.DeepEqual(head, want) {
		t.Errorf("the head is %v, want %v", head, want)
	}
	if tw.Shape.Lead != 1 || storedAttrs(t, gs.Entry(), "patchify").Offset != 1 {
		t.Errorf("a class row of %d before the grid, the patchify offset by %d; want one of each",
			tw.Shape.Lead, storedAttrs(t, gs.Entry(), "patchify").Offset)
	}
	// The activation is what the block STATES, so the gate compares the
	// stated expression against quick-GELU's, not a flag beside it.
	quick, qerr := jlm.FlaggedActivation(jlm.FlagQuickGELU, false)
	if blocksFor(f, jlm.ReadsPixels) != 23 || qerr != nil || !reflect.DeepEqual(runFor(f, jlm.ReadsPixels).Act, quick) {
		t.Errorf("%d blocks, the activation %+v; want the file's 23 under CLIP's quick-GELU %+v",
			blocksFor(f, jlm.ReadsPixels), runFor(f, jlm.ReadsPixels).Act, quick)
	}
	if s := tw.Span; s.Mark != "<image>\n" || s.AfterText != "\n" || s.Bidir {
		t.Errorf("the picture's span is %+v, want the processor's \"<image>\" and its newline", s)
	}
}

// TestInternVLTilesAreTheFiles holds InternVL's tiling step to the bounds
// the file states rather than the reference's defaults: the same two files,
// their bounds moved to 2..6, cut into between 2 and 6 tiles.
func TestInternVLTilesAreTheFiles(t *testing.T) {
	src := testmodels.Path("vlm/InternVL3-1B-Instruct-Q8_0.gguf")
	mm := testmodels.Path("vlm/mmproj-InternVL3-1B-Instruct-Q8_0.gguf")
	for _, p := range []string{src, mm} {
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "MODEL MISSING: %v (see docs/testing.md) -- this gate proved nothing", err)
		}
	}
	gf, err := gguf.Open(src)
	if err != nil {
		t.Fatal(err)
	}
	defer gf.Close()
	vf, err := gguf.Open(mm)
	if err != nil {
		t.Fatal(err)
	}
	defer vf.Close()
	s, err := buildGGUF(gf, vf, src, mm, options{})
	if err != nil {
		t.Fatal(err)
	}
	s.front.MinTiles, s.front.MaxTiles = 2, 6
	lt, by, err := libraryTower(s.front.Projector, nil)
	if err != nil || lt == nil {
		t.Fatalf("the library states no %v tower: %v", s.front.Projector, err)
	}
	tw, err := lt.state(by, s, ggufKeys(vf), 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(tw.Pre) == 0 || tw.Pre[0].Kind != kindOf(t, "tile") || !reflect.DeepEqual(tw.Pre[0].Ints, []int32{2, 6, 1}) {
		t.Errorf("the tiling step is %+v, want 2 to 6 tiles and a thumbnail", tw.Pre)
	}
}

// TestInternVLStatesItsTower converts InternVL3-1B's two files and holds the
// stated tower to the reference's load_image and InternVLChatModel: between
// 1 and 12 tiles and a thumbnail, Pillow's bicubic to the tower's square;
// InternViT's patches after a class row (the class embedding read as the
// vector it is); the class row dropped, the 2x2 shuffle, mlp1's LayerNorm
// at nn.LayerNorm's epsilon, its two matrices with the exact GELU, which the
// blocks use too; every bound weight a tensor of the container; the picture
// between <img> and </img>.
func TestInternVLStatesItsTower(t *testing.T) {
	src := testmodels.Path("vlm/InternVL3-1B-Instruct-Q8_0.gguf")
	mm := testmodels.Path("vlm/mmproj-InternVL3-1B-Instruct-Q8_0.gguf")
	for _, p := range []string{src, mm} {
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "MODEL MISSING: %v (see docs/testing.md) -- this gate proved nothing", err)
		}
	}
	dst := filepath.Join(t.TempDir(), "internvl.jlm")
	var stated []jlm.PreStep
	if _, err := FromGGUFs(src, mm, dst, jlm.Fingerprint{Writer: "gate"}, statedSteps(&stated)); err != nil {
		t.Fatal(err)
	}
	f, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	v := statedFor(f, jlm.ReadsPixels)
	if v == nil {
		t.Fatal("the container states no tower")
	}
	tw, gs := v, tableFor(f, jlm.ReadsPixels)
	if err := tw.Valid(); err != nil {
		t.Fatal(err)
	}
	for _, r := range storedRoles(t, tw, gs) {
		if !f.Has(r, jlm.DenseBlock, -1) {
			t.Errorf("the tower binds %v, which the container does not hold", r)
		}
	}
	if len(stated) != 3 || stated[0].Kind != kindOf(t, "tile") || !reflect.DeepEqual(stated[0].Ints, []int32{1, 12, 1}) ||
		stated[1].Ints[0] != 448 || jlm.Filter(stated[1].Ints[2]) != jlm.FilterPILBicubic {
		t.Errorf("the processor's steps are %+v, want 1 to 12 tiles and a thumbnail, Pillow's bicubic to 448", stated)
	}
	if len(tw.Pre) != 2 || tw.Pre[0].Kind != jlm.PreResize || tw.Pre[0].Ints[0] != 448 || tw.Geometry == nil {
		t.Errorf("the container's steps are %+v, want each tile resized to 448, the geometry stated", tw.Pre)
	}
	head := storedKinds(t, gs.Head())
	if want := []string{"gather_rows", "regroup", "layer_norm", "matvec", "expr", "matvec"}; !reflect.DeepEqual(head, want) {
		t.Errorf("the head is %v, want %v", head, want)
	}
	if op := storedAttrs(t, gs.Head(), "regroup"); op.Span != 2 {
		t.Errorf("a shuffle by %d, want the file's 2", op.Span)
	}
	if op := storedAttrs(t, gs.Head(), "layer_norm"); op.Eps != 1e-5 {
		t.Errorf("a norm at %v, want the reference's 1e-5", op.Eps)
	}
	var erf jlm.ExprBuilder
	erf.GELUErf(jlm.Operand(0))
	if !reflect.DeepEqual(runFor(f, jlm.ReadsPixels).Act.Terms, erf.T) {
		t.Errorf("the blocks' activation is %+v, want the exact GELU", runFor(f, jlm.ReadsPixels).Act)
	}
	voc, err := tok.New(f.Vocab())
	if err != nil {
		t.Fatal(err)
	}
	img, _ := voc.ID("<img>")
	end, _ := voc.ID("</img>")
	if s := tw.Span; !reflect.DeepEqual(s.Before, []int32{img}) || !reflect.DeepEqual(s.After, []int32{end}) ||
		s.Mark != "<image>\n" || s.AfterText != "\n" {
		t.Errorf("the picture's span is %+v, want <img> (%d) and </img> (%d) for the chat's \"<image>\"", s, img, end)
	}
	vid := tw.Video
	if vid == nil || !vid.AsPictures() {
		t.Fatalf("the video reads %+v, want every frame as a picture", vid)
	}
	s, err := model.SampleVideo(vid, 3, 30)
	if err != nil {
		t.Fatal(err)
	}
	want := fmt.Sprintf("Frame1: [%d]{0}[%d]\nFrame2: [%d]{1}[%d]\nFrame3: [%d]{2}[%d]", img, end, img, end, img, end)
	if got := layoutOf(t, vid, s); !reflect.DeepEqual(s.Frames, []int{0, 1, 2}) || got != want {
		t.Errorf("a video of three frames samples %v and reads %q, want every frame and %q", s.Frames, got, want)
	}
}

// TestQwen2VLStatesItsTower converts synth-qwen2vl's two files
// (scripts/qwenvlgold.py) and holds the stated tower to Qwen2-VL's: a resize
// to the picture's own size in multiples of a merge window, within the
// processor class's bounds; the patches in the windows' order through the
// one matrix; the blocks' rotary over the grid, half a head's pairs a
// patch's row and half its column; the merger's LayerNorm, the fold of each
// window, the two matrices with the exact GELU between; and the picture
// between the vision markers, its grid the text model's over the merge.
func TestQwen2VLStatesItsTower(t *testing.T) {
	src := testmodels.Path("synth-qwen2vl.gguf")
	mm := testmodels.Path("mmproj-synth-qwen2vl.gguf")
	for _, p := range []string{src, mm} {
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "MODEL MISSING: %v (run scripts/qwenvlgold.py synth-qwen2vl) -- this gate proved nothing", err)
		}
	}
	dst := filepath.Join(t.TempDir(), "qwen2vl.jlm")
	var stated []jlm.PreStep
	if _, err := FromGGUFs(src, mm, dst, jlm.Fingerprint{Writer: "gate"}, statedSteps(&stated)); err != nil {
		t.Fatal(err)
	}
	f, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	v := statedFor(f, jlm.ReadsPixels)
	if v == nil {
		t.Fatal("the container states no tower")
	}
	tw, gs := v, tableFor(f, jlm.ReadsPixels)
	if err := tw.Valid(); err != nil {
		t.Fatal(err)
	}
	for _, r := range storedRoles(t, tw, gs) {
		if !f.Has(r, jlm.DenseBlock, -1) {
			t.Errorf("the tower binds %v, which the container does not hold", r)
		}
	}
	if len(stated) < 2 || stated[0].Kind != kindOf(t, "smart_resize") ||
		!reflect.DeepEqual(stated[0].Ints, []int32{28, 56 * 56, 28 * 28 * 1280, int32(jlm.FilterPILBicubic), int32(jlm.PrecPIL)}) {
		t.Errorf("the processor's steps are %+v, want a size of its own in 28s within 56^2 and 28^2*1280, Pillow's bicubic", stated)
	}
	if len(tw.Pre) != 2 || tw.Pre[0].Kind != jlm.PreResizeLive || tw.Geometry == nil ||
		!reflect.DeepEqual(tw.Pre[0].Ints, []int32{int32(jlm.FilterPILBicubic), int32(jlm.PrecPIL)}) {
		t.Errorf("the container's steps are %+v, want Pillow's bicubic to each square's own size, the geometry stated", tw.Pre)
	}
	if op := storedAttrs(t, gs.Entry(), "patchify"); op.Span != 14 || op.Width != 2 || op.Offset != 0 {
		t.Errorf("the patches are %+v, want 14 a side in 2x2 windows' order", op)
	}
	hd := embdFor(f, jlm.ReadsPixels) / runFor(f, jlm.ReadsPixels).NHead
	if r := runFor(f, jlm.ReadsPixels).Rope; r.Base != 10000 || r.Dim != int32(hd/2) || !r.Neox ||
		!reflect.DeepEqual(r.Runs, []jlm.StatedRopeRun{{Pairs: int32(hd / 4)}, {Pairs: int32(hd / 4), Axis: 1}}) {
		t.Errorf("the blocks' rotary is %+v, want NEOX at 10000 over %d, %d pairs the row's and %d the column's", r, hd/2, hd/4, hd/4)
	}
	head := storedKinds(t, gs.Head())
	if want := []string{"layer_norm", "fold", "matvec", "expr", "matvec"}; !reflect.DeepEqual(head, want) {
		t.Errorf("the head is %v, want %v", head, want)
	}
	if op := storedAttrs(t, gs.Head(), "fold"); op.Span != 4 {
		t.Errorf("a fold of %d rows, want a 2x2 window's 4", op.Span)
	}
	var quick jlm.ExprBuilder
	quick.QuickGELU(jlm.Operand(0))
	if !reflect.DeepEqual(runFor(f, jlm.ReadsPixels).Act.Terms, quick.T) {
		t.Errorf("the blocks' activation is %+v, want quick_gelu", runFor(f, jlm.ReadsPixels).Act)
	}
	voc, err := tok.New(f.Vocab())
	if err != nil {
		t.Fatal(err)
	}
	vs, _ := voc.ID("<|vision_start|>")
	ve, _ := voc.ID("<|vision_end|>")
	if s := tw.Span; !reflect.DeepEqual(s.Before, []int32{vs}) || !reflect.DeepEqual(s.After, []int32{ve}) ||
		s.Mark != "<|vision_start|><|image_pad|><|vision_end|>" || s.GridDiv != 2 || s.Bidir {
		t.Errorf("the picture's span is %+v, want <|vision_start|> (%d) and <|vision_end|> (%d), a grid over 2", s, vs, ve)
	}
}

// TestQwen25VLStatesItsTower converts synth-qwen25vl's two files and holds
// the stated tower to Qwen2.5-VL's on top of Qwen2-VL's: RMSNorm blocks with
// a gated SiLU MLP, windows of window_size pixels (112, 8 patches) that
// every block but each n_wa_pattern'th attends inside, the merger's
// RMSNorm, and the head's rows put back in raster order.
func TestQwen25VLStatesItsTower(t *testing.T) {
	src := testmodels.Path("synth-qwen25vl.gguf")
	mm := testmodels.Path("mmproj-synth-qwen25vl.gguf")
	for _, p := range []string{src, mm} {
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "MODEL MISSING: %v (run scripts/qwenvlgold.py synth-qwen25vl) -- this gate proved nothing", err)
		}
	}
	dst := filepath.Join(t.TempDir(), "qwen25vl.jlm")
	if _, err := FromGGUFs(src, mm, dst, jlm.Fingerprint{Writer: "gate"}); err != nil {
		t.Fatal(err)
	}
	f, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	v := statedFor(f, jlm.ReadsPixels)
	if v == nil {
		t.Fatal("the container states no tower")
	}
	tw, gs := v, tableFor(f, jlm.ReadsPixels)
	if err := tw.Valid(); err != nil {
		t.Fatal(err)
	}
	for _, r := range storedRoles(t, tw, gs) {
		if !f.Has(r, jlm.DenseBlock, -1) {
			t.Errorf("the tower binds %v, which the container does not hold", r)
		}
	}
	if b := runFor(f, jlm.ReadsPixels); b.Norm != jlm.NormRMS || b.Window != 8 || !reflect.DeepEqual(b.Full, []int32{1, 3}) {
		t.Errorf("the blocks are norm %v, windows of %d, whole-picture blocks %v; want RMSNorm, 8 and [1 3]", b.Norm, b.Window, b.Full)
	}
	var silu jlm.ExprBuilder
	silu.Fn(jlm.FnMul, silu.SiLU(jlm.Operand(0)), jlm.Operand(1))
	if !reflect.DeepEqual(runFor(f, jlm.ReadsPixels).Act.Terms, silu.T) {
		t.Errorf("the blocks' activation is %+v, want the gated SiLU", runFor(f, jlm.ReadsPixels).Act)
	}
	head := storedKinds(t, gs.Head())
	if want := []string{"norm", "fold", "matvec", "expr", "matvec", "gather_rows"}; !reflect.DeepEqual(head, want) {
		t.Errorf("the head is %v, want %v", head, want)
	} else if got := storedAttrs(t, gs.Head(), "gather_rows"); !reflect.DeepEqual(got, graph.UntileRows(2, 4)) {
		t.Errorf("the head's last op is %+v, want the 2x2 merge windows of 4x4 windows untiled", got)
	}
	if op := storedAttrs(t, gs.Entry(), "patchify"); op.Width != 2 {
		t.Errorf("the patches are %+v, want 2x2 windows' order", op)
	}
}

// TestQwen35VLStatesItsTower converts Qwen3.5-VL's fixture, whose tower is
// Qwen3-VL's with no deepstack taps, and reads its statement back: the
// published processor's bounds, the patches through their biased matrix
// plus the 8x8 learned table resampled to the patch grid in the merge
// windows' order, LayerNorm blocks with the ungated GELU-tanh MLP, and
// Qwen2-VL's merger.
func TestQwen35VLStatesItsTower(t *testing.T) {
	src := testmodels.Path("synth-qwen35vl.gguf")
	mm := testmodels.Path("mmproj-synth-qwen35vl.gguf")
	for _, p := range []string{src, mm} {
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "MODEL MISSING: %v (run scripts/qwenvlgold.py synth-qwen35vl) -- this gate proved nothing", err)
		}
	}
	dst := filepath.Join(t.TempDir(), "qwen35vl.jlm")
	var stated []jlm.PreStep
	if _, err := FromGGUFs(src, mm, dst, jlm.Fingerprint{Writer: "gate"}, statedSteps(&stated)); err != nil {
		t.Fatal(err)
	}
	f, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	v := statedFor(f, jlm.ReadsPixels)
	if v == nil {
		t.Fatal("the container states no tower")
	}
	tw, gs := v, tableFor(f, jlm.ReadsPixels)
	if err := tw.Valid(); err != nil {
		t.Fatal(err)
	}
	for _, r := range storedRoles(t, tw, gs) {
		if !f.Has(r, jlm.DenseBlock, -1) {
			t.Errorf("the tower binds %v, which the container does not hold", r)
		}
	}
	if pre := stated[0]; pre.Kind != kindOf(t, "smart_resize") || pre.Ints[0] != 32 || pre.Ints[1] != 65536 || pre.Ints[2] != 16777216 {
		t.Errorf("the processor's resize is %+v, want merge windows of 32 pixels within [65536, 16777216]", pre)
	}
	if tw.Pre[0].Kind != jlm.PreResizeLive || tw.Geometry == nil {
		t.Errorf("the container's resize is %+v, want each square's own size, the geometry stated", tw.Pre[0])
	}
	entry := storedKinds(t, gs.Entry())
	if want := []string{"patchify", "matvec", "pos_resample", "add"}; !reflect.DeepEqual(entry, want) {
		t.Fatalf("the entry is %v, want %v", entry, want)
	}
	if op := storedAttrs(t, gs.Entry(), "pos_resample"); op.Span != 8 || op.Width != 2 ||
		op.Chain != graph.ChainAligned || op.Filter != graph.FilterLinear {
		t.Errorf("the table's resample is %+v, want 8 a side, aligned, linear, in 2x2 windows' order", op)
	}
	if n := storedWeights(t, gs.Entry(), "matvec"); n != 2 {
		t.Errorf("the patch matrix binds %d weights, want its bias too", n)
	}
	var gelu jlm.ExprBuilder
	gelu.GELUTanh(jlm.Operand(0))
	if b := runFor(f, jlm.ReadsPixels); b.Norm != jlm.NormLayer || b.Window != 0 || !reflect.DeepEqual(b.Act.Terms, gelu.T) {
		t.Errorf("the blocks are norm %v, windows of %d, activation %+v; want LayerNorm, none, the ungated GELU-tanh", b.Norm, b.Window, b.Act)
	}
	head := storedKinds(t, gs.Head())
	if want := []string{"layer_norm", "fold", "matvec", "expr", "matvec"}; !reflect.DeepEqual(head, want) {
		t.Errorf("the head is %v, want %v", head, want)
	}
}

// TestQwen3VLStatesItsTaps converts Qwen3-VL's fixture, whose tower taps
// blocks 0 and 2 (clip.vision.is_deepstack_layers), and reads the taps back:
// one a listed block, in order, each its block's rows through its own merger
// -- the merge window's patches one row, its LayerNorm, two matrices with
// the exact GELU between -- whose tensors the container holds at the
// block's index.
func TestQwen3VLStatesItsTaps(t *testing.T) {
	src := testmodels.Path("synth-qwen3vl.gguf")
	mm := testmodels.Path("mmproj-synth-qwen3vl.gguf")
	for _, p := range []string{src, mm} {
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "MODEL MISSING: %v (run scripts/qwenvlgold.py synth-qwen3vl) -- this gate proved nothing", err)
		}
	}
	dst := filepath.Join(t.TempDir(), "qwen3vl.jlm")
	if _, err := FromGGUFs(src, mm, dst, jlm.Fingerprint{Writer: "gate"}); err != nil {
		t.Fatal(err)
	}
	f, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	v := statedFor(f, jlm.ReadsPixels)
	if v == nil {
		t.Fatal("the container states no tower")
	}
	tw, gs := v, tableFor(f, jlm.ReadsPixels)
	if err := tw.Valid(); err != nil {
		t.Fatal(err)
	}
	var blocks []int32
	for _, tp := range tw.Taps {
		blocks = append(blocks, tp.Block)
	}
	if !reflect.DeepEqual(blocks, []int32{0, 2}) {
		t.Fatalf("the taps read blocks %v, want [0 2]", blocks)
	}
	var gelu jlm.ExprBuilder
	gelu.GELUErf(jlm.Operand(0))
	for ti, tp := range tw.Taps {
		g, err := graph.DecodeUnverified([]byte(gs.Tap(ti)), -1)
		if err != nil {
			t.Fatal(err)
		}
		for i := range g.Ops {
			for _, w := range g.Ops[i].Weight {
				if !f.Has(w.Role, jlm.DenseBlock, tp.Block) {
					t.Errorf("tap %d binds %v, which the container does not hold at its index", tp.Block, w.Role)
				}
			}
		}
		codes := storedKinds(t, gs.Tap(ti))
		if want := []string{"fold", "layer_norm", "matvec", "expr", "matvec"}; !reflect.DeepEqual(codes, want) {
			t.Errorf("tap %d is %v, want %v", tp.Block, codes, want)
		}
		if op := storedAttrs(t, gs.Tap(ti), "expr"); !sameGELU(op.Expr, gelu.T) {
			t.Errorf("tap %d's activation is %+v, want the exact GELU", tp.Block, op.Expr)
		}
	}
	if op := storedAttrs(t, gs.Entry(), "pos_resample"); op.Span != 8 {
		t.Errorf("the entry's resample is %+v, want the 8x8 table's", op)
	}
}

// TestGELUTowersStateTheExactForm converts Janus-Pro's and HunyuanVL's
// towers and reads back the erf GELU their classes run ("gelu", ACT2FN's
// GELUActivation), where the file states only GELU, which could be read as its
// tanh form; and a file whose tower is not GELU is refused, not read as
// one.
func TestGELUTowersStateTheExactForm(t *testing.T) {
	var erf jlm.ExprBuilder
	erf.GELUErf(jlm.Operand(0))
	want := jlm.Expr{Terms: erf.T}
	for _, c := range []struct{ text, mmproj string }{
		{"minicpmv/Janus-Pro-1B-Q4_K_M.gguf", "minicpmv/mmproj-Janus-Pro-1B-Q8_0.gguf"},
		{"synth-hunyuanvl.gguf", "mmproj-synth-hunyuanvl.gguf"},
	} {
		src, mm := testmodels.Path(c.text), testmodels.Path(c.mmproj)
		for _, p := range []string{src, mm} {
			if _, err := os.Stat(p); err != nil {
				testmodels.Missing(t, "MODEL MISSING: %v (see docs/testing.md) -- this gate proved nothing", err)
			}
		}
		dst := filepath.Join(t.TempDir(), "tower.jlm")
		if _, err := FromGGUFs(src, mm, dst, jlm.Fingerprint{Writer: "gate"}); err != nil {
			t.Fatal(err)
		}
		f, err := jlm.Open(dst)
		if err != nil {
			t.Fatal(err)
		}
		v := statedFor(f, jlm.ReadsPixels)
		if v == nil || !reflect.DeepEqual(runFor(f, jlm.ReadsPixels).Act, want) {
			f.Close()
			t.Fatalf("%s's tower blocks run %+v, the exact GELU is %+v", c.mmproj, runFor(f, jlm.ReadsPixels).Act, want)
		}
		f.Close()
	}
	if _, err := erfGELU(&vision{Flags: jlm.FlagQuickGELU}, "x"); err == nil {
		t.Fatal("a tower of QuickGELU was stated as the exact GELU")
	}
	if _, err := erfGELU(&vision{}, "x"); err == nil {
		t.Fatal("a tower of SiLU was stated as the exact GELU")
	}
}

// smolvlmGrid is the most tiles a side SmolVLM's processor cuts (its
// size.longest_edge over max_image_size.longest_edge, 2048 / 512), the side
// of the <row_R_col_C> markers' table the statement states.
const smolvlmGrid = 4

// storedKinds is the ops a container's stored graph holds, in order, by the
// graph language's name for each: what the engine RUNS for that part of the
// tower. It is the sequence these gates hold a family to, and it is the
// artefact rather than a statement beside it.
func storedKinds(t *testing.T, stored string) []string {
	t.Helper()
	if stored == "" {
		t.Fatal("VIOLATION: the container stores no graph here, so this gate proved nothing")
	}
	g, err := graph.DecodeUnverified([]byte(stored), -1)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]string, len(g.Ops))
	for i := range g.Ops {
		out[i] = g.Ops[i].Kind.String()
	}
	return out
}

// storedAttrs is the attributes of the first op of kind k in a stored graph.
func storedAttrs(t *testing.T, stored, k string) graph.Attrs {
	t.Helper()
	g, err := graph.DecodeUnverified([]byte(stored), -1)
	if err != nil {
		t.Fatal(err)
	}
	for i := range g.Ops {
		if g.Ops[i].Kind.String() == k {
			return g.Ops[i].Attr
		}
	}
	t.Fatalf("VIOLATION: the stored graph holds no %s: %v", k, storedKinds(t, stored))
	return graph.Attrs{}
}

// storedRoles is every role a tower's stored graphs bind, each once, in the
// order its entry, its head and its taps bind them.
func storedRoles(t *testing.T, tw *jlm.Statement, gs *jlm.BlockGraphs) []jlm.Role {
	t.Helper()
	var out []jlm.Role
	seen := map[jlm.Role]bool{}
	raw := []string{gs.Entry(), gs.Head()}
	for ti := range tw.Taps {
		raw = append(raw, gs.Tap(ti))
	}
	for _, s := range raw {
		if s == "" {
			continue
		}
		g, err := graph.DecodeUnverified([]byte(s), -1)
		if err != nil {
			t.Fatal(err)
		}
		for i := range g.Ops {
			for _, w := range g.Ops[i].Weight {
				if !seen[w.Role] {
					seen[w.Role] = true
					out = append(out, w.Role)
				}
			}
		}
	}
	return out
}

// storedWeights is how many weights the first op of kind k in a stored graph
// binds.
func storedWeights(t *testing.T, stored, k string) int {
	t.Helper()
	g, err := graph.DecodeUnverified([]byte(stored), -1)
	if err != nil {
		t.Fatal(err)
	}
	for i := range g.Ops {
		if g.Ops[i].Kind.String() == k {
			return len(g.Ops[i].Weight)
		}
	}
	t.Fatalf("VIOLATION: the stored graph holds no %s", k)
	return 0
}

// sameGELU says a graph's elementwise terms are the container's expression,
// term for term: the two spell one function in their own argument kinds.
func sameGELU(got []graph.Term, want []jlm.Term) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i].Fn != want[i].Fn {
			return false
		}
		for k, a := range want[i].Args {
			switch b := got[i].Args[k]; {
			case a.Kind == jlm.ArgIn && (b.Kind != graph.ArgIn || b.Index != int(a.Index)),
				a.Kind == jlm.ArgTerm && (b.Kind != graph.ArgTerm || b.Index != int(a.Index)),
				a.Kind == jlm.ArgConst && (b.Kind != graph.ArgConst || float32(b.Const) != a.Value):
				return false
			}
		}
	}
	return true
}

// fileScale is the projector's scale factor as the mmproj at path states it,
// def where it states none: how many patches a side its head groups.
func fileScale(t *testing.T, path string, def int) int {
	t.Helper()
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	return int(f.UintKey("vision.projector.scale_factor", uint64(def)))
}

// rasterRows holds that a picture whose entry gathers its patches in the
// grid's raster order states its rows unmerged: the merge is the windows the
// entry lays the rows out in, which the grid rotary turns each row by, and
// the head groups them by its own ops.
func rasterRows(t *testing.T, st *jlm.Statement) {
	t.Helper()
	if st.Shape == nil || st.Shape.Merge != 1 {
		t.Errorf("the rows are stated in merge windows (%+v): the entry gathers them in raster order", st.Shape)
	}
}
