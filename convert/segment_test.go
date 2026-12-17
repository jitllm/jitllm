package convert

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"unsafe"

	"github.com/jitllm/jitllm/convert/gather"
	"github.com/jitllm/jitllm/convert/gguf"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/tok"
)

// TestSmolVLMStatesItsSegment converts SmolVLM-256M's two files and holds the
// container's stated segment (jlm.Segment) to what the converter knows of
// idefics3: it validates, every weight its programs bind is a tensor of the
// container, its square and patch grid are the segment's, its shuffle the
// file's; the picture cut as Idefics3's processor cuts it (long_tiles, the
// longer side to four squares, its "\n\n" one token of this vocabulary)
// and resized by torchvision's Lanczos; the head writing its markers
// (TOpMarkRow) from a table whose rows are the text table's rows of
// Idefics3Processor's tokens, and none around the span. The record read
// back from the file is the one the conversion stated.
// statedSteps records each picture step the segment's stater writes, before
// the converter states the geometry from them and lowers them.
func statedSteps(steps *[]jlm.PreStep) Option {
	return WithPictureStep(func(s *jlm.PreStep) { *steps = append(*steps, *s) })
}

func TestSmolVLMStatesItsSegment(t *testing.T) {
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
	v := f.Vision()
	if v == nil || v.Segment == nil {
		t.Fatal("the container states no segment")
	}
	tw := v.Segment
	if err := tw.Valid(); err != nil {
		t.Fatal(err)
	}
	for _, r := range tw.Roles() {
		if !f.Has(r, jlm.DenseBlock, -1) {
			t.Errorf("the segment binds %v, which the container does not hold", r)
		}
	}
	side := int32(v.ImageSize)
	if got := tw.Pre[0].Ints; got[0] != side || got[1] != side || jlm.Filter(got[2]) != jlm.FilterPILLanczos ||
		jlm.Precision(got[3]) != jlm.PrecTorch {
		t.Errorf("the picture is resized as %v, want the segment's %d square by torchvision's Lanczos", got, side)
	}
	// The picture's steps come first, then the video frames': a frame's
	// longer side goes to the picture's longest edge too, then the frame is
	// one square at the segment's size.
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
	if got := tw.Entry.Ops[0].Span; got != int32(v.PatchSize) {
		t.Errorf("patches of %d, want the segment's %d", got, v.PatchSize)
	}
	if got := tw.Head.Ops[1]; got.Code != jlm.TOpRegroup || got.Span != int32(v.Scale) {
		t.Errorf("the head's second op is %+v, want the file's shuffle of %d", got, v.Scale)
	}
	if last := tw.Head.Ops[len(tw.Head.Ops)-1]; last.Code != jlm.TOpMarkRow || last.Span != 3 || last.Offset != 1 {
		t.Errorf("the head's last op is %+v, want the markers' runs of at most 3 before and 1 after", last)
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
		len(tw.Pre), len(tw.Entry.Ops), len(tw.Head.Ops), len(tw.Roles()), len(names))
}

// TestGemma3StatesItsSegment converts Gemma 3 4B's two files and holds the
// stated segment to Gemma3ImageProcessor and the projector: Pillow's BILINEAR
// resize to the segment's square, SigLIP's patches, the post-norm, a pool of
// the file's scale, the soft-embedding RMS norm and the input projection;
// every bound weight a tensor of the container; the picture written as
// Gemma3Processor writes it, its rows attending both ways.
func TestGemma3StatesItsSegment(t *testing.T) {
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
	v := f.Vision()
	if v == nil || v.Segment == nil {
		t.Fatal("the container states no segment")
	}
	tw := v.Segment
	if err := tw.Valid(); err != nil {
		t.Fatal(err)
	}
	for _, r := range tw.Roles() {
		if !f.Has(r, jlm.DenseBlock, -1) {
			t.Errorf("the segment binds %v, which the container does not hold", r)
		}
	}
	if got := tw.Pre[0].Ints; got[0] != int32(v.ImageSize) || got[1] != int32(v.ImageSize) ||
		jlm.Filter(got[2]) != jlm.FilterPILBilinear || jlm.Precision(got[3]) != jlm.PrecPIL {
		t.Errorf("the picture is resized by %v, want Pillow's bilinear to the segment's %d square", got, v.ImageSize)
	}
	var codes []jlm.OpCode
	for _, op := range tw.Head.Ops {
		codes = append(codes, op.Code)
	}
	if want := []jlm.OpCode{jlm.TOpLayerNorm, jlm.TOpPool, jlm.TOpRMSNorm, jlm.TOpLinear}; !reflect.DeepEqual(codes, want) {
		t.Errorf("the head is %v, want %v", codes, want)
	}
	if got := tw.Head.Ops[1].Span; got != int32(v.Scale) || v.Scale != 4 {
		t.Errorf("a pool of %d over the file's %d, want 4", got, v.Scale)
	}
	if s := tw.Span; s.BeforeText != "\n\n<start_of_image>" || s.AfterText != "<end_of_image>\n\n" || !s.Bidir ||
		len(s.Before) != 0 || len(s.After) != 0 {
		t.Errorf("the picture's span is %+v, want Gemma3Processor's text and rows attending both ways", s)
	}
	if v.ImageSize != 896 || v.PatchSize != 14 || v.ProjDim != 2560 {
		t.Errorf("a %d square of %d patches into %d, want 896, 14 and 2560", v.ImageSize, v.PatchSize, v.ProjDim)
	}
}

// TestLlavaStatesItsSegment converts llava-phi-3-mini's two files and holds the
// stated segment to CLIPImageProcessor and LlavaForConditionalGeneration:
// Pillow's BICUBIC resize of the shorter side to the segment's square and its
// centre cropped, CLIP's patches after a class row and the pre-norm, the
// file's 23 blocks, the class row dropped and the two-layer projector with
// transformers' exact GELU; every bound weight a tensor of the container;
// the picture the processor's "<image>" then a newline.
func TestLlavaStatesItsSegment(t *testing.T) {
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
	v := f.Vision()
	if v == nil || v.Segment == nil {
		t.Fatal("the container states no segment")
	}
	tw := v.Segment
	if err := tw.Valid(); err != nil {
		t.Fatal(err)
	}
	for _, r := range tw.Roles() {
		if !f.Has(r, jlm.DenseBlock, -1) {
			t.Errorf("the segment binds %v, which the container does not hold", r)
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
	var entry, head []jlm.OpCode
	for _, op := range tw.Entry.Ops {
		entry = append(entry, op.Code)
	}
	for _, op := range tw.Head.Ops {
		head = append(head, op.Code)
	}
	if want := []jlm.OpCode{jlm.TOpPatchify, jlm.TOpLinear, jlm.TOpLeadRow, jlm.TOpPosTable, jlm.TOpAdd, jlm.TOpLayerNorm}; !reflect.DeepEqual(entry, want) {
		t.Errorf("the entry is %v, want %v", entry, want)
	}
	if want := []jlm.OpCode{jlm.TOpDropRows, jlm.TOpLinear, jlm.TOpStated, jlm.TOpLinear}; !reflect.DeepEqual(head, want) {
		t.Errorf("the head is %v, want %v", head, want)
	}
	if tw.Entry.Ops[0].Offset != 1 || tw.Head.Ops[0].Offset != 1 || tw.Head.Ops[2].Width != 3072 {
		t.Errorf("a class row of %d dropped by %d, a projector %d wide; want 1, 1 and 3072",
			tw.Entry.Ops[0].Offset, tw.Head.Ops[0].Offset, tw.Head.Ops[2].Width)
	}
	if v.NLayer != 23 || !v.Flags.Has(jlm.FlagQuickGELU) {
		t.Errorf("%d blocks, quick-GELU %v; want the file's 23 under CLIP's quick-GELU", v.NLayer, v.Flags.Has(jlm.FlagQuickGELU))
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
	s.Vision.MinTiles, s.Vision.MaxTiles = 2, 6
	lt, by, err := librarySegment(s.Vision.Projector)
	if err != nil || lt == nil {
		t.Fatalf("the library states no %v segment: %v", s.Vision.Projector, err)
	}
	tw, err := lt.state(by, s, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(tw.Pre) == 0 || tw.Pre[0].Kind != kindOf(t, "tile") || !reflect.DeepEqual(tw.Pre[0].Ints, []int32{2, 6, 1}) {
		t.Errorf("the tiling step is %+v, want 2 to 6 tiles and a thumbnail", tw.Pre)
	}
}

// TestInternVLStatesItsSegment converts InternVL3-1B's two files and holds the
// stated segment to the reference's load_image and InternVLChatModel: between
// 1 and 12 tiles and a thumbnail, Pillow's bicubic to the segment's square;
// InternViT's patches after a class row (the class embedding read as the
// vector it is); the class row dropped, the 2x2 shuffle, mlp1's LayerNorm
// at nn.LayerNorm's epsilon, its two matrices with the exact GELU, which the
// blocks use too; every bound weight a tensor of the container; the picture
// between <img> and </img>.
func TestInternVLStatesItsSegment(t *testing.T) {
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
	v := f.Vision()
	if v == nil || v.Segment == nil {
		t.Fatal("the container states no segment")
	}
	tw := v.Segment
	if err := tw.Valid(); err != nil {
		t.Fatal(err)
	}
	for _, r := range tw.Roles() {
		if !f.Has(r, jlm.DenseBlock, -1) {
			t.Errorf("the segment binds %v, which the container does not hold", r)
		}
	}
	if len(stated) != 3 || stated[0].Kind != kindOf(t, "tile") || !reflect.DeepEqual(stated[0].Ints, []int32{1, 12, 1}) ||
		stated[1].Ints[0] != 448 || jlm.Filter(stated[1].Ints[2]) != jlm.FilterPILBicubic {
		t.Errorf("the processor's steps are %+v, want 1 to 12 tiles and a thumbnail, Pillow's bicubic to 448", stated)
	}
	if len(tw.Pre) != 2 || tw.Pre[0].Kind != jlm.PreResize || tw.Pre[0].Ints[0] != 448 || tw.Geometry == nil {
		t.Errorf("the container's steps are %+v, want each tile resized to 448, the geometry stated", tw.Pre)
	}
	var head []jlm.OpCode
	for _, op := range tw.Head.Ops {
		head = append(head, op.Code)
	}
	if want := []jlm.OpCode{jlm.TOpDropRows, jlm.TOpRegroup, jlm.TOpLayerNorm, jlm.TOpLinear, jlm.TOpStated, jlm.TOpLinear}; !reflect.DeepEqual(head, want) {
		t.Errorf("the head is %v, want %v", head, want)
	}
	if op := tw.Head.Ops[1]; op.Span != 2 || tw.Head.Ops[2].Eps != 1e-5 || tw.Head.Ops[4].Width != 896 {
		t.Errorf("a shuffle by %d, a norm at %v, a projector %d wide; want 2, 1e-5 and 896", op.Span, tw.Head.Ops[2].Eps, tw.Head.Ops[4].Width)
	}
	var erf jlm.ExprBuilder
	erf.GELUErf(jlm.Operand(0))
	if !reflect.DeepEqual(tw.Block.Act.Terms, erf.T) {
		t.Errorf("the blocks' activation is %+v, want the exact GELU", tw.Block.Act)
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

// TestQwen2VLStatesItsSegment converts synth-qwen2vl's two files
// (scripts/qwenvlgold.py) and holds the stated segment to Qwen2-VL's: a resize
// to the picture's own size in multiples of a merge window, within the
// processor class's bounds; the patches in the windows' order through the
// one matrix; the blocks' rotary over the grid, half a head's pairs a
// patch's row and half its column; the merger's LayerNorm, the fold of each
// window, the two matrices with the exact GELU between; and the picture
// between the vision markers, its grid the text model's over the merge.
func TestQwen2VLStatesItsSegment(t *testing.T) {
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
	v := f.Vision()
	if v == nil || v.Segment == nil {
		t.Fatal("the container states no segment")
	}
	tw := v.Segment
	if err := tw.Valid(); err != nil {
		t.Fatal(err)
	}
	for _, r := range tw.Roles() {
		if !f.Has(r, jlm.DenseBlock, -1) {
			t.Errorf("the segment binds %v, which the container does not hold", r)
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
	if op := tw.Entry.Ops[0]; op.Code != jlm.TOpPatchify || op.Span != 14 || op.Width != 2 || op.Offset != 0 {
		t.Errorf("the patches are %+v, want 14 a side in 2x2 windows' order", op)
	}
	hd := v.NEmbd / v.NHead
	if r := tw.Block.Rope; r.Base != 10000 || r.Dim != int32(hd/2) || !r.Neox ||
		!reflect.DeepEqual(r.Runs, []jlm.SegmentRopeRun{{Pairs: int32(hd / 4)}, {Pairs: int32(hd / 4), Axis: 1}}) {
		t.Errorf("the blocks' rotary is %+v, want NEOX at 10000 over %d, %d pairs the row's and %d the column's", r, hd/2, hd/4, hd/4)
	}
	var head []jlm.OpCode
	for _, op := range tw.Head.Ops {
		head = append(head, op.Code)
	}
	if want := []jlm.OpCode{jlm.TOpLayerNorm, jlm.TOpFold, jlm.TOpLinear, jlm.TOpStated, jlm.TOpLinear}; !reflect.DeepEqual(head, want) {
		t.Errorf("the head is %v, want %v", head, want)
	}
	if op := tw.Head.Ops[1]; op.Span != 4 {
		t.Errorf("a fold of %d rows, want a 2x2 window's 4", op.Span)
	}
	var quick jlm.ExprBuilder
	quick.QuickGELU(jlm.Operand(0))
	if !reflect.DeepEqual(tw.Block.Act.Terms, quick.T) {
		t.Errorf("the blocks' activation is %+v, want quick_gelu", tw.Block.Act)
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

// TestQwen25VLStatesItsSegment converts synth-qwen25vl's two files and holds
// the stated segment to Qwen2.5-VL's on top of Qwen2-VL's: RMSNorm blocks with
// a gated SiLU MLP, windows of window_size pixels (112, 8 patches) that
// every block but each n_wa_pattern'th attends inside, the merger's
// RMSNorm, and the head's rows put back in raster order.
func TestQwen25VLStatesItsSegment(t *testing.T) {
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
	v := f.Vision()
	if v == nil || v.Segment == nil {
		t.Fatal("the container states no segment")
	}
	tw := v.Segment
	if err := tw.Valid(); err != nil {
		t.Fatal(err)
	}
	for _, r := range tw.Roles() {
		if !f.Has(r, jlm.DenseBlock, -1) {
			t.Errorf("the segment binds %v, which the container does not hold", r)
		}
	}
	if b := tw.Block; b.Norm != jlm.NormRMS || b.Window != 8 || !reflect.DeepEqual(b.Full, []int32{1, 3}) {
		t.Errorf("the blocks are norm %v, windows of %d, whole-picture blocks %v; want RMSNorm, 8 and [1 3]", b.Norm, b.Window, b.Full)
	}
	var silu jlm.ExprBuilder
	silu.Fn(jlm.FnMul, silu.SiLU(jlm.Operand(0)), jlm.Operand(1))
	if !reflect.DeepEqual(tw.Block.Act.Terms, silu.T) {
		t.Errorf("the blocks' activation is %+v, want the gated SiLU", tw.Block.Act)
	}
	var head []jlm.OpCode
	for _, op := range tw.Head.Ops {
		head = append(head, op.Code)
	}
	if want := []jlm.OpCode{jlm.TOpRMSNorm, jlm.TOpFold, jlm.TOpLinear, jlm.TOpStated, jlm.TOpLinear, jlm.TOpGather}; !reflect.DeepEqual(head, want) {
		t.Errorf("the head is %v, want %v", head, want)
	} else if want, err := gather.Untile(2, 4); err != nil {
		t.Fatal(err)
	} else if got := tw.Head.Ops[5]; !reflect.DeepEqual(got.Expr, want.Expr) || got.Span != want.Span || got.Width != 1 {
		t.Errorf("the head's last op is %+v, want the 2x2 merge windows of 4x4 windows untiled", got)
	}
	if op := tw.Entry.Ops[0]; op.Code != jlm.TOpPatchify || op.Width != 2 {
		t.Errorf("the patches are %+v, want 2x2 windows' order", op)
	}
}

// TestQwen35VLStatesItsSegment converts Qwen3.5-VL's fixture, whose segment is
// Qwen3-VL's with no deepstack taps, and reads its statement back: the
// published processor's bounds, the patches through their biased matrix
// plus the 8x8 learned table resampled to the patch grid in the merge
// windows' order, LayerNorm blocks with the ungated GELU-tanh MLP, and
// Qwen2-VL's merger.
func TestQwen35VLStatesItsSegment(t *testing.T) {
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
	v := f.Vision()
	if v == nil || v.Segment == nil {
		t.Fatal("the container states no segment")
	}
	tw := v.Segment
	if err := tw.Valid(); err != nil {
		t.Fatal(err)
	}
	for _, r := range tw.Roles() {
		if !f.Has(r, jlm.DenseBlock, -1) {
			t.Errorf("the segment binds %v, which the container does not hold", r)
		}
	}
	if pre := stated[0]; pre.Kind != kindOf(t, "smart_resize") || pre.Ints[0] != 32 || pre.Ints[1] != 65536 || pre.Ints[2] != 16777216 {
		t.Errorf("the processor's resize is %+v, want merge windows of 32 pixels within [65536, 16777216]", pre)
	}
	if tw.Pre[0].Kind != jlm.PreResizeLive || tw.Geometry == nil {
		t.Errorf("the container's resize is %+v, want each square's own size, the geometry stated", tw.Pre[0])
	}
	var entry []jlm.OpCode
	for _, op := range tw.Entry.Ops {
		entry = append(entry, op.Code)
	}
	if want := []jlm.OpCode{jlm.TOpPatchify, jlm.TOpLinear, jlm.TOpPosResample, jlm.TOpAdd}; !reflect.DeepEqual(entry, want) {
		t.Fatalf("the entry is %v, want %v", entry, want)
	}
	if op := tw.Entry.Ops[2]; op.Span != 8 || op.Width != 2 || op.Chain != jlm.ResampleAligned || op.Filter != jlm.TapsLinear {
		t.Errorf("the table's resample is %+v, want 8 a side, aligned, linear, in 2x2 windows' order", op)
	}
	if op := tw.Entry.Ops[1]; len(op.Bind) != 2 {
		t.Errorf("the patch matrix binds %v, want its bias too", op.Bind)
	}
	var gelu jlm.ExprBuilder
	gelu.GELUTanh(jlm.Operand(0))
	if b := tw.Block; b.Norm != jlm.NormLayer || b.Window != 0 || !reflect.DeepEqual(b.Act.Terms, gelu.T) {
		t.Errorf("the blocks are norm %v, windows of %d, activation %+v; want LayerNorm, none, the ungated GELU-tanh", b.Norm, b.Window, b.Act)
	}
	var head []jlm.OpCode
	for _, op := range tw.Head.Ops {
		head = append(head, op.Code)
	}
	if want := []jlm.OpCode{jlm.TOpLayerNorm, jlm.TOpFold, jlm.TOpLinear, jlm.TOpStated, jlm.TOpLinear}; !reflect.DeepEqual(head, want) {
		t.Errorf("the head is %v, want %v", head, want)
	}
}

// TestQwen3VLStatesItsTaps converts Qwen3-VL's fixture, whose segment taps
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
	v := f.Vision()
	if v == nil || v.Segment == nil {
		t.Fatal("the container states no segment")
	}
	tw := v.Segment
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
	for _, tp := range tw.Taps {
		var codes []jlm.OpCode
		for _, op := range tp.Prog.Ops {
			codes = append(codes, op.Code)
			for _, r := range op.Bind {
				if !f.Has(r, jlm.DenseBlock, tp.Block) {
					t.Errorf("tap %d binds %v, which the container does not hold at its index", tp.Block, r)
				}
			}
		}
		if want := []jlm.OpCode{jlm.TOpFold, jlm.TOpLayerNorm, jlm.TOpLinear, jlm.TOpStated, jlm.TOpLinear}; !reflect.DeepEqual(codes, want) {
			t.Errorf("tap %d is %v, want %v", tp.Block, codes, want)
		}
		if op := tp.Prog.Ops[3]; !reflect.DeepEqual(op.Expr.Terms, gelu.T) || op.Width != 256 {
			t.Errorf("tap %d's activation is %+v over %d, want the exact GELU over 256", tp.Block, op.Expr, op.Width)
		}
	}
	if op := tw.Entry.Ops[2]; op.Code != jlm.TOpPosResample || op.Span != 8 {
		t.Errorf("the entry's third op is %+v, want the 8x8 table's resample", op)
	}
}

// TestGELUSegmentsStateTheExactForm converts Janus-Pro's and HunyuanVL's
// segments and reads back the erf GELU their classes run ("gelu", ACT2FN's
// GELUActivation), where the file states only GELU, which could be read as its
// tanh form; and a file whose segment is not GELU is refused, not read as
// one.
func TestGELUSegmentsStateTheExactForm(t *testing.T) {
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
		dst := filepath.Join(t.TempDir(), "segment.jlm")
		if _, err := FromGGUFs(src, mm, dst, jlm.Fingerprint{Writer: "gate"}); err != nil {
			t.Fatal(err)
		}
		f, err := jlm.Open(dst)
		if err != nil {
			t.Fatal(err)
		}
		v := f.Vision()
		if v == nil || v.Segment == nil || !reflect.DeepEqual(v.Segment.Block.Act, want) {
			f.Close()
			t.Fatalf("%s's segment blocks run %+v, the exact GELU is %+v", c.mmproj, v.Segment.Block.Act, want)
		}
		f.Close()
	}
	if _, err := erfGELU(&jlm.Vision{Flags: jlm.FlagQuickGELU}, "x"); err == nil {
		t.Fatal("a segment of QuickGELU was stated as the exact GELU")
	}
	if _, err := erfGELU(&jlm.Vision{}, "x"); err == nil {
		t.Fatal("a segment of SiLU was stated as the exact GELU")
	}
}

// smolvlmGrid is the most tiles a side SmolVLM's processor cuts (its
// size.longest_edge over max_image_size.longest_edge, 2048 / 512), the side
// of the <row_R_col_C> markers' table the statement states.
const smolvlmGrid = 4
