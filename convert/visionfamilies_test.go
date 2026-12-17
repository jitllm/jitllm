package convert

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/convert/meta"
	"github.com/jitllm/jitllm/format/jlm"
)

func f32Tensor(t *testing.T, role jlm.Role, block int32, vals []float32, dims ...uint64) jlm.Tensor {
	t.Helper()
	x := jlm.Tensor{Role: role, Block: block, Index: -1, Name: role.String()}
	setF32Dims(&x, vals, dims...)
	return x
}

func randVals(r *rand.Rand, n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(r.NormFloat64())
	}
	return out
}

// mlp is the segment MLP in float64: fc2 . gelu(fc1 . x + b1) + b2, with fc1
// [rows=f, k=e] and fc2 [rows=e, k=f] laid out k fastest.
func mlp(x, fc1, b1, fc2, b2 []float32, e, f int) []float64 {
	h := make([]float64, f)
	for r := 0; r < f; r++ {
		s := float64(b1[r])
		for j := 0; j < e; j++ {
			s += float64(fc1[r*e+j]) * float64(x[j])
		}
		h[r] = 0.5 * s * (1 + math.Tanh(0.7978845608*(s+0.044715*s*s*s)))
	}
	y := make([]float64, e)
	for r := 0; r < e; r++ {
		s := float64(b2[r])
		for j := 0; j < f; j++ {
			s += float64(fc2[r*f+j]) * h[j]
		}
		y[r] = s
	}
	return y
}

// TestPadFFNIsTheSameFunction widens a 40-wide MLP to 64 and demands the same
// output for every input: zero rows, a zero bias and zero columns add exactly
// nothing, which is the whole of padFFN's claim.
func TestPadFFNIsTheSameFunction(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	const e, f = 32, 40
	fc1, b1, fc2, b2 := randVals(r, f*e), randVals(r, f), randVals(r, e*f), randVals(r, e)
	s := &jlm.Source{Vision: &jlm.Vision{NEmbd: e, NFFN: f}}
	s.Tensors = []jlm.Tensor{
		f32Tensor(t, jlm.RoleVFC1, 0, fc1, e, f), f32Tensor(t, jlm.RoleVFC1Bias, 0, b1, f),
		f32Tensor(t, jlm.RoleVFC2, 0, fc2, f, e), f32Tensor(t, jlm.RoleVFC2Bias, 0, b2, e),
	}
	if err := padFFN(s); err != nil {
		t.Fatal(err)
	}
	if s.Vision.NFFN != 64 {
		t.Fatalf("NFFN %d after padding, want 64", s.Vision.NFFN)
	}
	get := func(i int) []float32 {
		v, err := vecOf(&s.Tensors[i])
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	p1, pb1, p2, pb2 := get(0), get(1), get(2), get(3)
	if len(p1) != 64*e || len(pb1) != 64 || len(p2) != e*64 || len(pb2) != e {
		t.Fatalf("padded shapes %d %d %d %d", len(p1), len(pb1), len(p2), len(pb2))
	}
	for trial := 0; trial < 8; trial++ {
		x := randVals(r, e)
		want, got := mlp(x, fc1, b1, fc2, b2, e, f), mlp(x, p1, pb1, p2, pb2, e, 64)
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("output %d is %v padded and %v not: the padding is not exact", i, got[i], want[i])
			}
		}
	}
}

// TestFoldLayerScalesScalesTheRowsTheyFollow checks internvl's gathers land
// InternViT's layer scales on the attention output's rows and on the MLP
// contraction's, with their biases, and nowhere else; a block with one scale
// of two is refused.
func TestFoldLayerScalesScalesTheRowsTheyFollow(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	const e, f = 32, 64
	wo, bo := randVals(r, e*e), randVals(r, e)
	up, bup := randVals(r, f*e), randVals(r, f) // the expansion, named FC1
	dn, bdn := randVals(r, e*f), randVals(r, e) // the contraction, named FC2
	ls1, ls2 := randVals(r, e), randVals(r, e)
	named := func(n string, x jlm.Tensor) jlm.Tensor { x.Name = "v.blk.0." + n; return x }
	block := func(scales ...jlm.Tensor) []jlm.Tensor {
		return append([]jlm.Tensor{
			named("attn_out.weight", f32Tensor(t, jlm.RoleVAttnOut, 0, wo, e, e)), named("attn_out.bias", f32Tensor(t, jlm.RoleVAttnOutBias, 0, bo, e)),
			named("ffn_up.weight", f32Tensor(t, jlm.RoleVFC1, 0, up, e, f)), named("ffn_up.bias", f32Tensor(t, jlm.RoleVFC1Bias, 0, bup, f)),
			named("ffn_down.weight", f32Tensor(t, jlm.RoleVFC2, 0, dn, f, e)), named("ffn_down.bias", f32Tensor(t, jlm.RoleVFC2Bias, 0, bdn, e)),
		}, scales...)
	}
	scale := func(n string, v []float32) jlm.Tensor {
		x := named(n, f32Tensor(t, jlm.RoleNone, jlm.DenseBlock, v, e))
		x.Block = jlm.DenseBlock
		return x
	}
	gather := func(in []jlm.Tensor) ([]jlm.Tensor, error) {
		lib, err := projectorLibrary()
		if err != nil {
			t.Fatal(err)
		}
		st, err := lib["internvl"].statement()
		if err != nil {
			t.Fatal(err)
		}
		file := meta.New("x.gguf", map[string]meta.Value{"general.architecture": meta.MakeString("clip"),
			"clip.vision.embedding_length": meta.MakeUint(e), "clip.vision.feed_forward_length": meta.MakeUint(f)}, nil)
		s := &jlm.Source{Tensors: in}
		err = statedGathers(&Config{Config: &jlm.Config{NLayer: 1}, Stated: st}, s, file, "v.blk.")
		return s.Tensors, err
	}
	out, err := gather(block(scale("ls1.weight", ls1), scale("ls2.weight", ls2)))
	if err != nil {
		t.Fatal(err)
	}
	byRole := map[jlm.Role]*jlm.Tensor{}
	for i := range out {
		byRole[out[i].Role] = &out[i]
	}
	roles := []jlm.Role{jlm.RoleVAttnOut, jlm.RoleVAttnOutBias, jlm.RoleVFC1, jlm.RoleVFC1Bias, jlm.RoleVFC2, jlm.RoleVFC2Bias}
	if len(out) != len(roles) {
		t.Fatalf("%d tensors after the gathers, want %d: the scales are consumed", len(out), len(roles))
	}
	check := func(i int, orig, ls []float32, k int, what string) {
		v, err := vecOf(byRole[roles[i]])
		if err != nil {
			t.Fatal(err)
		}
		for j := range v {
			want := orig[j]
			if ls != nil {
				want *= ls[j/k]
			}
			if v[j] != want {
				t.Fatalf("%s element %d is %v, want %v", what, j, v[j], want)
			}
		}
	}
	check(0, wo, ls1, e, "attn_out")
	check(1, bo, ls1, 1, "attn_out bias")
	check(2, up, nil, e, "the expansion (must be untouched)")
	check(3, bup, nil, 1, "the expansion's bias (must be untouched)")
	check(4, dn, ls2, f, "the contraction")
	check(5, bdn, ls2, 1, "the contraction's bias")

	if _, err := gather(block(scale("ls1.weight", ls1))); err == nil {
		t.Error("a block with one layer scale of two folded")
	}
}

// segmentTable runs projector name's tensor table from the library on in, its
// sizes read off keys.
func segmentTable(t *testing.T, name string, in []jlm.Tensor, keys map[string]any) ([]jlm.Tensor, error) {
	t.Helper()
	lib, err := projectorLibrary()
	if err != nil {
		t.Fatal(err)
	}
	p, ok := lib[name]
	if !ok || p.Tensors == nil {
		t.Fatalf("the library states no %s tensor table", name)
	}
	st, err := p.statement()
	if err != nil {
		t.Fatal(err)
	}
	s := &jlm.Source{Tensors: slices.Clone(in)}
	err = statedTensors(&Config{Config: &jlm.Config{}, Stated: st}, s, func(k string) any { return keys[k] })
	return s.Tensors, err
}

// TestGemma3ProjectionIsTransposed lays the [text, segment] source matrix out k
// first, element for element, by gemma3's table; one already laid out so is
// refused rather than turned back.
func TestGemma3ProjectionIsTransposed(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	const segment, text = 32, 48
	src := randVals(r, segment*text) // GGUF [text, segment]: segment rows of text values
	in := f32Tensor(t, jlm.RoleVProj, jlm.DenseBlock, src, text, segment)
	in.Name = "mm.input_projection.weight"
	keys := map[string]any{"vision.embedding_length": float64(segment)}
	out, err := segmentTable(t, "gemma3", []jlm.Tensor{in}, keys)
	if err != nil {
		t.Fatal(err)
	}
	got, err := vecOf(&out[0])
	if err != nil {
		t.Fatal(err)
	}
	if d := out[0].Dims; d[0] != segment || d[1] != text {
		t.Fatalf("dims %v, want k=%d rows=%d", d[:2], segment, text)
	}
	for row := 0; row < text; row++ {
		for k := 0; k < segment; k++ {
			if got[row*segment+k] != src[k*text+row] {
				t.Fatalf("row %d k %d: %v, want %v", row, k, got[row*segment+k], src[k*text+row])
			}
		}
	}
	laid := f32Tensor(t, jlm.RoleVProj, jlm.DenseBlock, src, segment, text)
	laid.Name = in.Name
	if _, err := segmentTable(t, "gemma3", []jlm.Tensor{laid}, keys); err == nil {
		t.Error("a projection already laid out k first was transposed")
	}
}

// TestPermuteMergerIsTheSameFunction holds Mistral 3's merger, permuted into
// the shuffle's order by pixtral's table, to the reference's product on the
// reference's order:
// the unfold's channel-major group read by the source matrix equals the
// shuffle's patch-major group read by the permuted one, exactly. A merger
// left unpermuted fails it.
func TestPermuteMergerIsTheSameFunction(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	const d, s2 = 32, 4
	w := randVals(r, d*d*s2)
	keys := map[string]any{"vision.embedding_length": float64(d), "vision.spatial_merge_size": 2.0}
	for _, permute := range []bool{true, false} {
		pw := w
		if permute {
			in := f32Tensor(t, jlm.RoleVMerge, jlm.DenseBlock, w, d*s2, d)
			in.Name = "mm.patch_merger.weight"
			out, err := segmentTable(t, "pixtral", []jlm.Tensor{in}, keys)
			if err != nil {
				t.Fatal(err)
			}
			if pw, err = vecOf(&out[0]); err != nil {
				t.Fatal(err)
			}
		}
		patches := randVals(r, s2*d) // patch p's channels at p*d
		exact := true
		for o := 0; o < d; o++ {
			var want, got float32
			for c := 0; c < d; c++ {
				for p := 0; p < s2; p++ {
					want += w[o*d*s2+c*s2+p] * patches[p*d+c]
				}
			}
			for k := 0; k < d*s2; k++ {
				got += pw[o*d*s2+k] * patches[k]
			}
			if math.Abs(float64(got-want)) > 1e-4*math.Abs(float64(want))+1e-5 {
				exact = false
			}
		}
		if exact != permute {
			t.Fatalf("permuted %v: the merger reads the shuffle's rows as the reference reads the unfold's: %v",
				permute, exact)
		}
	}
}
