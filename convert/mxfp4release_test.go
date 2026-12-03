package convert

import (
	"encoding/binary"
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/convert/safetensors"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// mxfp4ReleaseBound is how far a released MXFP4 weight may read from its BF16
// release: the codes are that release rounded to e2m1 in blocks of 32, which
// leaves a relative error of 0.11 on Ergo's routed experts. Their nibbles
// swapped read 1.48 and the scales one step off about 1.
const mxfp4ReleaseBound = 0.2

// TestMXFP4PairsReadAReleasedCheckpoint holds the codes-and-scales reader to a
// released checkpoint rather than to a fixture its own writer packed: rows of
// Ergo's routed experts as Amazon-FMR/Ergo publishes them, beside the same rows
// of the BF16 release (scripts/mxfp4rows.py). Each weight, merged and read as
// a conversion reads it, decodes within the rounding of its BF16 rows, and a
// reading with the nibbles swapped or the scales a step off is seen.
func TestMXFP4PairsReadAReleasedCheckpoint(t *testing.T) {
	path := filepath.Join(testmodels.Path("real-ergo-mxfp4-rows"), "rows.safetensors")
	f, err := safetensors.Open(path)
	if err != nil {
		testmodels.Missing(t, "MODEL MISSING: %s (%v) -- scripts/mxfp4rows.py writes it (RULE 11)", path, err)
	}
	defer f.Close()
	all := map[string]hfLoc{}
	refs := map[string]*safetensors.Tensor{}
	for i := range f.Tensors {
		tn := &f.Tensors[i]
		if base, ok := strings.CutSuffix(tn.Name, ".reference"); ok {
			refs[base] = tn
			continue
		}
		all[tn.Name] = hfLoc{f: f, t: tn}
	}
	if len(refs) == 0 {
		t.Fatalf("%s holds no reference rows", path)
	}
	if err := mergeMXFP4Scales(all, true); err != nil {
		t.Fatal(err)
	}
	for name, rt := range refs {
		loc, ok := all[name]
		if !ok || !loc.mx() {
			t.Fatalf("%s is not an MXFP4 weight after the merge", name)
		}
		rows, cols := mxfp4Rows(loc.t.Shape)
		if rt.DType != safetensors.F32 || len(rt.Shape) != 2 || int(rt.Shape[0]) != rows || int(rt.Shape[1]) != cols {
			t.Fatalf("%s's reference is %s%v, not f32 [%d %d]", name, rt.DType, rt.Shape, rows, cols)
		}
		raw, err := f.ReadTensor(rt)
		if err != nil {
			t.Fatal(err)
		}
		ref := make([]float32, rows*cols)
		for i := range ref {
			ref[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		}
		relErr := func(blocks []byte) float64 {
			got := make([]float32, rows*cols)
			if err := quant.Dequant32(quant.MXFP4, blocks, got); err != nil {
				t.Fatal(err)
			}
			var num, den float64
			for i, r := range ref {
				d := float64(got[i] - r)
				num += d * d
				den += float64(r) * float64(r)
			}
			return math.Sqrt(num / den)
		}
		blocks, err := loc.readMXFP4()
		if err != nil {
			t.Fatal(err)
		}
		e := relErr(blocks)
		t.Logf("%s: %d rows of %d values, relative error %.4f against the BF16 release", name, rows, cols, e)
		if !(e <= mxfp4ReleaseBound) {
			t.Errorf("%s reads %.4f from its BF16 release, bound %.2f", name, e, mxfp4ReleaseBound)
		}
		codes, err := f.ReadTensor(loc.t)
		if err != nil {
			t.Fatal(err)
		}
		scales, err := loc.sf.ReadTensor(loc.st)
		if err != nil {
			t.Fatal(err)
		}
		swapped := make([]byte, len(codes))
		for i, b := range codes {
			swapped[i] = b<<4 | b>>4
		}
		stepped := make([]byte, len(scales))
		for i, s := range scales {
			stepped[i] = s + 1
		}
		for _, v := range []struct {
			name          string
			codes, scales []byte
		}{{"nibbles swapped", swapped, scales}, {"scales a step off", codes, stepped}} {
			b, err := mxfp4Blocks(v.codes, v.scales, rows, cols)
			if err != nil {
				t.Fatal(err)
			}
			e := relErr(b)
			t.Logf("%s, %s: relative error %.4f", name, v.name, e)
			if !(e > mxfp4ReleaseBound) {
				t.Errorf("%s with its %s reads %.4f from its BF16 release: the gate cannot see the reading", name, v.name, e)
			}
		}
	}
}
