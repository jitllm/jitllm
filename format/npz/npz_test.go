package npz

import (
	"bytes"
	"slices"
	"testing"
)

// TestArraysRoundTrip: arrays written read back as they were, each entry
// stored uncompressed with a header numpy reads -- its length a multiple of
// 64 ending in a newline -- and an array of another type refused.
func TestArraysRoundTrip(t *testing.T) {
	in := []Array{{Name: "posed_joints", Shape: []int{2, 3, 3}, Data: []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, -18}},
		{Name: "foot_contacts", Shape: []int{4}, Data: []float32{0, 1, 0, 1}}}
	var b bytes.Buffer
	if err := Write(&b, in); err != nil {
		t.Fatal(err)
	}
	out, err := Read(bytes.NewReader(b.Bytes()), int64(b.Len()))
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != len(in) {
		t.Fatalf("%d arrays read of %d", len(out), len(in))
	}
	for i := range in {
		if out[i].Name != in[i].Name || !slices.Equal(out[i].Shape, in[i].Shape) || !slices.Equal(out[i].Data, in[i].Data) {
			t.Fatalf("array %d read as %+v, written %+v", i, out[i], in[i])
		}
	}
	for _, s := range [][]int{{4}, {2, 3, 3}, {300, 30, 3, 3}} {
		h := header(s)
		if len(h)%64 != 0 || h[len(h)-1] != '\n' {
			t.Fatalf("the header of %v is %d bytes ending %q", s, len(h), h[len(h)-1])
		}
	}
	if !bytes.Contains(header([]int{4}), []byte("'shape': (4,)")) {
		t.Fatalf("a one-dimensional shape is not a tuple: %q", header([]int{4}))
	}
	if err := Write(&b, []Array{{Name: "x", Shape: []int{3}, Data: []float32{1}}}); err == nil {
		t.Fatal("VIOLATION: an array of 1 value under a shape of 3 written")
	}
	h := header([]int{1})
	if _, err := array("x", append(h, 0, 0, 128, 63)); err != nil {
		t.Fatalf("one float32 of shape (1,) refused: %v", err)
	}
	bad := bytes.Replace(h, []byte("<f4"), []byte("<f8"), 1)
	if _, err := array("x", append(bad, 0, 0, 0, 0, 0, 0, 240, 63)); err == nil {
		t.Fatal("VIOLATION: an array of float64 read as float32")
	}
}
