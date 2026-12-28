package convert

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/convert/meta"
	"github.com/jitllm/jitllm/format/jlm"
)

// splitMetaOnly writes src as a two-part split GGUF in dir: part 1 its
// metadata and no tensors, ending where its tensor table would start (short of
// the data section's alignment, as a publisher's first part may), part 2 its
// tensor table and data. It returns part 1's path.
func splitMetaOnly(t *testing.T, src, dir string) string {
	t.Helper()
	b, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	r := &meta.Reader{B: b, O: 8}
	nTensors := r.U64()
	nKV := r.U64()
	kvStart := r.O
	for i := uint64(0); i < nKV; i++ {
		r.Str()
		r.SkipValue(meta.ValueType(r.U32()), 0)
	}
	kvEnd := r.O
	for i := uint64(0); i < nTensors; i++ {
		r.Str()
		nd := r.U32()
		for j := uint32(0); j < nd; j++ {
			r.U64()
		}
		r.U32()
		r.U64()
	}
	tensorsEnd := r.O
	if r.Err != nil {
		t.Fatal(r.Err)
	}
	const align = 32
	dataStart := (tensorsEnd + align - 1) &^ (align - 1)

	splitKV := func(no uint16) []byte {
		var k []byte
		str := func(s string) {
			k = binary.LittleEndian.AppendUint64(k, uint64(len(s)))
			k = append(k, s...)
		}
		str("split.no")
		k = binary.LittleEndian.AppendUint32(k, uint32(meta.Uint16))
		k = binary.LittleEndian.AppendUint16(k, no)
		str("split.count")
		k = binary.LittleEndian.AppendUint32(k, uint32(meta.Uint16))
		k = binary.LittleEndian.AppendUint16(k, 2)
		str("split.tensors.count")
		k = binary.LittleEndian.AppendUint32(k, uint32(meta.Int32))
		k = binary.LittleEndian.AppendUint32(k, uint32(nTensors))
		return k
	}
	header := func(tensors, kv uint64) []byte {
		h := append([]byte(nil), b[:8]...)
		h = binary.LittleEndian.AppendUint64(h, tensors)
		return binary.LittleEndian.AppendUint64(h, kv)
	}

	p1 := append(header(0, nKV+3), b[kvStart:kvEnd]...)
	p1 = append(p1, splitKV(0)...)
	if len(p1)%align == 0 {
		t.Fatalf("part 1 ends aligned at %d bytes: the fixture would not exercise an unpadded end", len(p1))
	}
	p2 := append(header(nTensors, 3), splitKV(1)...)
	p2 = append(p2, b[kvEnd:tensorsEnd]...)
	for len(p2)%align != 0 {
		p2 = append(p2, 0)
	}
	p2 = append(p2, b[dataStart:]...)

	first := filepath.Join(dir, "m-00001-of-00002.gguf")
	if err := os.WriteFile(first, p1, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "m-00002-of-00002.gguf"), p2, 0o644); err != nil {
		t.Fatal(err)
	}
	return first
}

// TestSplitWithAMetadataOnlyFirstPart converts a split GGUF whose first part
// holds only metadata and ends before its data section's padding, and demands
// the container the whole file converts to.
func TestSplitWithAMetadataOnlyFirstPart(t *testing.T) {
	dir := t.TempDir()
	part := splitMetaOnly(t, stories260KGGUF(), dir)
	var out [2][]byte
	for i, src := range []string{stories260KGGUF(), part} {
		dst := filepath.Join(dir, filepath.Base(src)+".jlm")
		if _, err := FromGGUF(src, dst, jlm.Fingerprint{}); err != nil {
			t.Fatal(err)
		}
		var err error
		if out[i], err = os.ReadFile(dst); err != nil {
			t.Fatal(err)
		}
	}
	if !bytes.Equal(out[0], out[1]) {
		t.Fatalf("the split converts to %d bytes and the whole file to %d, not the same bytes", len(out[1]), len(out[0]))
	}
	t.Logf("split and whole convert to the same %d bytes", len(out[0]))
}
