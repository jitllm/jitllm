package jlm

import (
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// smallSource is a small model as a converter hands it over: one block, a
// tied embedding and a vocabulary of eight.
func smallSource() *Source {
	const k, rows = 64, 8
	var ts []Tensor
	add := func(role Role, block int32, ty Type, b []byte, dims ...uint64) {
		e := Tensor{Role: role, Block: block, Index: -1, Type: ty, NDim: uint8(len(dims)), Data: b, Name: role.String()}
		copy(e.Dims[:], dims)
		ts = append(ts, e)
	}
	add(RoleTokenEmbd, DenseBlock, TypeQ4, q4Rows(1, k, rows), k, rows)
	add(RoleAttnQ, 0, TypeQ4, q4Rows(2, k, rows), k, rows)
	add(RoleAttnNorm, 0, TypeF32, f32Vec(k, 1), k)
	return &Source{
		Config: &Config{NLayer: 1, NEmbd: k, NHead: 1, NKVHead: 1, HeadDim: k, NRot: k,
			NFFN: k, NVocab: rows, NCtx: 128, RMSEps: 1e-5, RopeBase: 10000, EmbdScale: 1, AttnFactor: 1,
			Flags: FlagTiedEmbd},
		Vocab: &Vocab{Kind: VocabSPM, Tokens: []string{"<unk>", "a", "b", "c", "d", "e", "f", "g"},
			Scores: make([]float32, rows), Kinds: make([]TokenKind, rows),
			BOS: 0, EOS: -1, Unk: 0, Pad: -1, Sep: -1, Mask: -1},
		Tensors: ts,
	}
}

// q4Rows is rows rows of k Q4 weights, every block's scale a half.
func q4Rows(seed byte, k, rows int) []byte {
	b := make([]byte, rows*k/32*18)
	for i := 0; i < len(b); i += 18 {
		binary.LittleEndian.PutUint16(b[i:], 0x3800)
		for j := 2; j < 18; j++ {
			b[i+j] = seed + byte(i+j)
		}
	}
	return b
}

// f32Vec is n floats of v.
func f32Vec(n int, v float32) []byte {
	b := make([]byte, 4*n)
	for i := range n {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(v))
	}
	return b
}

// setVersion stamps the container at p as version v: the word a reader
// refuses on.
func setVersion(p string, v uint32) error {
	f, err := os.OpenFile(p, os.O_RDWR, 0)
	if err != nil {
		return err
	}
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], v)
	_, err = f.WriteAt(b[:], 8)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	return err
}

// TestV39IsRefusedNamingConvert holds that a container this build does not
// read -- the one before the one block space, the oldest a build read before
// it, and any other -- is refused with the convert command, never opened,
// migrated or upgraded.
func TestV39IsRefusedNamingConvert(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "m"+Ext)
	if _, err := Write(p, smallSource(), Fingerprint{Host: "test", Writer: "test"}); err != nil {
		t.Fatal(err)
	}
	f, err := Open(p)
	if err != nil {
		t.Fatalf("VIOLATION: this build's own container does not open, so every refusal below proves nothing: %v", err)
	}
	f.Close()
	for _, v := range []uint32{31, 39, Version - 1, Version + 1} {
		if err := setVersion(p, v); err != nil {
			t.Fatal(err)
		}
		_, err := Open(p)
		var ve *VersionError
		switch {
		case err == nil:
			t.Errorf("a version %d container opened in a build that reads %d", v, Version)
		case !errors.As(err, &ve) || ve.Have != v:
			t.Errorf("a version %d container is refused as %v, not as a version error naming it", v, err)
		case !strings.Contains(err.Error(), "jitllm convert"):
			t.Errorf("a version %d container's refusal names no command: %v", v, err)
		}
	}
}

// oneBlockSpaceSource is two blocks keeping a history and two over a
// request's rows after them, each of a page of its own size, with a record
// and a graph for every block and the input's program in the front table.
func oneBlockSpaceSource() *Source {
	src := smallSource()
	c := src.Config
	c.NLayer = 2
	const k = 64
	add := func(role Role, block int32, b []byte, dims ...uint64) {
		e := Tensor{Role: role, Block: block, Index: -1, Type: TypeF32, NDim: uint8(len(dims)), Data: b, Name: role.String()}
		copy(e.Dims[:], dims)
		src.Tensors = append(src.Tensors, e)
	}
	add(RoleAttnQ, 1, f32Vec(k*k, 0.5), k, k)
	add(RoleAttnNorm, 1, f32Vec(k, 1), k)
	// The blocks over a request's rows read the same roles, each on its own
	// page and at a width of its own.
	add(RoleAttnQ, 2, f32Vec(32*4, 0.25), 32, 4)
	add(RoleAttnNorm, 2, f32Vec(32, 1), 32)
	add(RoleAttnQ, 3, f32Vec(32*256, 0.25), 32, 256)
	own := c.ModelGeom()
	var act ExprBuilder
	act.GELUTanh(Operand(0))
	in := Geom{NEmbd: 32, NHead: 2, NKVHead: 2, HeadDim: 16, NFFN: 64, Norm: NormLayer, Eps: 1e-6, NonCausal: true, Act: Expr{Terms: act.T}}
	c.Geoms = []Geom{own, own, in, in}
	for b := range 4 {
		c.Blocks.SetBlock(b, "block")
	}
	c.Front = FrontGraphs{Names: []string{FrontInputPixels, FrontRows}, Graphs: []string{"entry", "rows"}}
	return src
}

// TestOneBlockSpace holds the container to one block space: one page table
// with a page of its own size for every block, a record and a graph for
// every block, the blocks keeping a history first, and the programs outside
// the blocks in the front table. Each violation of it is refused.
func TestOneBlockSpace(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "one"+Ext)
	if _, err := Write(p, oneBlockSpaceSource(), Fingerprint{Host: "test", Writer: "test"}); err != nil {
		t.Fatal(err)
	}
	f, err := Open(p)
	if err != nil {
		t.Fatal(err)
	}
	c := f.Config()
	if f.Blocks() != 4 || int(f.H.NBlocks) != 4 || len(c.Geoms) != 4 || len(c.Blocks.Of) != 4 || c.HistoryBlocks() != 2 {
		t.Fatalf("VIOLATION: %d blocks over %d pages, %d records, %d graphs, %d keeping a history; want 4, 4, 4, 4 and 2",
			f.Blocks(), f.H.NBlocks, len(c.Geoms), len(c.Blocks.Of), c.HistoryBlocks())
	}
	// Each page is its own block's paged tensors' planes and no more: mixed
	// sizes, none the widest block's.
	want := make([]uint64, 4)
	for i := range f.Entries() {
		e := &f.Entries()[i]
		if e.Block < 0 || f.InDense(e) {
			continue
		}
		qs, d, sc := f.SpanLen(e)
		want[e.Block] += qs + d + sc
	}
	sizes := []uint64{f.PageSize(0), f.PageSize(1), f.PageSize(2), f.PageSize(3)}
	for b := range want {
		want[b] = max(alignUp(want[b]), Align)
	}
	if !equalU64(sizes, want) || sizes[3] <= sizes[2] || sizes[1] <= sizes[0] {
		t.Errorf("VIOLATION: the pages are %v bytes, want each its own block's, %v", sizes, want)
	}
	for b := 1; b < 4; b++ {
		if f.PageOff(b) != f.PageOff(b-1)+f.PageSize(b-1) {
			t.Errorf("VIOLATION: page %d is at %d, not after page %d's %d bytes at %d", b, f.PageOff(b), b-1, f.PageSize(b-1), f.PageOff(b-1))
		}
	}
	if e, ok := f.Find(RoleAttnQ, 3, -1); !ok || f.BlockOf(e) != 3 || e.Dims[1] != 256 {
		t.Errorf("VIOLATION: block 3's query reads back as %+v (%v)", e, ok)
	}
	if !f.TakesPictures() || c.Front.Graph(FrontRows) != "rows" {
		t.Errorf("VIOLATION: the front table reads back as %v", c.Front.Names)
	}
	f.Close()

	for _, tc := range []struct {
		name, want string
		break_     func(*Source)
	}{
		{"a record short of the graphs", "blocks' records for", func(s *Source) { s.Config.Geoms = s.Config.Geoms[:3] }},
		{"a history after a block keeping none", "keeps a history after", func(s *Source) {
			s.Config.Geoms[3] = s.Config.ModelGeom()
		}},
		{"fewer blocks keeping a history than the model runs", "keep a history and the model runs", func(s *Source) {
			s.Config.Geoms[1] = s.Config.Geoms[2]
		}},
		{"an input program written twice", "", func(s *Source) {
			s.Config.Front.Names[1] = FrontInputPixels
		}},
	} {
		src := oneBlockSpaceSource()
		tc.break_(src)
		q := filepath.Join(dir, "bad"+Ext)
		_, err := Write(q, src, Fingerprint{Host: "test", Writer: "test"})
		if err == nil {
			var g *File
			if g, err = Open(q); err == nil {
				g.Close()
			}
		}
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: %v, want a refusal naming %q", tc.name, err, tc.want)
		}
	}
}

func equalU64(a, b []uint64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
