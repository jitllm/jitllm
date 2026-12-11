package jlm_test

import (
	"bytes"
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
)

// mixedExpertSource is a two-block mixture whose blocks' experts are in
// different formats, as a dynamic quant's are: block 0's in Q8, block 1's in
// Q4_0, so block 0's expert sets the expert page size and block 1's leaves
// part of every one of its pages empty.
func mixedExpertSource(t *testing.T) (*jlm.Source, map[jlm.Role][]byte) {
	t.Helper()
	const k, rows, nExp = 256, 32, 4
	rng := rand.New(rand.NewPCG(3, 5))
	quant := func(n, block int) []byte {
		b := make([]byte, n*k/32*block)
		for i := 0; i < len(b); i += block {
			binary.LittleEndian.PutUint16(b[i:], 0x3000+uint16(rng.IntN(0x800)))
			for j := 2; j < block; j++ {
				b[i+j] = byte(rng.Uint32())
			}
		}
		return b
	}
	var ts []jlm.Tensor
	add := func(role jlm.Role, block int32, ty jlm.Type, dims []uint64, b []byte) {
		e := jlm.Tensor{Role: role, Block: block, Index: -1, Type: ty,
			NDim: uint8(len(dims)), Data: b, Name: role.String()}
		copy(e.Dims[:], dims)
		ts = append(ts, e)
	}
	narrow := map[jlm.Role][]byte{}
	add(jlm.RoleTokenEmbd, jlm.DenseBlock, jlm.TypeQ4, []uint64{k, 8}, quant(8, 18))
	for b := int32(0); b < 2; b++ {
		add(jlm.RoleAttnQ, b, jlm.TypeQ4, []uint64{k, k}, quant(k, 18))
		for _, role := range []jlm.Role{jlm.RoleExpGateBank, jlm.RoleExpDownBank} {
			ty, block := jlm.TypeQ8, 34
			if b == 1 {
				ty, block = jlm.TypeQ4, 18
			}
			raw := quant(rows*nExp, block)
			add(role, b, ty, []uint64{k, rows, nExp}, raw)
			if b == 1 {
				narrow[role] = raw
			}
		}
	}
	return &jlm.Source{
		Config: &jlm.Config{NLayer: 2, NEmbd: k, NHead: 1, NKVHead: 1,
			HeadDim: k, NRot: k, NFFN: k, NVocab: 8, NCtx: 128, RMSEps: 1e-5, RopeBase: 10000,
			EmbdScale: 1, AttnFactor: 1, NExpert: nExp, NExpertUsed: 2},
		Vocab: &jlm.Vocab{Kind: jlm.VocabBPE, Tokens: []string{"a", "b", "c", "d", "e", "f", "g", "h"},
			Kinds: make([]jlm.TokenKind, 8), BOS: -1, EOS: -1, Unk: -1, Pad: -1, Sep: -1, Mask: -1},
		Tensors: ts,
	}, narrow
}

// TestExpertPagesReadOnlyTheirSheets accounts for every byte of a mixture
// whose blocks' experts differ in size: the expert pages are the widest
// block's size, and a narrower block's page-in reads and holds its sheets
// alone, never the padding past them. The budget a page is charged is what
// it holds, so room for two narrow pages holds two.
func TestExpertPagesReadOnlyTheirSheets(t *testing.T) {
	src, narrow := mixedExpertSource(t)
	dst := filepath.Join(t.TempDir(), "m.jlm")
	h, err := jlm.Write(dst, src, jlm.Fingerprint{Host: "t"})
	if err != nil {
		t.Fatal(err)
	}
	c, err := jlm.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	align := func(n uint64) uint64 { return (n + jlm.Align - 1) &^ (jlm.Align - 1) }
	sheetBytes := map[int32]uint64{}
	for i := range c.Entries() {
		e := &c.Entries()[i]
		if !c.ExpertPaged(e) {
			continue
		}
		qs, d, sc, _, err := c.SheetSpan(e)
		if err != nil {
			t.Fatal(err)
		}
		sheetBytes[e.Block] += align(qs) + align(d) + align(sc)
	}
	wide, thin := sheetBytes[0], sheetBytes[1]
	if thin == 0 || thin >= wide {
		t.Fatalf("block 1's expert is %d bytes and block 0's %d; the fixture wants it narrower", thin, wide)
	}
	if h.ExpPageSize != wide {
		t.Fatalf("expert pages of %d bytes; the widest block's expert is %d", h.ExpPageSize, wide)
	}

	// Every byte of the file: the pages hold the sheets and the padding the
	// narrow block leaves, and nothing follows them.
	st, err := os.Stat(dst)
	if err != nil {
		t.Fatal(err)
	}
	nExp := uint64(src.Config.NExpert)
	if want := h.ExpDataOff + uint64(h.NExpPages)*h.ExpPageSize; uint64(st.Size()) != want {
		t.Fatalf("container is %d bytes, its layout %d", st.Size(), want)
	}
	if pad := uint64(h.NExpPages)*h.ExpPageSize - nExp*(wide+thin); pad != nExp*(wide-thin) {
		t.Fatalf("expert padding %d, want the narrow block's %d", pad, nExp*(wide-thin))
	}

	gate, _ := c.Find(jlm.RoleExpGateBank, 1, -1)
	var read uint64
	for x := range int(nExp) {
		for b, want := range map[int32]uint64{0: wide, 1: thin} {
			e, _ := c.Find(jlm.RoleExpGateBank, b, -1)
			_, n := c.PageBounds(c.ExpertPage(e, x))
			if n != want {
				t.Fatalf("block %d expert %d's page reads %d bytes, its sheets are %d", b, x, n, want)
			}
			read += n
		}
	}
	if read != nExp*(wide+thin) {
		t.Fatalf("a page-in of every expert reads %d bytes, the sheets are %d", read, nExp*(wide+thin))
	}
	if got := c.ExpertPageBytes(1); got != thin {
		t.Fatalf("ExpertPageBytes(1) = %d, want %d", got, thin)
	}
	if got := c.ExpertPageBytes(0); got != wide {
		t.Fatalf("ExpertPageBytes(0) = %d, want %d", got, wide)
	}

	// The narrow block's sheets read back whole from pages read to their
	// extent.
	// Off the heap and on it the frames are the expert reservation's; given
	// a device's memory they are its frames, as a card's staging is.
	for _, opts := range [][]jlm.FramesOption{nil, {jlm.OnHeap()}, {jlm.WithFrameMemory(alignedMem{})}} {
		cf := framesOf(t, c, opts...)
		for _, role := range []jlm.Role{jlm.RoleExpGateBank, jlm.RoleExpDownBank} {
			e, _ := c.Find(role, 1, -1)
			raw := narrow[role]
			per := len(raw) / int(nExp)
			for x := range int(nExp) {
				if err := cf.EnsurePage(c.ExpertPage(e, x)); err != nil {
					t.Fatal(err)
				}
				qs, d, sc := cf.Sheet(e, x)
				q, _ := jlm.Packer(e.Type)
				wq, wd, wsc, err := layout.PackWeights(q, raw[x*per:(x+1)*per], int(e.Dims[1]), int(e.Dims[0]))
				if err != nil {
					t.Fatal(err)
				}
				if !bytes.Equal(qs, jlm.U32Bytes(wq)) || !bytes.Equal(d, jlm.U32Bytes(wd)) ||
					!bytes.Equal(sc, jlm.U32Bytes(wsc)) {
					t.Fatalf("%v expert %d: sheet bytes are not the packer's", role, x)
				}
			}
		}
		if got := cf.Held(); got != nExp*thin {
			t.Fatalf("the narrow block's %d pages hold %d bytes, their sheets %d", nExp, got, nExp*thin)
		}

		// Room for two narrow pages holds two.
		cf.ReleasePages()
		cf.SetBudget(2 * thin)
		for x := range 2 {
			if err := cf.EnsurePage(c.ExpertPage(gate, x)); err != nil {
				t.Fatal(err)
			}
		}
		if !cf.Resident(c.ExpertPage(gate, 0)) || !cf.Resident(c.ExpertPage(gate, 1)) {
			t.Fatalf("a budget of two narrow pages (%d bytes) kept %d bytes, not both pages", 2*thin, cf.Held())
		}
		cf.ReleasePages()
	}
}

// alignedMem is frame memory from the heap, Align-aligned.
type alignedMem struct{}

func (alignedMem) Map(n int) ([]byte, error) {
	b := make([]byte, n+jlm.Align)
	o := int(jlm.Align - uintptr(unsafe.Pointer(unsafe.SliceData(b)))%jlm.Align)
	return b[o : o+n : o+n], nil
}

func (alignedMem) Unmap([]byte) {}
