package jlm_test

import (
	"bytes"
	"encoding/binary"
	"math/rand/v2"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// sheetBankSource is a one-block mixture whose expert page holds two banks
// whose sheets are several fill chunks each: the layout that tells a reader
// after one bank's sheet from one that takes the whole page.
func sheetBankSource(nExp int) *jlm.Source {
	const k, rows = 256, 128
	rng := rand.New(rand.NewPCG(11, 13))
	q4 := func(n int) []byte {
		b := make([]byte, n*k/32*18)
		for i := 0; i < len(b); i += 18 {
			binary.LittleEndian.PutUint16(b[i:], 0x3000+uint16(rng.IntN(0x800)))
			for j := 2; j < 18; j++ {
				b[i+j] = byte(rng.Uint32())
			}
		}
		return b
	}
	f32 := func(n int) []byte {
		b := make([]byte, n*4)
		for i := range n {
			binary.LittleEndian.PutUint32(b[4*i:], 0x3F000000+rng.Uint32()&0xFFFF)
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
	add(jlm.RoleTokenEmbd, jlm.DenseBlock, jlm.TypeQ4, []uint64{k, 8}, q4(8))
	add(jlm.RoleAttnQ, 0, jlm.TypeQ4, []uint64{k, k}, q4(k))
	add(jlm.RoleExpGateBank, 0, jlm.TypeQ4, []uint64{k, rows, uint64(nExp)}, q4(rows*nExp))
	add(jlm.RoleExpDownBank, 0, jlm.TypeF32, []uint64{rows, k, uint64(nExp)}, f32(k*rows*nExp))
	return &jlm.Source{
		Config: &jlm.Config{NLayer: 1, NEmbd: k, NHead: 1, NKVHead: 1,
			HeadDim: k, NRot: k, NFFN: k, NVocab: 8, NCtx: 128, RMSEps: 1e-5, RopeBase: 10000,
			EmbdScale: 1, AttnFactor: 1, NExpert: uint32(nExp), NExpertUsed: 1},
		Vocab: &jlm.Vocab{Kind: jlm.VocabBPE, Tokens: []string{"a", "b", "c", "d", "e", "f", "g", "h"},
			Kinds: make([]jlm.TokenKind, 8), BOS: -1, EOS: -1, Unk: -1, Pad: -1, Sep: -1, Mask: -1},
		Tensors: ts,
	}
}

// bankEntries is the two expert banks of block 0, gate first.
func bankEntries(t *testing.T, c *jlm.File) []*jlm.Entry {
	t.Helper()
	var out []*jlm.Entry
	for _, role := range []jlm.Role{jlm.RoleExpGateBank, jlm.RoleExpDownBank} {
		es := c.Entries()
		found := false
		for i := range es {
			if es[i].Role == role && es[i].Block == 0 {
				out = append(out, &es[i])
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("no %v in block 0", role)
		}
	}
	return out
}

// TestHoldingASheetReadsThatBankAlone holds one bank's sheet of an expert page
// and checks that the read stops there. An expert page carries every bank's
// sheet for that expert, so a walk bank by bank -- which is how a resident
// bank's upload assembles one -- meets each page once per bank; over a
// staging too small to keep the page, taking the page whole read it again for
// every bank. The violation arm is that whole-page hold.
func TestHoldingASheetReadsThatBankAlone(t *testing.T) {
	const nExp = 3
	dst := filepath.Join(t.TempDir(), "m.jlm")
	if _, err := jlm.Write(dst, sheetBankSource(nExp), jlm.Fingerprint{Host: "t"}); err != nil {
		t.Fatal(err)
	}

	// Walk bank by bank with room for one page, counting the bytes the file
	// served and keeping every sheet it handed back.
	walk := func(whole bool) (int64, [][]byte, uint64) {
		c, err := jlm.Open(dst)
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		first := c.FirstExpertPage(0)
		if first < 0 {
			t.Fatal("block 0 has no expert page")
		}
		_, pageSize := c.PageBounds(first)
		fr := framesOf(t, c)
		fr.SetBudget(pageSize)
		var got [][]byte
		for _, e := range bankEntries(t, c) {
			for x := range nExp {
				p := c.ExpertPage(e, x)
				if p < 0 {
					t.Fatalf("%v expert %d has no page", e.Role, x)
				}
				rs := c.SheetRanges(e, x, nil)
				if len(rs) == 0 {
					t.Fatalf("%v expert %d names no sheet range", e.Role, x)
				}
				var n uint64
				for _, r := range rs {
					n += r.N
				}
				if n >= pageSize {
					t.Fatalf("%v's sheet names %d bytes of a %d-byte expert page; a bank's sheet is a part of it",
						e.Role, n, pageSize)
				}
				if whole {
					off, size := c.PageBounds(p)
					rs = []jlm.Range{{Off: off, N: size}}
				}
				l, err := fr.Hold(p, rs)
				if err != nil {
					t.Fatalf("%v expert %d: %v", e.Role, x, err)
				}
				qs, d, sc := fr.Sheet(e, x)
				if len(qs) == 0 {
					t.Fatalf("%v expert %d came back empty", e.Role, x)
				}
				got = append(got, bytes.Clone(qs), bytes.Clone(d), bytes.Clone(sc))
				l.Release()
			}
		}
		return int64(c.PagedBytes()), got, pageSize
	}
	narrow, sheetsNarrow, pageSize := walk(false)
	wide, sheetsWide, _ := walk(true)

	// A narrower read is only a win if it still read what Sheet cuts.
	if len(sheetsNarrow) != len(sheetsWide) {
		t.Fatalf("%d sheet planes against %d", len(sheetsNarrow), len(sheetsWide))
	}
	for i := range sheetsNarrow {
		if !bytes.Equal(sheetsNarrow[i], sheetsWide[i]) {
			t.Fatalf("sheet plane %d differs between a sheet-wide and a page-wide hold", i)
		}
	}
	if narrow == 0 || wide == 0 {
		t.Fatalf("the walks read %d and %d bytes of a %d-byte page; nothing was read", narrow, wide, pageSize)
	}
	// Two banks share the page, so taking it whole reads it twice over.
	if want := wide * 3 / 4; narrow > want {
		t.Fatalf("a bank-by-bank walk read %d bytes holding each bank's sheet, %d holding the page whole; "+
			"two banks in a page want about half", narrow, wide)
	}
}
