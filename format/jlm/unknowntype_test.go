package jlm_test

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// TestAnUnknownTypeCodeIsRefusedAtOpen writes a container, then its first
// tensor's type byte as each code this build does not read: the codes
// another build writes for the importance-matrix grids (20 to 26), one past
// the last code, the top byte, and the retired verbatim NVFP4 and MXFP8.
// Open refuses each naming the tensor, rather than reading its bytes as
// another type; the container as written opens, so the refusal is the
// code's.
func TestAnUnknownTypeCodeIsRefusedAtOpen(t *testing.T) {
	const k, rows = 64, 8
	q4 := make([]byte, rows*k/32*18)
	for i := 0; i < len(q4); i += 18 {
		binary.LittleEndian.PutUint16(q4[i:], 0x3800)
	}
	norm := make([]byte, k*4)
	for i := 0; i < k; i++ {
		binary.LittleEndian.PutUint32(norm[4*i:], 0x3F800000)
	}
	tensor := func(role jlm.Role, block int32, ty jlm.Type, dims []uint64, b []byte) jlm.Tensor {
		e := jlm.Tensor{Role: role, Block: block, Index: -1, Type: ty, NDim: uint8(len(dims)), Data: b, Name: role.String()}
		copy(e.Dims[:], dims)
		return e
	}
	src := &jlm.Source{
		Config: &jlm.Config{
			NLayer: 1, NEmbd: k, NHead: 1, NKVHead: 1, HeadDim: k, NRot: k, NFFN: k, NVocab: rows, NCtx: 128,
			RMSEps: 1e-5, RopeBase: 10000, EmbdScale: 1, AttnFactor: 1, Flags: jlm.FlagTiedEmbd,
		},
		Vocab: &jlm.Vocab{
			Kind: jlm.VocabSPM, Tokens: []string{"<unk>", "▁a", "▁b", "▁c"}, Scores: []float32{0, -1, -2, -3},
			Kinds: []jlm.TokenKind{jlm.TokenUnknown, jlm.TokenNormal, jlm.TokenNormal, jlm.TokenNormal},
			BOS:   0, EOS: -1, Unk: 0, Pad: -1, Sep: -1, Mask: -1, AddBOS: true, AddSpacePrefix: true, ByteFallback: true,
		},
		Tensors: []jlm.Tensor{
			tensor(jlm.RoleTokenEmbd, jlm.DenseBlock, jlm.TypeQ4, []uint64{k, rows}, q4),
			tensor(jlm.RoleAttnQ, 0, jlm.TypeQ4, []uint64{k, rows}, q4),
			tensor(jlm.RoleAttnNorm, 0, jlm.TypeF32, []uint64{k}, norm),
		},
	}
	dir := t.TempDir()
	good := filepath.Join(dir, "good"+jlm.Ext)
	if _, err := jlm.Write(good, src, jlm.Fingerprint{Host: "test"}); err != nil {
		t.Fatal(err)
	}
	f, err := jlm.Open(good)
	if err != nil {
		t.Fatalf("the container as written: %v", err)
	}
	first, at := f.Entries()[0], f.H.TabOff+10
	f.Close()
	raw, err := os.ReadFile(good)
	if err != nil {
		t.Fatal(err)
	}
	if jlm.Type(raw[at]) != first.Type {
		t.Fatalf("byte %d is %d, the first tensor's type %v: the gate patches the wrong byte", at, raw[at], first.Type)
	}
	var codes []jlm.Type
	for c := jlm.Type(20); c <= 26; c++ {
		codes = append(codes, c)
	}
	codes = append(codes, jlm.TypeNV4P+1, 255, jlm.TypeNV4, jlm.TypeMX8)
	for _, c := range codes {
		bad := append([]byte(nil), raw...)
		bad[at] = byte(c)
		p := filepath.Join(dir, fmt.Sprintf("code%d%s", c, jlm.Ext))
		if err := os.WriteFile(p, bad, 0o644); err != nil {
			t.Fatal(err)
		}
		f, err := jlm.Open(p)
		if err == nil {
			f.Close()
			t.Errorf("type code %d opened: its tensor would be read as another type", c)
			continue
		}
		if !strings.Contains(err.Error(), first.Role.String()) {
			t.Errorf("type code %d is refused without naming its tensor: %v", c, err)
		}
		if !jlm.Retired(c) && !strings.Contains(err.Error(), fmt.Sprintf("type code %d", c)) {
			t.Errorf("type code %d is refused without naming the code: %v", c, err)
		}
	}
}
