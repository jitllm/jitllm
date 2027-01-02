package convert

import (
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// mergedRoles is every staging code the one block space writes as a block
// role of another code.
func mergedRoles() []jlm.Role {
	var out []jlm.Role
	for r := range jlm.Role(math.MaxUint16) {
		if _, ok := stagedRoleName(r); ok && blockRole(r) != r {
			out = append(out, r)
		}
	}
	return out
}

// mergedSource is one token block whose norm is role r.
func mergedSource(r jlm.Role) *jlm.Source {
	const k = 64
	f32 := func(n int) []byte {
		b := make([]byte, 4*n)
		for i := range n {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(1))
		}
		return b
	}
	t := func(role jlm.Role, block int32, b []byte, dims ...uint64) jlm.Tensor {
		e := jlm.Tensor{Role: role, Block: block, Index: -1, Type: jlm.TypeF32, NDim: uint8(len(dims)), Data: b, Name: "t"}
		copy(e.Dims[:], dims)
		return e
	}
	return &jlm.Source{
		Config: &jlm.Config{NLayer: 1, NEmbd: k, NHead: 1, NKVHead: 1, HeadDim: k, NRot: k,
			NFFN: k, NVocab: 8, NCtx: 128, RMSEps: 1e-5, RopeBase: 10000, EmbdScale: 1, AttnFactor: 1,
			Flags: jlm.FlagTiedEmbd},
		Vocab: &jlm.Vocab{Kind: jlm.VocabSPM, Tokens: []string{"<unk>", "a", "b", "c", "d", "e", "f", "g"},
			Scores: make([]float32, 8), Kinds: make([]jlm.TokenKind, 8),
			BOS: 0, EOS: -1, Unk: 0, Pad: -1, Sep: -1, Mask: -1},
		Tensors: []jlm.Tensor{t(jlm.RoleTokenEmbd, jlm.DenseBlock, f32(k*8), k, 8), t(r, 0, f32(k*k), k, k)},
	}
}

// TestEveryMergedRoleIsRefused plants each staging code the one block space
// merged into a block role: no container states it (the role is not valid,
// the writer refuses it, and a table holding it does not open), and the
// conversion writes it as the block role it is.
func TestEveryMergedRoleIsRefused(t *testing.T) {
	merged := mergedRoles()
	if len(merged) < 49 {
		t.Fatalf("VIOLATION: %d merged codes, fewer than the 49 staged", len(merged))
	}
	dir := t.TempDir()
	for _, r := range merged {
		to := blockRole(r)
		if r.Valid() || !to.Valid() {
			t.Errorf("code %d is valid %v and its block role %v valid %v", r, r.Valid(), to, to.Valid())
			continue
		}
		p := filepath.Join(dir, "m.jlm")
		if _, err := jlm.Write(p, mergedSource(r), jlm.Fingerprint{}); err == nil {
			t.Errorf("code %d was written", r)
		}
		// The planted table is a block's norm rewritten to code r: any block
		// role will do, and a norm needs no config to agree with it, as q's
		// and k's do (CheckQKNorm).
		h, err := jlm.Write(p, mergedSource(jlm.RoleAttnNorm), jlm.Fingerprint{})
		if err != nil {
			t.Fatal(err)
		}
		if err := plantRole(p, h, jlm.RoleAttnNorm, r); err != nil {
			t.Fatal(err)
		}
		if f, err := jlm.Open(p); err == nil {
			f.Close()
			t.Errorf("a table holding code %d opened", r)
		} else if !strings.Contains(err.Error(), "role code") {
			t.Errorf("a table holding code %d is refused as %v, not by its role", r, err)
		}
		staged := mergedSource(r)
		staged.Config.Blocks = jlm.BlockGraphs{Graphs: []string{""}, Of: []uint16{0}}
		run := blockRun{Blocks: 1, NEmbd: 64, NFFN: 64, NHead: 1, NKVHead: 1, HeadDim: 64,
			Graphs: &runGraphs{Graphs: []string{""}, Of: []uint16{0}}}
		out, err := oneBlockSpace(staged, []blockRun{run})
		if err != nil {
			t.Fatalf("code %d: %v", r, err)
		}
		if got := out.Tensors[1].Role; got != to {
			t.Errorf("code %d is written as %v, want %v", r, got, to)
		}
	}
}

// plantRole rewrites the first table entry of role from in the container at
// p to role to: the bytes a reader is handed, with nothing else moved.
func plantRole(p string, h *jlm.Header, from, to jlm.Role) error {
	b, err := os.ReadFile(p)
	if err != nil {
		return err
	}
	le := binary.LittleEndian
	tab := b[h.TabOff : h.TabOff+h.TabLen]
	for len(tab) > 0 {
		nd := int(tab[11])
		if jlm.Role(le.Uint16(tab)) == from {
			le.PutUint16(tab, uint16(to))
			return os.WriteFile(p, b, 0o644)
		}
		n := 12 + 8*nd + 24
		tab = tab[n+2+int(le.Uint16(tab[n:])):]
	}
	return errors.New("the table holds no such role")
}
