package jlm

import (
	"encoding/binary"
	"errors"
	"math"
	"path/filepath"
	"testing"
)

// TestEveryVersionHasItsMigration holds the floor and the chain to each
// other. There is no chain today: OldestMigrated is Version, every container
// below it is refused and reconverted, and the steps are gone -- a step
// reaching below 36 is what kept a per-modality record alive in a format that
// states none, and the sources every container was made from sit beside it.
//
// The gate is what bites when that changes. A floor below Version with no
// steps to reach it fails, a hole inside a chain fails, and a step from below
// the floor fails as dead weight for a version nothing carries. Moving the
// floor is a decision, so it is a number here.
func TestEveryVersionHasItsMigration(t *testing.T) {
	if OldestMigrated > Version {
		t.Fatalf("the floor is version %d and this build writes %d", OldestMigrated, Version)
	}
	// Either there is no chain and the floor says so, or the chain is whole
	// from the floor up. Anything else is a floor that lies.
	if OldestMigrated == Version {
		for v := uint32(0); v < Version; v++ {
			if migrationFor(v) != nil {
				t.Errorf("the floor is Version (%d), so nothing migrates, and there is a step from %d",
					Version, v)
			}
			if Upgradable(v) {
				t.Errorf("the floor is Version (%d) and version %d upgrades", Version, v)
			}
		}
	} else {
		if migrationFor(Version-1) == nil {
			t.Fatalf("Version is %d, the floor is %d and there is no migration from %d: "+
				"every bump inside the chain adds one", Version, OldestMigrated, Version-1)
		}
		if !Upgradable(OldestMigrated) {
			t.Fatalf("version %d no longer upgrades to %d: a migration in the chain is missing",
				OldestMigrated, Version)
		}
		if migrationFor(OldestMigrated-1) != nil {
			t.Fatalf("a migration from version %d, below the floor of %d: a version no container carries "+
				"is refused and reconverted, never migrated", OldestMigrated-1, OldestMigrated)
		}
		for v := uint32(0); v < OldestMigrated; v++ {
			if Upgradable(v) {
				t.Errorf("version %d upgrades and the floor is %d", v, OldestMigrated)
			}
		}
	}
	for v := uint32(0); v < 1000; v++ {
		if migrationFor(v) != nil && v >= Version {
			t.Errorf("a migration from version %d, which is not older than %d", v, Version)
		}
	}
}

// TestAContainerBelowTheFloorIsRefusedAndNamed: a container this build does
// not read is refused with the convert command, not opened and run. With no
// chain that is every older version, so this is the only way an old artefact
// is handled and it must say what to do about it.
func TestAContainerBelowTheFloorIsRefusedAndNamed(t *testing.T) {
	if Version == 0 {
		t.Fatal("Version is 0, so there is no older version to refuse")
	}
	dir := t.TempDir()
	p := filepath.Join(dir, "old"+Ext)
	if _, err := Write(p, smallSource(), Fingerprint{Host: "test", Writer: "test"}); err != nil {
		t.Fatal(err)
	}
	// Stamped back a version: there is one shape a container can be, so an
	// older one is made by changing the word that says what this is rather
	// than by writing older bytes -- and the word is what a reader refuses on.
	if err := setVersion(p, Version-1); err != nil {
		t.Fatal(err)
	}
	_, err := Open(p)
	if err == nil {
		t.Fatalf("a version %d container opened in a build that reads %d", Version-1, Version)
	}
	var ve *VersionError
	if !errors.As(err, &ve) {
		t.Fatalf("a version %d container is refused as %v, not as a version error", Version-1, err)
	}
	if ve.Upgradable {
		t.Errorf("version %d reports it can be upgraded and there is no step from it", Version-1)
	}
	if from, uerr := Upgrade(p); uerr == nil {
		t.Errorf("upgrading a version %d container reported it came from %d", Version-1, from)
	}
}

// smallSource is a small model as a converter hands it over: one block, a
// tied embedding and a vocabulary of eight.
func smallSource() *Source {
	const k, rows = 64, 8
	q4 := func(seed byte) []byte {
		b := make([]byte, rows*k/32*18)
		for i := 0; i < len(b); i += 18 {
			binary.LittleEndian.PutUint16(b[i:], 0x3800)
			for j := 2; j < 18; j++ {
				b[i+j] = seed + byte(i+j)
			}
		}
		return b
	}
	vec := func(n int, f func(i int) float32) []byte {
		b := make([]byte, 4*n)
		for i := 0; i < n; i++ {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f(i)))
		}
		return b
	}
	var ts []Tensor
	add := func(role Role, block int32, ty Type, b []byte, dims ...uint64) {
		e := Tensor{Role: role, Block: block, Index: -1, Type: ty, NDim: uint8(len(dims)), Data: b, Name: role.String()}
		copy(e.Dims[:], dims)
		ts = append(ts, e)
	}
	add(RoleTokenEmbd, DenseBlock, TypeQ4, q4(1), k, rows)
	add(RoleAttnQ, 0, TypeQ4, q4(2), k, rows)
	add(RoleAttnNorm, 0, TypeF32, vec(k, func(int) float32 { return 1 }), k)
	src := &Source{
		Config: &Config{NLayer: 1, NEmbd: k, NHead: 1, NKVHead: 1, HeadDim: k, NRot: k,
			NFFN: k, NVocab: rows, NCtx: 128, RMSEps: 1e-5, RopeBase: 10000, EmbdScale: 1, AttnFactor: 1,
			Flags: FlagTiedEmbd},
		Vocab: &Vocab{Kind: VocabSPM, Tokens: []string{"<unk>", "a", "b", "c", "d", "e", "f", "g"},
			Scores: make([]float32, rows), Kinds: make([]TokenKind, rows),
			BOS: 0, EOS: -1, Unk: 0, Pad: -1, Sep: -1, Mask: -1},
	}
	src.Tensors = ts
	return src
}

func firstDiff(a, b []byte) string {
	for i := 0; i < min(len(a), len(b)); i++ {
		if a[i] != b[i] {
			return ", first difference at byte " + itoa(uint64(i))
		}
	}
	return ""
}
