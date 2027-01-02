package jlm

import (
	"reflect"
	"slices"
	"strings"
	"testing"
)

// TestGeomsRoundTrip holds the blocks' records to the config's contract:
// they round-trip, a config without them reads every block at the model's,
// the blocks keeping a history come first, and a record no block can run is
// refused.
func TestGeomsRoundTrip(t *testing.T) {
	base := func() *Config {
		return &Config{NLayer: 4, NEmbd: 64, NHead: 4, NKVHead: 1, HeadDim: 32, NRot: 32,
			NFFN: 128, NVocab: 1000, RMSEps: 1e-6, RopeBase: 1e6, SWAWindow: 64, SWAPeriod: 2}
	}
	kept := func(nkv, hd, nrot, ffn uint32) Geom {
		g := base().ModelGeom()
		g.NKVHead, g.HeadDim, g.NRot, g.NFFN = nkv, hd, nrot, ffn
		return g
	}
	c := base()
	c.Geoms = []Geom{kept(2, 16, 16, 128), kept(1, 32, 32, 128), kept(2, 16, 16, 256), kept(1, 32, 32, 256)}
	got, err := decodeConfig(encodeConfig(c))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got.Geoms, c.Geoms) || got.HeadDimAt(2) != 16 || got.NKVHeadAt(0) != 2 || got.NFFNAt(3) != 256 {
		t.Fatalf("round trip: %v", got.Geoms)
	}
	plain, err := decodeConfig(encodeConfig(base()))
	if err != nil || plain.Geoms != nil || plain.HeadDimAt(0) != 32 || plain.NFFNAt(3) != 128 {
		t.Fatalf("a config without records read as %v (%v)", plain.Geoms, err)
	}

	// Blocks over a request's rows after them: one of the repeated kind on
	// a rotary of their own, and one running a program of its own over a
	// grid, reading the one before it.
	mixed := base()
	mixed.Rotaries = []StatedRope{{Dim: 16, Base: 1e4, Runs: []StatedRopeRun{{Pairs: 4}}}}
	var act ExprBuilder
	act.GELUTanh(Operand(0))
	in := Geom{NEmbd: 32, NHead: 2, NKVHead: 2, HeadDim: 16, NFFN: 64, Norm: NormLayer, Eps: 1e-6, Rotary: 1, NonCausal: true, Act: Expr{Terms: act.T}}
	chained := Geom{NEmbd: 32, Rows: 16, NonCausal: true, From: []int32{4, ChainBounds}}
	mixed.Geoms = append(slices.Clone(c.Geoms), in, chained)
	got, err = decodeConfig(encodeConfig(mixed))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got.Geoms, mixed.Geoms) || got.HistoryBlocks() != 4 {
		t.Fatalf("round trip of blocks over a request's rows: %v, %d keep a history", got.Geoms, got.HistoryBlocks())
	}

	for _, tc := range []struct {
		name string
		gs   []Geom
		want string
	}{
		{"kv heads that do not group", []Geom{kept(3, 16, 16, 128), kept(1, 32, 32, 128), kept(1, 32, 32, 128), kept(1, 32, 32, 128)}, "block 0's 3 kv heads"},
		{"a rotary past its head", []Geom{kept(1, 16, 32, 128), kept(1, 32, 32, 128), kept(1, 32, 32, 128), kept(1, 32, 32, 128)}, "block 0's rotary width 32 on a 16-wide head"},
		{"no feed-forward", []Geom{kept(1, 32, 32, 0), kept(1, 32, 32, 128), kept(1, 32, 32, 128), kept(1, 32, 32, 128)}, "block 0 has no feed-forward width"},
		{"too few keep a history", append(slices.Clone(c.Geoms)[:3], in), "3 blocks keep a history and the model runs 4"},
		{"a history after a block keeping none", append(slices.Clone(c.Geoms), in, kept(1, 32, 32, 128)), "block 5 keeps a history after block 4"},
		{"a program of its own stating heads", append(slices.Clone(c.Geoms), Geom{NEmbd: 32, Rows: 16, NHead: 2}), "runs a program of its own over 16 rows"},
		{"a source after it", append(slices.Clone(c.Geoms), Geom{NEmbd: 32, Rows: 16, From: []int32{5}}), "block 4 reads block 5"},
		{"a rotary nobody states", append(slices.Clone(c.Geoms), Geom{NEmbd: 32, NHead: 2, NKVHead: 2, HeadDim: 16, Norm: NormRMS, Eps: 1e-6, Rotary: 2}), "turns by rotary 2 of 1"},
	} {
		bad := base()
		bad.Rotaries = mixed.Rotaries
		bad.Geoms = tc.gs
		if _, err := decodeConfig(encodeConfig(bad)); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: %v, want %q", tc.name, err, tc.want)
		}
	}
}
