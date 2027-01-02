package jlm

import (
	"encoding/binary"
	"testing"
)

// The stored granularity must be the smallest span a reader asks for on its
// own, and it must be what the pager then uses. It is stored in the header
// rather than set as a package global, so there is no ordering to get wrong.
// The expectation is computed from kernels.PackedWords, not from chunkFor's own
// formula.
func TestTheStoredChunkIsTheSmallestRequestedSpan(t *testing.T) {
	for _, tc := range []struct {
		name string
		es   []Entry
		want uint64
	}{{
		// A routed bank lives in expert pages, which are read whole, so its
		// planes must not drag the block pages' granularity down to a d plane.
		name: "bank is read whole",
		es: []Entry{{Role: RoleExpGateBank, Type: TypeQ4S, NDim: 3,
			Dims: [4]uint64{2048, 512, 512, 0}}},
		want: 1 << 20,
	}, {
		// An ordinary 2-D weight is one sheet, and its planes are still asked
		// for separately.
		name: "dense weight",
		es: []Entry{{Role: RoleAttnQ, Type: TypeQ4S, NDim: 2,
			Dims: [4]uint64{2048, 2048, 0, 0}}},
	}, {
		// Nothing paged: every entry is dense-region or expanded, so there is
		// no smallest request and the cap stands.
		name: "nothing paged",
		es: []Entry{
			{Role: RoleAttnQ, Type: TypeQ4S, NDim: 2, Block: DenseBlock,
				Dims: [4]uint64{2048, 2048, 0, 0}},
			{Role: RoleAttnNorm, Type: TypeF32, NDim: 1, Dims: [4]uint64{2048, 0, 0, 0}},
		},
		want: 1 << 20,
	}} {
		t.Run(tc.name, func(t *testing.T) {
			want := tc.want
			if want == 0 {
				smallest := uint64(1) << 20
				for i := range tc.es {
					qs, d, sc, sheets, err := sheetSpan(&tc.es[i])
					if err != nil || sheets == 0 {
						t.Fatalf("fixture entry %d is not packed: %v", i, err)
					}
					for _, n := range [3]uint64{qs, d, sc} {
						if n > 0 && n < smallest {
							smallest = n
						}
					}
				}
				for want = 1 << 20; want > Align && want > smallest; want >>= 1 {
				}
			}
			if got := chunkFor(tc.es); got != want {
				t.Errorf("chunkFor = %d, want %d", got, want)
			}
		})
	}

	// It must be a power of two at least Align, or the page read it sizes is
	// unaligned and the O_DIRECT handle answers EINVAL instead of data.
	for _, es := range [][]Entry{
		{{Role: RoleAttnQ, Type: TypeQ4S, NDim: 2, Dims: [4]uint64{32, 1, 0, 0}}},
		nil,
	} {
		c := chunkFor(es)
		if c < Align || c&(c-1) != 0 {
			t.Errorf("chunkFor(%d entries) = %d, which is not a power of two >= %d",
				len(es), c, Align)
		}
	}
}

// And a header carrying a granularity the pager cannot use is refused rather
// than repaired, against the largest page of the page table. Pages of mixed
// sizes are the case the first version of the check refused: a small page
// first and the large ones after it.
func TestABadStoredChunkIsRefused(t *testing.T) {
	table := func(sizes ...uint64) []byte {
		b := make([]byte, 16*len(sizes))
		off := uint64(1 << 20)
		for i, s := range sizes {
			binary.LittleEndian.PutUint64(b[16*i:], off)
			binary.LittleEndian.PutUint64(b[16*i+8:], s)
			off += s
		}
		return b
	}
	for _, tc := range []struct {
		name  string
		pages []uint64
		chunk uint64
		ok    bool
	}{
		{"the converter's value", []uint64{1 << 20}, 16 << 10, true},
		{"zero -- a header that predates the field", []uint64{1 << 20}, 0, false},
		{"not a power of two", []uint64{1 << 20}, 3 << 10, false},
		{"below the alignment", []uint64{1 << 20}, 2048, false},
		{"larger than the page", []uint64{1 << 20}, 2 << 20, false},
		{"larger than the small page, inside the large", []uint64{Align, 8 << 20, 8 << 20}, 32 << 10, true},
		{"larger than every page", []uint64{Align, 8 << 20}, 16 << 20, false},
	} {
		h := &Header{NBlocks: uint32(len(tc.pages)), Chunk: tc.chunk}
		_, err := decodePages(table(tc.pages...), h, 128<<20)
		switch {
		case tc.ok && err != nil:
			t.Errorf("%s: %v", tc.name, err)
		case !tc.ok && err == nil:
			t.Errorf("%s: chunk %d was accepted", tc.name, tc.chunk)
		}
	}
}

// The stored stream-group count must be the largest split whose per-plane
// transfer still clears minGroupBytes. The gate pins the shape
// of the rule, not a constant.
func TestTheStoredStreamGroupsIsTheLargestSplitThatClearsTheFloor(t *testing.T) {
	// Qwen3-Next-80B's routed banks: k=2048, 512 experts, Q4_K. Its d plane is
	// the smallest of the three and is what limits the split.
	bank := []Entry{
		{Role: RoleExpGateBank, Type: TypeQ4S, NDim: 3, Dims: [4]uint64{2048, 512, 512, 0}},
		{Role: RoleExpUpBank, Type: TypeQ4S, NDim: 3, Dims: [4]uint64{2048, 512, 512, 0}},
		{Role: RoleExpDownBank, Type: TypeQ4S, NDim: 3, Dims: [4]uint64{512, 2048, 512, 0}},
	}
	_, d, _, sheets, err := sheetSpan(&bank[0])
	if err != nil || sheets != 512 {
		t.Fatalf("fixture is not a bank: sheets=%d err=%v", sheets, err)
	}
	if d != 16384 {
		t.Fatalf("the d plane is %d B, not the 16384 the measured row was taken on; "+
			"re-derive the expectation before trusting this gate", d)
	}
	if got := streamGroupsFor(bank, 10); got != 3 {
		t.Errorf("streamGroupsFor(k=10) = %d, want 3: four sheets of a 16384 B "+
			"plane is 64 KiB and clears the floor, three is 48 KiB and does not",
			got)
	}

	// The shape, not the constant: every answer must clear the floor, and one
	// more group must not.
	for _, used := range []int{2, 4, 8, 10, 16, 64, 128} {
		n := streamGroupsFor(bank, used)
		if n < 1 || n > uint32(used) {
			t.Fatalf("k=%d: %d groups is outside [1, k]", used, n)
		}
		per := func(g uint32) uint64 { return (uint64(used) + uint64(g) - 1) / uint64(g) * d }
		if n > 1 && per(n) < minGroupBytes {
			t.Errorf("k=%d: %d groups moves %d B a plane, under the %d B floor",
				used, n, per(n), minGroupBytes)
		}
		if int(n) < used && per(n+1) >= minGroupBytes {
			t.Errorf("k=%d: stopped at %d groups when %d still clears the floor "+
				"(%d B)", used, n, n+1, per(n+1))
		}
	}

	// Nothing streams without a routed bank, and a k of one cannot be split.
	for _, tc := range []struct {
		name string
		es   []Entry
		used int
	}{
		{"dense model", []Entry{{Role: RoleAttnQ, Type: TypeQ4S, NDim: 2,
			Dims: [4]uint64{2048, 2048, 0, 0}}}, 10},
		{"one expert used", bank, 1},
	} {
		if got := streamGroupsFor(tc.es, tc.used); got != 1 {
			t.Errorf("%s: %d groups, want 1", tc.name, got)
		}
	}
}
