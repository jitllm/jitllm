package jlm

import (
	"bytes"
	"encoding/binary"
	"reflect"
	"strings"
	"testing"
)

// sampleTower is a stated tower of every part, SmolVLM's shape.
func sampleTower(t *testing.T) *Tower {
	t.Helper()
	act, err := (&before36{Flags: FlagGELU}).Activation(false)
	if err != nil {
		t.Fatal(err)
	}
	return &Tower{
		Version: TowerVersion,
		Pre: []PreStep{
			{Kind: PreResize, Ints: []int32{512, 512, int32(FilterTwoTap), int32(PrecFloat)}},
			{Kind: PreNormalize, Floats: []float32{0.5, 0.5, 0.5, 0.5, 0.5, 0.5}},
			{Kind: PreResizeLive, Ints: []int32{int32(FilterPILBicubic), int32(PrecPIL)}},
			{Kind: PreCanvas, Ints: []int32{127, 127, 127, 0, 0}},
		},
		EntryGraph: "the entry's ops",
		Block: TowerBlock{NHead: 12, NKVHead: 12, HeadDim: 64, Norm: NormLayer, Eps: 1e-6, Act: act,
			Rope:   TowerRope{Base: 10000, Dim: 32, Neox: true, Runs: []TowerRopeRun{{16, 0, 0}, {16, 1, 0}}},
			Window: 8, Full: []int32{3, 7}},
		HeadGraph: "the head's ops",
		Span: TowerSpan{Before: []int32{198, 49189, 49152}, After: []int32{49189},
			BeforeText: "\n\n<start_of_image>", AfterText: "<end_of_image>\n\n", Bidir: true, Mark: "<image>\n", GridDiv: 2},
		Taps: []TowerTap{{Block: 1, Graph: "a tap's ops"}, {Block: 5, Graph: "another tap's ops"}},
	}
}

// TestTowerRoundTrips: a stated tower comes back from the vision record as
// it went in, beside an audio tower and with none (the empty audio record a
// tower writes reads back as no audio), and a record with no tower reads as
// none.
func TestTowerRoundTrips(t *testing.T) {
	for _, aud := range []*clipBefore36{nil, {NLayer: 2, NEmbd: 8, NHead: 2, NFFN: 16, ProjDim: 8}} {
		v := &before36{NLayer: 12, NEmbd: 768, NHead: 12, NFFN: 3072, ImageSize: 512, PatchSize: 16,
			ProjDim: 576, Scale: 4, Eps: 1e-6, Projector: Projector{Name: "tower"}, Audio: aud, Tower: sampleTower(t)}
		got, err := decodeVision(encodeVision(v))
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, v) {
			t.Fatalf("audio %v: the vision record came back as\n%+v\nnot\n%+v", aud != nil, got, v)
		}
	}
	plain := &before36{NLayer: 1, NEmbd: 8, NHead: 2, NFFN: 16, ImageSize: 32, PatchSize: 16, Scale: 1, Eps: 1e-6}
	got, err := decodeVision(encodeVision(plain))
	if err != nil || got.Tower != nil || got.Audio != nil {
		t.Fatalf("a record with no tower read back as %+v, %v", got, err)
	}
}

// TestTowerRefusesWhatItCannotRead runs Valid against each violation it
// exists to catch, on the record and through the decoder, and a truncated
// record, which must be an error and not a panic.
func TestTowerRefusesWhatItCannotRead(t *testing.T) {
	cases := []struct {
		name, want string
		break_     func(*Tower)
	}{
		{"a later revision", "revision", func(t *Tower) { t.Version = TowerVersion + 1 }},
		{"an unknown step", "kind", func(t *Tower) { t.Pre[0].Kind = 99 }},
		{"a filter in the wrong arithmetic", "resizes", func(t *Tower) { t.Pre[0].Ints[3] = int32(PrecPIL) }},
		{"a std of zero", "std of 0", func(t *Tower) { t.Pre[1].Floats[4] = 0 }},
		{"a processor's own step", "kind", func(t *Tower) { t.Pre[2].Kind = 100 }},
		{"a live resize in the wrong arithmetic", "each square's size", func(t *Tower) { t.Pre[2].Ints[1] = int32(PrecFloat) }},
		{"a canvas before any live resize", "canvas", func(t *Tower) { t.Pre[2], t.Pre[3] = t.Pre[3], t.Pre[2] }},
		{"a canvas colour past a byte", "canvas", func(t *Tower) { t.Pre[3].Ints[1] = 256 }},
		{"a canvas of a width and no height", "canvas", func(t *Tower) { t.Pre[3].Ints[3] = 384 }},
		{"a rotary on a third axis", "run", func(t *Tower) { t.Block.Rope.Runs[1].Axis = 2 }},
		{"a rotary wider than the head", "pairs", func(t *Tower) { t.Block.Rope.Runs[0].Pairs = 40 }},
		{"whole-picture blocks with no windows", "windows of 0", func(t *Tower) { t.Block.Window = 0 }},
		{"taps out of their blocks' order", "not after the tap before it", func(t *Tower) { t.Taps[1].Block = 1 }},
		{"a whole-picture block before the first", "whole-picture block -1", func(t *Tower) { t.Block.Full[0] = -1 }},
		{"heads over no kv heads", "kv heads", func(t *Tower) { t.Block.NKVHead = 5 }},
		{"no activation", "activation", func(t *Tower) { t.Block.Act = Expr{} }},
	}
	if err := sampleTower(t).Valid(); err != nil {
		t.Fatalf("the sample does not validate: %v", err)
	}
	for _, c := range cases {
		tw := sampleTower(t)
		c.break_(tw)
		err := tw.Valid()
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: Valid = %v, want an error naming %q", c.name, err, c.want)
			continue
		}
		v := &before36{NLayer: 1, NEmbd: 8, NHead: 2, ImageSize: 32, PatchSize: 16, Scale: 1, Eps: 1e-6, Tower: tw}
		if _, err := decodeVision(encodeVision(v)); err == nil {
			t.Errorf("%s: the decoder read it", c.name)
		}
	}
	b := encodeVision(&before36{NLayer: 12, NEmbd: 768, NHead: 12, ImageSize: 512, PatchSize: 16, Scale: 4,
		Eps: 1e-6, Tower: sampleTower(t)})
	// The graph record is the LAST of the section's optional tail records, so
	// a cut that removes the whole of it leaves a container from before it,
	// which reads. A cut that lands INSIDE it must be refused: a half-read
	// record would leave a tower running graphs nobody wrote.
	at := graphsRecordAt(t, b)
	for n := len(b) - 1; n > at; n-- {
		if _, err := decodeVision(b[:n]); err == nil {
			t.Fatalf("a record cut to %d of %d bytes decoded, its graphs opening at %d", n, len(b), at)
		}
	}
	if _, err := decodeVision(b[:at]); err != nil {
		t.Fatalf("a container cut back to before its graph record, which is one from before the record: %v", err)
	}
}

// graphsRecordAt is the offset the vision section's graph record opens at,
// which a gate cutting bytes off the end needs to tell a half-read record
// from a container written before there was one.
func graphsRecordAt(t *testing.T, b []byte) int {
	t.Helper()
	var tag [4]byte
	binary.LittleEndian.PutUint32(tag[:], graphsTag)
	at := bytes.LastIndex(b, tag[:])
	if at < 0 {
		t.Fatal("VIOLATION: the sample's bytes carry no graph record, so this gate would prove nothing")
	}
	return at
}

// TestATowersStoredGraphsReadBack holds that the entry and head graphs a
// container is written with are the ones it is read back with, and that a
// tower carrying neither is the bytes it was.
//
// A graph is what a reader RUNS, so a container that wrote one and read back
// nothing would run the programs instead and nobody would see the difference
// until a class did not divide. And the record is written in the section's
// tail, so a container from before it must still be byte for byte itself.
func TestATowersStoredGraphsReadBack(t *testing.T) {
	mk := func() *before36 {
		return &before36{NLayer: 12, NEmbd: 768, NHead: 12, NFFN: 3072, ImageSize: 512, PatchSize: 16,
			ProjDim: 576, Scale: 4, Eps: 1e-6, Projector: Projector{Name: "tower"}, Tower: sampleTower(t)}
	}
	// The bare arm is a container from BEFORE the record: a tower stating no
	// graph of any kind and no shape, which is what an old one holds and
	// what the engine refuses by name rather than running.
	old := mk()
	old.Tower.EntryGraph, old.Tower.HeadGraph, old.Tower.ReadoutGraph = "", "", ""
	old.Tower.Shape = nil
	for i := range old.Tower.Taps {
		old.Tower.Taps[i].Graph = ""
	}
	bare := encodeVision(old)

	v := mk()
	v.Tower.EntryGraph, v.Tower.HeadGraph = "the entry's ops", "the head's ops"
	with := encodeVision(v)
	if len(with) <= len(bare) {
		t.Fatalf("VIOLATION: a tower with graphs encodes to %d bytes and one without to %d", len(with), len(bare))
	}
	if at := graphsRecordAt(t, with); string(with[:at]) != string(bare) {
		t.Error("VIOLATION: the graphs changed the bytes before them, so a container from before them is not itself")
	}

	got, err := decodeVision(with)
	if err != nil {
		t.Fatalf("reading back what it wrote: %v", err)
	}
	if got.Tower == nil {
		t.Fatal("VIOLATION: it read back no tower")
	}
	if got.Tower.EntryGraph != "the entry's ops" || got.Tower.HeadGraph != "the head's ops" {
		t.Errorf("VIOLATION: it was written with %q and %q and read back with %q and %q",
			"the entry's ops", "the head's ops", got.Tower.EntryGraph, got.Tower.HeadGraph)
	}
	// And one written with none reads back with none rather than with empty
	// strings that came from a record nobody wrote.
	none, err := decodeVision(bare)
	if err != nil {
		t.Fatalf("reading back a tower with no graphs: %v", err)
	}
	if none.Tower == nil || none.Tower.EntryGraph != "" || none.Tower.HeadGraph != "" {
		t.Errorf("VIOLATION: a tower stating no graphs read back %+v", none.Tower)
	}
}
