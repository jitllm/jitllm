package jlm

import (
	"reflect"
	"strconv"
	"strings"
	"testing"
)

// sampleSegment is a stated segment of every part, SmolVLM's shape.
func sampleSegment(t *testing.T) *Segment {
	t.Helper()
	act, err := (&Vision{Flags: FlagGELU}).Activation(false)
	if err != nil {
		t.Fatal(err)
	}
	return &Segment{
		Version: SegmentVersion,
		Pre: []PreStep{
			{Kind: PreResize, Ints: []int32{512, 512, int32(FilterTwoTap), int32(PrecFloat)}},
			{Kind: PreNormalize, Floats: []float32{0.5, 0.5, 0.5, 0.5, 0.5, 0.5}},
			{Kind: PreResizeLive, Ints: []int32{int32(FilterPILBicubic), int32(PrecPIL)}},
			{Kind: PreCanvas, Ints: []int32{127, 127, 127, 0, 0}},
		},
		Entry: Program{NIn: 1, Out: 5, Ops: []SegmentOp{
			{Code: TOpPatchify, In: []uint16{0}, Span: 16},
			{Code: TOpLinear, In: []uint16{1}, Bind: []Role{RoleVPatchEmbd, RoleVPatchBias}},
			{Code: TOpPosTable, Bind: []Role{RoleVPosEmbd}},
			{Code: TOpAdd, In: []uint16{2, 3}},
			{Code: TOpPosResample, Bind: []Role{RoleVPosEmbd}, Span: 8, Width: 2, Chain: ResampleAligned, Filter: TapsLinear},
		}},
		Block: SegmentBlock{NHead: 12, NKVHead: 12, HeadDim: 64, Norm: NormLayer, Eps: 1e-6, Act: act,
			Rope:   SegmentRope{Base: 10000, Dim: 32, Neox: true, Runs: []SegmentRopeRun{{16, 0, 0}, {16, 1, 0}}},
			Window: 8, Full: []int32{3, 7}},
		Head: Program{NIn: 1, Out: 4, Ops: []SegmentOp{
			{Code: TOpLayerNorm, In: []uint16{0}, Bind: []Role{RoleVPostNorm, RoleVPostNormBias}, Eps: 1e-6},
			{Code: TOpRegroup, In: []uint16{1}, Span: 4},
			{Code: TOpLinear, In: []uint16{2}, Bind: []Role{RoleVProj}},
			{Code: TOpPool, In: []uint16{1}, Span: 2},
			{Code: TOpFold, In: []uint16{1}, Span: 4},
			{Code: TOpGather, In: []uint16{1}, Width: 1, Span: 1, Expr: &Expr{Terms: []Term{
				{Fn: FnSub, Args: [3]Arg{{Kind: ArgIn, Index: GatherInRows}, {Kind: ArgConst, Value: 1}}},
				{Fn: FnLess, Args: [3]Arg{{Kind: ArgIn, Index: GatherSamples}, {Kind: ArgIn, Index: GatherRow}}},
				{Fn: FnWhere, Args: [3]Arg{{Kind: ArgTerm, Index: 1}, ExactNum(GatherNone), {Kind: ArgIn, Index: GatherRow}}},
			}}},
		}},
		Span: SegmentSpan{Before: []int32{198, 49189, 49152}, After: []int32{49189},
			BeforeText: "\n\n<start_of_image>", AfterText: "<end_of_image>\n\n", Bidir: true, Mark: "<image>\n", GridDiv: 2},
		Taps: []SegmentTap{
			{Block: 1, Prog: Program{NIn: 1, Out: 2, Ops: []SegmentOp{
				{Code: TOpFold, In: []uint16{0}, Span: 4},
				{Code: TOpLayerNorm, In: []uint16{1}, Bind: []Role{RoleVDsNorm, RoleVDsNormBias}, Eps: 1e-6},
			}}},
			{Block: 5, Prog: Program{NIn: 1, Out: 1, Ops: []SegmentOp{{Code: TOpFold, In: []uint16{0}, Span: 4}}}},
		},
	}
}

// TestSegmentRoundTrips: a stated segment comes back from the vision record as
// it went in, beside an audio segment and with none (the empty audio record a
// segment writes reads back as no audio), and a record with no segment reads as
// none.
func TestSegmentRoundTrips(t *testing.T) {
	for _, aud := range []*Audio{nil, {NLayer: 2, NEmbd: 8, NHead: 2, NFFN: 16, ProjDim: 8}} {
		v := &Vision{NLayer: 12, NEmbd: 768, NHead: 12, NFFN: 3072, ImageSize: 512, PatchSize: 16,
			ProjDim: 576, Scale: 4, Eps: 1e-6, Projector: Projector{Name: "segment"}, Audio: aud, Segment: sampleSegment(t)}
		got, err := decodeVision(encodeVision(v))
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, v) {
			t.Fatalf("audio %v: the vision record came back as\n%+v\nnot\n%+v", aud != nil, got, v)
		}
	}
	plain := &Vision{NLayer: 1, NEmbd: 8, NHead: 2, NFFN: 16, ImageSize: 32, PatchSize: 16, Scale: 1, Eps: 1e-6}
	got, err := decodeVision(encodeVision(plain))
	if err != nil || got.Segment != nil || got.Audio != nil {
		t.Fatalf("a record with no segment read back as %+v, %v", got, err)
	}
	if want := []Role{RoleVPatchEmbd, RoleVPatchBias, RoleVPosEmbd, RoleVPostNorm, RoleVPostNormBias, RoleVProj}; !reflect.DeepEqual(sampleSegment(t).Roles(), want) {
		t.Fatalf("Roles = %v, want %v", sampleSegment(t).Roles(), want)
	}
}

// TestSegmentRefusesWhatItCannotRead runs Valid against each violation it
// exists to catch, on the record and through the decoder, and a truncated
// record, which must be an error and not a panic.
func TestSegmentRefusesWhatItCannotRead(t *testing.T) {
	cases := []struct {
		name, want string
		break_     func(*Segment)
	}{
		{"a later revision", "revision", func(t *Segment) { t.Version = SegmentVersion + 1 }},
		{"an unknown step", "kind", func(t *Segment) { t.Pre[0].Kind = 99 }},
		{"a filter in the wrong arithmetic", "resizes", func(t *Segment) { t.Pre[0].Ints[3] = int32(PrecPIL) }},
		{"a std of zero", "std of 0", func(t *Segment) { t.Pre[1].Floats[4] = 0 }},
		{"a processor's own step", "kind", func(t *Segment) { t.Pre[2].Kind = 100 }},
		{"a live resize in the wrong arithmetic", "each square's size", func(t *Segment) { t.Pre[2].Ints[1] = int32(PrecFloat) }},
		{"a canvas before any live resize", "canvas", func(t *Segment) { t.Pre[2], t.Pre[3] = t.Pre[3], t.Pre[2] }},
		{"a canvas colour past a byte", "canvas", func(t *Segment) { t.Pre[3].Ints[1] = 256 }},
		{"a canvas of a width and no height", "canvas", func(t *Segment) { t.Pre[3].Ints[3] = 384 }},
		{"a fold of nothing", "groups by 0", func(t *Segment) { t.Head.Ops[4].Span = 0 }},
		{"a rotary on a third axis", "run", func(t *Segment) { t.Block.Rope.Runs[1].Axis = 2 }},
		{"a rotary wider than the head", "pairs", func(t *Segment) { t.Block.Rope.Runs[0].Pairs = 40 }},
		{"whole-picture blocks with no windows", "windows of 0", func(t *Segment) { t.Block.Window = 0 }},
		{"a resample by no chain", "by chain 0", func(t *Segment) { t.Entry.Ops[4].Chain = 0 }},
		{"taps out of their blocks' order", "not after the tap before it", func(t *Segment) { t.Taps[1].Block = 1 }},
		{"a tap of two inputs", "reads 2 values", func(t *Segment) { t.Taps[0].Prog.NIn = 2 }},
		{"a tap op reading past its values", "before it is made", func(t *Segment) { t.Taps[1].Prog.Ops[0].In[0] = 1 }},
		{"a resample of a table one a side", "a table 1 a side", func(t *Segment) { t.Entry.Ops[4].Span = 1 }},
		{"a resample stated on a linear", "states a resample", func(t *Segment) { t.Entry.Ops[1].Filter = TapsLinear }},
		{"a whole-picture block before the first", "whole-picture block -1", func(t *Segment) { t.Block.Full[0] = -1 }},
		{"an unknown op", "does not know", func(t *Segment) { t.Head.Ops[1].Code = topCodes }},
		{"an untile an older build stated", "convert the model again", func(t *Segment) { t.Head.Ops[5].Code = 13 }},
		{"a clip mask an older build stated", "convert the model again", func(t *Segment) { t.Head.Ops[5].Code = 39 }},
		{"a gather by a function no index takes", "not a function of row indices", func(t *Segment) { t.Head.Ops[5].Expr.Terms[0].Fn = FnEqual }},
		{"a gather bound past its index", "bounds its rows at term 4", func(t *Segment) { t.Head.Ops[5].Span = 4 }},
		{"a gather reading no operand of its own", "reads operand " + strconv.Itoa(GatherOperands), func(t *Segment) {
			t.Head.Ops[5].Expr.Terms[1].Args[0].Index = GatherOperands
		}},
		{"a gather of no index", "states no index", func(t *Segment) { t.Head.Ops[5].Expr = nil }},
		{"a gather of no source", "gathers from no source", func(t *Segment) { t.Head.Ops[5].In = nil }},
		{"a value read before it is made", "before it is made", func(t *Segment) { t.Entry.Ops[3].In[1] = 4 }},
		{"a linear with no matrix", "binds 0 weights", func(t *Segment) { t.Head.Ops[2].Bind = nil }},
		{"an add of one value", "reads 1 values", func(t *Segment) { t.Entry.Ops[3].In = []uint16{2} }},
		{"a shuffle of nothing", "groups by 0", func(t *Segment) { t.Head.Ops[1].Span = 0 }},
		{"a pool of nothing", "groups by 0", func(t *Segment) { t.Head.Ops[3].Span = 0 }},
		{"a norm with no epsilon", "epsilon", func(t *Segment) { t.Head.Ops[0].Eps = 0 }},
		{"a result past the last value", "past its last", func(t *Segment) { t.Head.Out = 9 }},
		{"heads over no kv heads", "kv heads", func(t *Segment) { t.Block.NKVHead = 5 }},
		{"no activation", "activation", func(t *Segment) { t.Block.Act = Expr{} }},
	}
	if err := sampleSegment(t).Valid(); err != nil {
		t.Fatalf("the sample does not validate: %v", err)
	}
	for _, c := range cases {
		tw := sampleSegment(t)
		c.break_(tw)
		err := tw.Valid()
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: Valid = %v, want an error naming %q", c.name, err, c.want)
			continue
		}
		v := &Vision{NLayer: 1, NEmbd: 8, NHead: 2, ImageSize: 32, PatchSize: 16, Scale: 1, Eps: 1e-6, Segment: tw}
		if _, err := decodeVision(encodeVision(v)); err == nil {
			t.Errorf("%s: the decoder read it", c.name)
		}
	}
	b := encodeVision(&Vision{NLayer: 12, NEmbd: 768, NHead: 12, ImageSize: 512, PatchSize: 16, Scale: 4,
		Eps: 1e-6, Segment: sampleSegment(t)})
	for n := len(b) - 1; n > len(b)-120; n-- {
		if _, err := decodeVision(b[:n]); err == nil {
			t.Fatalf("a record cut to %d of %d bytes decoded", n, len(b))
		}
	}
}
