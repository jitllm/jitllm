package jlm

import (
	"reflect"
	"testing"
)

// sampleMotion is a motion denoiser of one layer a stage over a skeleton
// of three joints: an entry and a readout of the step's floats, two
// chained blocks and a head.
func sampleMotion() *Motion {
	attend := Program{NIn: 1, Out: 1, Ops: []TowerOp{{Code: TOpRowsAttend, In: []uint16{0, 0, 0}, Span: 2, Offset: 1}}}
	return &Motion{NLayer: 1, NEmbd: 8, NHead: 2, NFFN: 16, Eps: 1e-5, TextWidth: 16, TextRows: 4,
		Dim: 45, RootDim: 5, LocalDim: 4, Joints: 3, FPS: 30, MaxFrames: 6, Steps: 10, DefaultSteps: 4,
		CFG: [2]float32{2, 1.5}, Windows: 3, FreeWindows: 2, Parents: []int32{0, 0, 1},
		Tower: &Tower{Version: TowerVersion,
			Entry: Program{NIn: 0, Out: 0, Ops: []TowerOp{{Code: TOpPicFloats, Span: 30, Width: 8}}},
			Chain: []ChainBlock{{Rows: 30, Width: 8, Prog: attend}, {Rows: 30, Width: 8, Prog: attend}},
			Head:  Program{NIn: 1, Out: 1, Ops: []TowerOp{{Code: TOpLinear, In: []uint16{0}, Bind: []Role{RoleMBOut}}}},
		},
		Readout: Program{NIn: 0, Out: 1, Ops: []TowerOp{
			{Code: TOpPicFloats, Span: 6, Width: 45},
			{Code: TOpGatherElems, In: []uint16{0}, Width: 27, Expr: &Expr{Terms: []Term{
				{Fn: FnAdd, Args: [3]Arg{{Kind: ArgIn, Index: GatherCol}, ExactNum(5)}},
			}}},
		}},
	}
}

// TestMotionRoundTrips: a motion denoiser comes back from the vision record
// as it went in, alone (no vision tower, no audio) and beside a vision
// tower, with its noise stated and without; one whose joints name a later joint as a parent, whose chain is
// not one block a layer of each stage, or which runs more windows with no
// constraint than with one, is refused.
func TestMotionRoundTrips(t *testing.T) {
	noisy := sampleMotion()
	noisy.Noise = Program{Ops: []TowerOp{{Code: TOpGaussian, Span: 6, Width: 45, Offset: int32(noisy.NoiseWords())}}}
	for _, m := range []*Motion{sampleMotion(), noisy} {
		if err := m.Valid(); err != nil {
			t.Fatal(err)
		}
		for _, v := range []*Vision{{Motion: m},
			{NLayer: 12, NEmbd: 768, NHead: 12, NFFN: 3072, ImageSize: 512, PatchSize: 16, ProjDim: 960, Eps: 1e-6,
				Projector: Projector{Name: "tower"}, Tower: sampleTower(t), Motion: m}} {
			got, err := decodeVision(encodeVision(v))
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got.Motion, m) || !reflect.DeepEqual(got.Tower, v.Tower) {
				t.Fatalf("read back %+v, wrote %+v", got.Motion, m)
			}
		}
	}
	bad := sampleMotion()
	bad.Noise = Program{Ops: []TowerOp{{Code: TOpGaussian, Span: 6}}}
	if err := bad.Valid(); err == nil {
		t.Fatal("a noise of no width is valid")
	}
	bad = sampleMotion()
	bad.Parents[1] = 2
	if err := bad.Valid(); err == nil {
		t.Fatal("a joint whose parent comes after it is valid")
	}
	bad = sampleMotion()
	bad.Tower.Chain = bad.Tower.Chain[:1]
	if err := bad.Valid(); err == nil {
		t.Fatal("a chain of one block for two stages of one layer is valid")
	}
	bad = sampleMotion()
	bad.FreeWindows = 4
	if err := bad.Valid(); err == nil {
		t.Fatal("more windows with no constraint than with one is valid")
	}
}
