package jlm

import (
	"reflect"
	"testing"
)

// TestAudioTowerRoundTrips: an audio tower comes back from the vision record
// as it went in, beside the vision tower, with the longest clip it reads and
// with the graphs its family states for its entry, its blocks and its head; a
// record whose audio states none reads as none, and a chained block of no
// rows is refused.
func TestAudioTowerRoundTrips(t *testing.T) {
	at := &Tower{Version: TowerVersion,
		EntryGraph: "the clip's entry", HeadGraph: "the clip's head", ClipDrop: 1,
		Chain: []ChainBlock{{Rows: 376, Width: 8, Graph: "a conformer block"}},
	}
	if err := at.Valid(); err != nil {
		t.Fatal(err)
	}
	for _, with := range []bool{true, false} {
		a := &clipBefore36{NLayer: 1, NEmbd: 8, NHead: 2, NFFN: 16, ProjDim: 8, MaxSamples: 480000}
		if with {
			a.Tower = at
		}
		v := &before36{NLayer: 12, NEmbd: 768, NHead: 12, NFFN: 3072, ImageSize: 512, PatchSize: 16,
			ProjDim: 960, Eps: 1e-6, Projector: Projector{Name: "tower"}, Tower: sampleTower(t), Audio: a}
		got, err := decodeVision(encodeVision(v))
		if err != nil {
			t.Fatal(err)
		}
		if !with {
			a.MaxSamples = 0
		}
		if !reflect.DeepEqual(got.Audio, a) || !reflect.DeepEqual(got.Tower, v.Tower) {
			t.Fatalf("audio tower %v: read back %+v, wrote %+v", with, got.Audio, a)
		}
	}
	bad := *at
	bad.Chain = []ChainBlock{{Rows: 0, Width: 8, Graph: "a conformer block"}}
	if err := bad.Valid(); err == nil {
		t.Fatal("a chained block of no rows is valid")
	}
}
