package server

import (
	"testing"

	"github.com/jitllm/jitllm/engine/tune"
)

// TestAPlacementIsPricedOnAHostTheTableLacks: a server given no TuneStore, on
// a CPU the hardware table holds no row of, measures it and prices a
// placement.
//
// VIOLATION SIGNATURE. With a nil TuneStore kept nil, PlacementPrices fails
// with "no profile of the host".
func TestAPlacementIsPricedOnAHostTheTableLacks(t *testing.T) {
	const unlisted = "a CPU no table row names"
	cfg := admitConfig(Config{Version: "test", NoMemCache: true})
	cfg.tuneOpts = []tune.Option{tune.WithHostName(func() (string, error) { return unlisted, nil })}
	e := New(cfg)
	defer e.Close()
	if _, err := e.LoadModel(LoadOptions{Path: modelPath(t, chatModel), ModelID: "a", DeviceIDs: []string{CPUGateID}}); err != nil {
		t.Fatal(err)
	}
	ps, err := e.PlacementPrices("a", 64)
	if err != nil {
		t.Fatal(err)
	}
	if len(ps) != 1 || !(ps[0].Seconds > 0) {
		t.Fatalf("prices %+v, want one with a positive time", ps)
	}
	lm := e.mustModel(t, "a")
	if p := lm.Profiles()[0].Profile; p == nil || p.Source != "probe" {
		t.Fatalf("the host's profile is %+v, want a measured one", p)
	}
}
