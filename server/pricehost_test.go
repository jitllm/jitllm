package server

import (
	"errors"
	"testing"

	"github.com/jitllm/jitllm/engine/tune"
)

// TestAPlacementIsPricedOnAHostTheTableLacks: a server given no TuneStore, on
// a CPU the hardware table holds no row of, or one that names no model,
// measures it and prices a placement.
//
// VIOLATION SIGNATURE. With a nil TuneStore kept nil, PlacementPrices fails
// with "no profile of the host".
func TestAPlacementIsPricedOnAHostTheTableLacks(t *testing.T) {
	for _, arm := range []struct {
		name string
		host func() (string, error)
	}{
		{"unlisted", func() (string, error) { return "a CPU no table row names", nil }},
		{"unnamed", func() (string, error) { return "", errors.New("no model name") }},
	} {
		t.Run(arm.name, func(t *testing.T) {
			cfg := admitConfig(Config{Version: "test", NoMemCache: true})
			cfg.tuneOpts = []tune.Option{tune.WithHostName(arm.host)}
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
			if p := e.mustModel(t, "a").Profiles()[0].Profile; p == nil || p.Source != "probe" {
				t.Fatalf("the host's profile is %+v, want a measured one", p)
			}
		})
	}
}
