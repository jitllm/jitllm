package server

import (
	"errors"
	"runtime"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/engine/cost"
	"github.com/jitllm/jitllm/engine/tune"
)

// TestAPlacementIsPricedOnAHostTheTableLacks: a server given no TuneStore, on
// a CPU the hardware table holds no row of, or one that names no model,
// measures it and prices a placement.
//
// VIOLATION SIGNATURE. With a nil TuneStore kept nil the profile is not the
// stated machine's: PlacementPrices fails with "no profile of the host" where
// the table holds no row of this one.
func TestAPlacementIsPricedOnAHostTheTableLacks(t *testing.T) {
	for _, arm := range []struct {
		name string
		host func() (string, error)
		want string // the measured profile's name
	}{
		{"unlisted", func() (string, error) { return "a CPU no table row names", nil }, "a CPU no table row names"},
		{"unnamed", func() (string, error) { return "", errors.New("no model name") }, runtime.GOOS + "/" + runtime.GOARCH + " host"},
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
			if p := e.mustModel(t, "a").Profiles()[0].Profile; p == nil || p.Name != arm.want || e.cfg.TuneStore.Probes() != 1 {
				t.Fatalf("the host's profile is %+v, want one measured of %q", p, arm.want)
			}
		})
	}
}

// TestAHostTheTableDescribesIsNotMeasured: the store a nil TuneStore makes
// prices such a host from its row, with no probe run.
func TestAHostTheTableDescribesIsNotMeasured(t *testing.T) {
	rows := cost.Hardware()
	i := slices.IndexFunc(rows, func(p cost.Profile) bool {
		return p.Device.Kind == composer.DeviceCPU && p.API == runtime.GOARCH
	})
	if i < 0 {
		t.Skipf("the table holds no %s CPU", runtime.GOARCH)
	}
	cfg := admitConfig(Config{Version: "test", NoMemCache: true})
	cfg.tuneOpts = []tune.Option{tune.WithHostName(func() (string, error) { return rows[i].Name, nil })}
	e := New(cfg)
	defer e.Close()
	if _, err := e.LoadModel(LoadOptions{Path: modelPath(t, chatModel), ModelID: "a", DeviceIDs: []string{CPUGateID}}); err != nil {
		t.Fatal(err)
	}
	if _, err := e.PlacementPrices("a", 64); err != nil {
		t.Fatal(err)
	}
	p := e.mustModel(t, "a").Profiles()[0].Profile
	if p == nil || p.Name != rows[i].Name || e.cfg.TuneStore.Probes() != 0 {
		t.Fatalf("the host's profile is %+v after %d probes, want the row of %q and none",
			p, e.cfg.TuneStore.Probes(), rows[i].Name)
	}
}
