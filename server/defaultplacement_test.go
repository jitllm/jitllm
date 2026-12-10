package server

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/internal/testdevices"
)

// TestTheDefaultDevicesPlaceBlocksOnTheCard: a load that names no device takes
// the default set (DefaultDevices, auto), and on a host with a card the model's
// blocks run there -- counted, not taken from the load's success, which a
// placement of every block on the CPU device also is. A card that declines
// every block leaves them on the CPU, and the load says so by reason.
//
// VIOLATION SIGNATURE. DefaultDevices returning ["cpu"] loads fine and places
// 0 blocks.
func TestTheDefaultDevicesPlaceBlocksOnTheCard(t *testing.T) {
	path := modelPath(t, deviceModel)
	load := func(t *testing.T, ids []string) LoadPlacement {
		t.Helper()
		e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
		t.Cleanup(e.Close)
		lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: ids})
		if err != nil {
			t.Fatal(err)
		}
		p := lm.Placement()
		t.Log(p)
		if p.NoDevice != "" {
			if !testdevices.Selected() {
				t.Skipf("NO DEVICE: %s -- this gate proved nothing", p)
			}
			t.Fatalf("%s selects a device and the default set opened none: %s", testdevices.Var, p)
		}
		return p
	}
	p := load(t, DefaultDevices(nil))
	if p.Blocks == 0 || p.DeviceBlocks != p.Blocks || len(p.Devices) == 0 {
		t.Fatalf("the default devices placed %d of %d blocks on %v: %s", p.DeviceBlocks, p.Blocks, p.Devices, p)
	}
	if want := fmt.Sprintf("placed %d of %d blocks on %s", p.Blocks, p.Blocks, p.Devices[0]); !strings.HasPrefix(p.String(), want) {
		t.Fatalf("the placement reads %q, want it to start %q", p, want)
	}

	t.Run("a card that declines every block says why", func(t *testing.T) {
		p := load(t, []string{"auto=1M"})
		if p.DeviceBlocks != 0 {
			t.Fatalf("a 1 MiB card took %d blocks", p.DeviceBlocks)
		}
		declined := 0
		for _, d := range p.Declines {
			declined += d.Blocks
		}
		if declined == 0 || !strings.Contains(p.String(), "declined: ") || !strings.Contains(p.String(), fmt.Sprintf("%d on the CPU", p.Blocks)) {
			t.Fatalf("every block stayed on the CPU and the placement names %d declines: %s", declined, p)
		}
	})
}

// TestADefaultLoadThatOpensNoDeviceSaysWhy: the default set is the one spec
// that degrades to the CPU device when no device opens, and the load carries
// the tier's reason rather than placing every block on the CPU in silence.
//
// VIOLATION SIGNATURE. openTier dropping the error (return nil, "", nil) leaves
// NoDevice empty and the placement reads "as the load asked".
func TestADefaultLoadThatOpensNoDeviceSaysWhy(t *testing.T) {
	path := modelPath(t, deviceModel)
	sel := testdevices.Admit()
	refuse := func(api string, ord int, enumerated bool) (int, error) {
		if _, err := sel(api, ord, enumerated); err != nil {
			return -1, err
		}
		return -1, errors.New("the test refuses every device")
	}
	e := New(Config{Version: "test", NoMemCache: true, Admit: refuse})
	t.Cleanup(e.Close)
	lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: DefaultDevices(nil)})
	if err != nil {
		t.Fatal(err)
	}
	p := lm.Placement()
	if p.NoDevice == "" || p.DeviceBlocks != 0 || !strings.Contains(p.String(), "no device opened ("+p.NoDevice+")") {
		t.Fatalf("a default load that opened no device reads %q (NoDevice %q, %d device blocks)", p, p.NoDevice, p.DeviceBlocks)
	}
	t.Log(p)
}

// TestALoadNamingNoDeviceTakesTheDefault: a LoadModel with no DeviceIDs, and
// an on-demand load under the zero Config.OnDemand an embedder writes, take
// DefaultDevices' auto, as a load naming it does: every block on the card,
// counted.
//
// VIOLATION SIGNATURE. openTier reading an empty list as the host alone loads
// both fine, with 0 device blocks and no tier opened.
func TestALoadNamingNoDeviceTakesTheDefault(t *testing.T) {
	path := modelPath(t, deviceModel)
	onCard := func(t *testing.T, lm *LoadedModel) {
		t.Helper()
		p := lm.Placement()
		t.Log(p)
		if p.NoDevice != "" && !testdevices.Selected() {
			t.Skipf("NO DEVICE: %s -- this gate proved nothing", p)
		}
		if p.Blocks == 0 || p.DeviceBlocks != p.Blocks || len(lm.DeviceIDs()) == 0 {
			t.Fatalf("a load naming no device placed %d of %d blocks on %v: %s", p.DeviceBlocks, p.Blocks, lm.DeviceIDs(), p)
		}
	}
	t.Run("LoadModel", func(t *testing.T) {
		e := New(admitConfig(Config{Version: "test", NoMemCache: true}))
		t.Cleanup(e.Close)
		lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m"})
		if err != nil {
			t.Fatal(err)
		}
		onCard(t, lm)
	})
	t.Run("on demand", func(t *testing.T) {
		dir := t.TempDir()
		if err := os.Symlink(path, filepath.Join(dir, deviceModel)); err != nil {
			t.Fatal(err)
		}
		e := New(admitConfig(Config{Version: "test", NoMemCache: true, ModelDir: dir}))
		t.Cleanup(e.Close)
		lm, err := e.resolveModel(deviceModel)
		if err != nil {
			t.Fatal(err)
		}
		onCard(t, lm)
	})
}
