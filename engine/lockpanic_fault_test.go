//go:build jitllmfault

package engine

import (
	"fmt"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestAPanicUnderATierLockFails panics inside a section of the tier held
// under one of its locks (gpu.Faults.SetLockPanic). At placement: the
// tier's admission, the exclusive call lock, a block's route, its forms
// (a callback), its frames' budget, the projection's route, the page
// space's sizing and the streamed banks' warm. At a step: the shared call
// lock, the routes, the device's call, the KV's growth (an allocation), the
// submission's span and its prologue (the launches); in a step of two
// sessions' rows, the rows' routes and a device's stage of them (its stage
// lock and the session's lane). The panic reaches the caller; another
// instance then places and steps on the tier, and the Instances' Close and
// the tier's return. A lock the panic unwound past
// without letting go was taken again by a deferred release on the way out,
// and the step hung there with the panic never printed.
func TestAPanicUnderATierLockFails(t *testing.T) {
	p := testmodels.Path("stories15M-q8_0.gguf")
	if _, err := os.Stat(p); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS)", err)
	}
	m, err := model.Open(jlmOf(t, p))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	ids := m.Vocab.Encode("Once upon a time", true)
	ran := 0
	atPlacement := map[string]bool{"admit": true, "take": true, "place": true, "form": true, "frames": true,
		"head": true, "space": true, "warm": true}
	inRows := map[string]bool{"rows": true, "stage": true}
	for _, site := range []string{"admit", "take", "place", "form", "frames", "head", "space", "warm",
		"step", "route", "call", "kv", "submit", "prologue", "rows", "stage"} {
		for _, dev := range stepDevices() {
			t.Run(site+"/"+dev, func(t *testing.T) {
				var f gpu.Faults
				g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff), gpu.WithFaults(&f)}, testTierOpts(t)...)...)
				if err != nil || g == nil {
					noDevice(t, dev, err)
				}
				s := testInstance(t, m, len(ids)+16)
				if !atPlacement[site] {
					if err := s.SetDevice(g); err != nil {
						t.Fatal(err)
					}
					if s.GPULayers() != m.Cfg.NLayer {
						t.Fatalf("the device took %d of %d blocks", s.GPULayers(), m.Cfg.NLayer)
					}
				}
				// A step of rows needs a second session beside s, every block
				// and the head on the device.
				var sb *Instance
				if inRows[site] {
					sb = testInstance(t, m, len(ids)+16)
					if err := sb.SetDevice(g); err != nil {
						t.Fatal(err)
					}
					if sb.GPULayers() != m.Cfg.NLayer || !sb.HeadOnDevice() || !s.HeadOnDevice() {
						t.Fatalf("a step of rows needs every block and the head on the device: %d of %d, head %v",
							sb.GPULayers(), m.Cfg.NLayer, sb.HeadOnDevice())
					}
					if _, err := sb.Prefill(ids); err != nil {
						t.Fatal(err)
					}
				}
				f.SetLockPanic(site)
				done := make(chan string, 1)
				go func() {
					defer func() {
						if r := recover(); r != nil {
							done <- fmt.Sprint(r)
						}
					}()
					if atPlacement[site] {
						if err := s.SetDevice(g); err != nil {
							done <- "SetDevice: " + err.Error()
							return
						}
					}
					_, err := s.Prefill(ids)
					for i := 0; err == nil && i < 4; i++ {
						_, err = s.Forward(ids[i])
					}
					for i := 0; err == nil && sb != nil && i < 4; i++ {
						_, err = StepRuns([]Run{{Instance: s, Tokens: ids[i : i+1], Logits: true},
							{Instance: sb, Tokens: ids[i : i+1], Logits: true}})
					}
					done <- fmt.Sprintf("the steps ended with %v", err)
				}()
				var got string
				select {
				case got = <-done:
				case <-time.After(2 * time.Minute):
					t.Fatal("the steps did not end")
				}
				n := f.LockPanicFired()
				f.SetLockPanic("")
				if n != 1 {
					t.Fatalf("the panic at %s fired %d time(s): the site was not reached (%s)", site, n, got)
				}
				ran++
				if !strings.Contains(got, "injected panic under the lock at "+site) {
					t.Errorf("the caller saw %q, not the panic", got)
				}
				s2 := testInstance(t, m, len(ids)+8)
				again := make(chan string, 1)
				go func() {
					defer func() {
						if r := recover(); r != nil {
							again <- fmt.Sprintf("panicked: %v", r)
						}
					}()
					if err := s2.SetDevice(g); err != nil {
						again <- "SetDevice: " + err.Error()
						return
					}
					_, err := s2.Prefill(ids)
					if err == nil && sb != nil {
						// A step of rows beside the session that panicked in one.
						_, err = StepRuns([]Run{{Instance: s2, Tokens: ids[:1], Logits: true},
							{Instance: sb, Tokens: ids[:1], Logits: true}})
					}
					again <- fmt.Sprintf("placed %d blocks, its steps ended with %v", s2.GPULayers(), err)
				}()
				select {
				case r := <-again:
					t.Logf("another instance on the tier: %s", r)
				case <-time.After(2 * time.Minute):
					t.Fatalf("another instance did not place and step on the tier after a panic under the lock at %s", site)
				}
				type closer struct {
					what  string
					close func()
				}
				closes := []closer{{"the other Instance's Close", func() { s2.Close() }}}
				if sb != nil {
					closes = append(closes, closer{"the second session's Instance.Close", func() { sb.Close() }})
				}
				closes = append(closes, closer{"Instance.Close", func() { s.Close() }}, closer{"the tier's Close", func() { g.Close() }})
				for _, c := range closes {
					closed := make(chan string, 1)
					go func() {
						defer func() {
							if r := recover(); r != nil {
								closed <- fmt.Sprintf("panicked: %v", r)
							}
						}()
						c.close()
						closed <- "returned"
					}()
					select {
					case r := <-closed:
						t.Logf("%s %s", c.what, r)
					case <-time.After(time.Minute):
						t.Fatalf("%s did not return after a panic under the lock at %s", c.what, site)
					}
				}
			})
		}
	}
	if ran == 0 {
		t.Fatal("no site was reached")
	}
}
