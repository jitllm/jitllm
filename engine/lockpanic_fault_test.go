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
// under one of its locks (gpu.Faults.SetLockPanic): at a block's placement,
// a step's call lock, a token's routes, its call on the device and its
// submission's prologue. The panic reaches the caller, and the Instance's
// Close and the tier's after it return. A lock the panic unwound past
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
	for _, site := range []string{"place", "step", "route", "call", "prologue"} {
		for _, dev := range stepDevices() {
			t.Run(site+"/"+dev, func(t *testing.T) {
				var f gpu.Faults
				g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff), gpu.WithFaults(&f)}, testTierOpts(t)...)...)
				if err != nil || g == nil {
					noDevice(t, dev, err)
				}
				s := testInstance(t, m, len(ids)+8)
				if site != "place" {
					if err := s.SetDevice(g); err != nil {
						t.Fatal(err)
					}
					if s.GPULayers() != m.Cfg.NLayer {
						t.Fatalf("the device took %d of %d blocks", s.GPULayers(), m.Cfg.NLayer)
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
					if site == "place" {
						if err := s.SetDevice(g); err != nil {
							done <- "SetDevice: " + err.Error()
							return
						}
					}
					_, err := s.Prefill(ids)
					for i := 0; err == nil && i < 4; i++ {
						_, err = s.Forward(ids[i])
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
				for _, c := range []struct {
					what  string
					close func()
				}{{"Instance.Close", func() { s.Close() }}, {"the tier's Close", func() { g.Close() }}} {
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
