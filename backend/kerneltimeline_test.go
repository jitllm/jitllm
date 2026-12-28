package backend_test

import (
	"testing"
	"time"

	"github.com/jitllm/jitllm/backend"
)

// TestKernelTimelineReadsTheDeviceIdle: with CUDA's kernel clock armed, the
// events around two launches give the second kernel's own time AND the device
// idle before it, and the idle tracks a host stall that the device spent
// waiting. Summed kernel time cannot see that wait -- which is why subtracting
// summed kernel time from a wall says nothing about what overlapped.
//
// The stall is the measurement, so the arm without one is the violation: a gap
// that came back the same for both would be a constant, not a timeline, and a
// gap that came back zero would be the instrument reporting nothing at all.
func TestKernelTimelineReadsTheDeviceIdle(t *testing.T) {
	gpuLock(t)
	var d backend.Device
	for _, x := range backend.OpenForTest() {
		defer x.Close()
		if x.API() == "ptx" && d == nil {
			d = x
		}
	}
	if d == nil {
		t.Skip("no CUDA device: the instrument is CUDA's")
	}
	ctr := backend.CountersOf(d)
	ctr.SetCUDAKernelTiming(true)
	defer ctr.SetCUDAKernelTiming(false)
	const n = 256
	kk, err := Add(n)
	if err != nil {
		t.Fatal(err)
	}
	k, err := d.Compile(kk)
	if err != nil {
		t.Fatal(err)
	}
	defer k.Close()
	g := newGPU(t, d)
	defer g.free()
	a, b, o := g.up(make([]byte, 4*n)), g.up(make([]byte, 4*n)), g.up(make([]byte, 4*n))

	// Two launches with stall between them, read as one timeline: the gap
	// belongs to the launch that ended it, so one gap is read for two
	// launches.
	run := func(stall time.Duration) (busy, gap float64, gaps, neg int) {
		ctr.CUDAKernelTimes()
		ctr.CUDAKernelGaps()
		ctr.EndCUDAKernelTimeline()
		for i := range 2 {
			if i == 1 && stall > 0 {
				time.Sleep(stall)
			}
			d.Session(func(s backend.Session) {
				if err := s.Launch(k, (n+127)/128, 128, a, b, o); err != nil {
					t.Fatal(err)
				}
				if err := s.Sync(); err != nil {
					t.Fatal(err)
				}
			})
		}
		gapUS, gapN, neg := ctr.CUDAKernelGaps()
		us, cnt := ctr.CUDAKernelTimes()
		ctr.EndCUDAKernelTimeline()
		launches := 0
		for name, v := range us {
			busy += v
			launches += cnt[name]
		}
		for name, v := range gapUS {
			gap += v
			gaps += gapN[name]
		}
		if launches != 2 {
			t.Fatalf("timed %d launch(es), want 2 (%v)", launches, us)
		}
		return busy, gap, gaps, neg
	}

	const stall = 20 * time.Millisecond
	busy, gap, gaps, neg := run(stall)
	if neg != 0 {
		t.Fatalf("%d gap(s) out of order: the launches were not one stream's", neg)
	}
	if gaps != 1 {
		t.Fatalf("read %d gap(s) for two launches, want 1", gaps)
	}
	if want := 0.8 * float64(stall.Microseconds()); gap < want {
		t.Fatalf("device idle %.0f us across a %v host stall, want at least %.0f us", gap, stall, want)
	}
	if busy > gap/4 {
		t.Fatalf("kernel time %.0f us is not small beside a %.0f us idle: the two are not being told apart", busy, gap)
	}

	// The violation: no stall, so the same two launches must report an idle
	// smaller by a wide margin. A gap that does not move with the stall is a
	// number, not a measurement.
	_, tight, gaps, neg := run(0)
	if neg != 0 || gaps != 1 {
		t.Fatalf("without a stall: %d gap(s), %d out of order, want 1 and 0", gaps, neg)
	}
	if tight > gap/4 {
		t.Fatalf("device idle %.0f us without a stall against %.0f us with one: the instrument does not discriminate", tight, gap)
	}
}
