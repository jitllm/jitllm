package engine

import (
	"fmt"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/model"
)

// withHostFree replaces the host's free-memory read, for the host watch's
// gate: the host's memory cannot be taken on cue.
func withHostFree(f func() (free, total uint64)) Option {
	return func(l *loadOpts) { l.opt.hostFree = f }
}

// rawDevice opens the card spec names a second time, outside every tier:
// what another process holding memory on it looks like to the tier.
func rawDevice(t *testing.T, spec string) backend.Device {
	t.Helper()
	api, sel, _ := strings.Cut(spec, ":")
	var d backend.Device
	var err error
	switch api {
	case "cuda":
		n, aerr := strconv.Atoi(sel)
		if aerr != nil {
			t.Fatalf("%s: want cuda:N", spec)
		}
		d, err = backend.OpenCUDAWith(n, backend.Opts{Admit: testdevices.Admit()})
	case "vulkan":
		d, err = backend.OpenVulkanWith(sel, backend.Opts{Admit: testdevices.Admit()})
	default:
		t.Skipf("%s: the raw allocation opens CUDA or Vulkan devices by ordinal", spec)
	}
	if err != nil || d == nil {
		noDevice(t, spec, err)
	}
	return d
}

// hold takes n bytes of d in 256 MiB buffers and returns their release.
func hold(t *testing.T, d backend.Device, n uint64) func() {
	t.Helper()
	var bufs []backend.Buf
	for n > 0 {
		c := min(n, 256<<20)
		b, err := d.Alloc(int(c))
		if err != nil {
			for _, b := range bufs {
				b.Free()
			}
			t.Fatalf("holding %d more bytes beside the tier: %v", n, err)
		}
		bufs, n = append(bufs, b), n-c
	}
	return func() {
		for _, b := range bufs {
			b.Free()
		}
	}
}

func freeOn(t *testing.T, d backend.Device) uint64 {
	t.Helper()
	free, _, err := d.Mem()
	if err != nil {
		t.Fatalf("the card's free memory: %v", err)
	}
	return free
}

// keepLedger is what a relocation could leave behind: the card's ledger,
// what its backend allocated, its pool's charge, the model's frames off the
// heap and the Go heap live after a collection.
type keepLedger struct {
	used, alloc, pool, mapped, heap uint64
}

func ledgerOf(g *gpu.GPU, m *model.Model, st *Instance) keepLedger {
	runtime.GC()
	runtime.GC()
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	l := keepLedger{mapped: m.MappedBytes(st.fr), heap: ms.HeapAlloc}
	if g != nil {
		b := g.Budgets()[0]
		l.used, l.alloc, l.pool = b.Used, g.Stats().Allocated, b.PoolUsed
	}
	return l
}

// keepHeapSlack is the live heap's move a cycle may show: the test's own
// logit rows and the runtime's bookkeeping, not a block's buffers.
const keepHeapSlack = 1 << 20

// differs names every field of l that is not base's.
func (l keepLedger) differs(base keepLedger) string {
	var out []string
	for _, f := range []struct {
		name    string
		got, at uint64
	}{{"card ledger", l.used, base.used}, {"backend allocated", l.alloc, base.alloc},
		{"pool used", l.pool, base.pool}, {"frames mapped", l.mapped, base.mapped}} {
		if f.got != f.at {
			out = append(out, fmt.Sprintf("%s %d, was %d", f.name, f.got, f.at))
		}
	}
	if l.heap > base.heap+keepHeapSlack {
		out = append(out, fmt.Sprintf("Go live heap %d, was %d", l.heap, base.heap))
	}
	return strings.Join(out, "; ")
}

// TestAFloorPlacesOnlyWhatItLeaves: a floor that leaves the card room for
// about half of the model places part of it, the rest on the CPU, and answers
// as the host does within the band an unconstrained card does. The control,
// the same card with no floor, places every block -- the violation the gate's
// count fails on.
func TestAFloorPlacesOnlyWhatItLeaves(t *testing.T) {
	m, ids, used := relocationModel(t)
	ids = ids[:48]
	spec := testdevices.One("cuda:0")
	raw := rawDevice(t, spec)
	defer raw.Close()
	host := relocRun(t, m, nil, ids, false)

	run := func(o ...gpu.Option) ([][]float32, int, gpu.Budget) {
		g, err := openGPU(t, relocOpts(append([]gpu.Option{gpu.WithDevices(spec)}, o...)...)...)
		if err != nil || g == nil {
			noDevice(t, spec, err)
		}
		defer g.Close()
		st := testInstance(t, m, relocMaxSeq)
		defer st.Close()
		st.SetDevice(g)
		placed := st.GPULayers()
		var out [][]float32
		for _, id := range ids {
			lg, err := st.Forward(id)
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, append([]float32(nil), lg[:min(len(lg), swaSlice)]...))
		}
		if st.GPULayers() != placed {
			t.Fatalf("%d placed, %d on the card after the run (%q)", placed, st.GPULayers(), g.Err())
		}
		return out, placed, g.Budgets()[0]
	}
	all, n0, b0 := run()
	if n0 != m.Cfg.NLayer {
		t.Fatalf("the control placed %d of %d blocks: %q", n0, m.Cfg.NLayer, b0.Why)
	}
	band := swaMedian(all, host, 0)
	// The tier's own context is on the card before it plans: measured with
	// one open, so the floor below leaves the plan used/2 past its headroom.
	g, err := openGPU(t, relocOpts(gpu.WithDevices(spec))...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	free := freeOn(t, raw)
	g.Close()
	floor := free - (used/2 + 256<<20)
	got, n, b := run(gpu.WithKeepFree(gpu.KeepFree{Named: map[string]uint64{gpu.DeviceName(spec): floor}}),
		gpu.WithoutKeepFreeWatch())
	t.Logf("%.2f GiB free with a tier open, floor %.2f GiB: budget %.2f GiB (%s), %d of %d blocks placed",
		float64(free)/(1<<30), float64(floor)/(1<<30), float64(b.Limit)/(1<<30), b.Why, n, m.Cfg.NLayer)
	if b.Floor != floor || !strings.Contains(b.Why, "keeping") {
		t.Fatalf("the budget reports floor %d (%q), want %d", b.Floor, b.Why, floor)
	}
	if n == 0 || n >= m.Cfg.NLayer {
		t.Fatalf("a floor leaving room for half the model placed %d of %d blocks", n, m.Cfg.NLayer)
	}
	d := swaMedian(got, host, 0)
	t.Logf("partial seam vs host %.2e; every block on the card %.2e", d, band)
	if bound := max(1e-3, 10*band); d > bound {
		t.Fatalf("the floored placement parts from the host by %.2e, past %.2e", d, bound)
	}
}

// TestAFloorMovesBlocksOffTheCardAndBack: memory another party takes on the
// card below its floor moves blocks to the CPU with the host's answer, and
// gives them back when it is released, twice; after each cycle the card's
// ledger, its backend's allocation, its pool, the model's frames and the Go
// heap are where the first cycle left them. The violation is the same run
// with the watch off: nothing moves and the floor is broken.
func TestAFloorMovesBlocksOffTheCardAndBack(t *testing.T) {
	m, ids, used := relocationModel(t)
	ids = ids[:160]
	spec := testdevices.One("cuda:0")
	raw := rawDevice(t, spec)
	defer raw.Close()
	host := relocRun(t, m, nil, ids, false)
	ref := swaTierWith(t, gpu.WithDevices(spec))
	band := swaMedian(relocRun(t, m, ref, ids, false), host, 0)
	ref.Close()
	bound := max(1e-3, 10*band)

	for _, mode := range []string{"watched", "whole", "violation-unwatched"} {
		watch, whole := mode != "violation-unwatched", mode == "whole"
		t.Run(mode, func(t *testing.T) {
			// The floor leaves the tier room for the whole model and 2 GiB.
			floor := freeOn(t, raw) - (used + 2<<30)
			o := []gpu.Option{gpu.WithDevices(spec), gpu.WithKeepFreeEvery(20 * time.Millisecond),
				gpu.WithKeepFree(gpu.KeepFree{Named: map[string]uint64{gpu.DeviceName(spec): floor}})}
			if !watch {
				o = append(o, gpu.WithoutKeepFreeWatch())
			}
			g, err := openGPU(t, relocOpts(o...)...)
			if err != nil || g == nil {
				noDevice(t, spec, err)
			}
			defer g.Close()
			st := testInstance(t, m, relocMaxSeq, WithKVPrewarm(false))
			defer st.Close()
			st.SetDevice(g)
			st.SetRelocate(true)
			if st.GPULayers() != m.Cfg.NLayer || !st.HeadOnDevice() {
				t.Fatalf("%d of %d blocks placed under a floor that leaves room for them all, projection there %v", st.GPULayers(), m.Cfg.NLayer, st.HeadOnDevice())
			}
			// Each position's distance from the host, measured as it runs:
			// the rows themselves would be heap the ledger counts.
			errs := make([]float64, 0, len(ids))
			pos := 0
			step := func(k int) {
				for ; k > 0 && pos < len(ids); k-- {
					lg, err := st.Forward(ids[pos])
					if err != nil {
						t.Fatal(err)
					}
					errs = append(errs, swaNMSE(lg[:min(len(lg), swaSlice)], host[pos]))
					pos++
				}
			}
			wait := func(what string, done func(gpu.Stats) bool) bool {
				for end := time.Now().Add(5 * time.Second); time.Now().Before(end); time.Sleep(5 * time.Millisecond) {
					if done(g.Stats()) {
						return true
					}
				}
				return false
			}
			step(16)
			var base keepLedger
			for cycle := 0; cycle < 3; cycle++ {
				s0 := g.Stats()
				// A sixteenth of what the model holds below the floor: with
				// the watch's band, less than its blocks, so moving some of
				// them keeps it. Whole, more than the model: every block and
				// the projection go.
				take := freeOn(t, raw) - floor + used/16
				if whole {
					take = freeOn(t, raw) - floor + used + 256<<20
				}
				release := hold(t, raw, take)
				shrunk := wait("shrink", func(s gpu.Stats) bool { return s.KeepFreeShrinks > s0.KeepFreeShrinks })
				r0 := st.Relocations()
				step(8)
				went := st.Relocations() - r0
				if !watch {
					release()
					if shrunk || went != 0 || st.GPULayers() != m.Cfg.NLayer {
						t.Fatalf("unwatched: %v shrink, %d relocated, %d of %d on the card", shrunk, went, st.GPULayers(), m.Cfg.NLayer)
					}
					t.Logf("unwatched: %.2f GiB taken below the floor, nothing moved -- the floor was broken", float64(take)/(1<<30))
					return
				}
				if !shrunk || went == 0 || went >= m.Cfg.NLayer != whole || whole && st.HeadOnDevice() {
					release()
					t.Fatalf("cycle %d: %.2f GiB taken below the floor: shrink %v, %d block(s) relocated, %d of %d on the card, projection there %v (%q)",
						cycle, float64(take)/(1<<30), shrunk, went, st.GPULayers(), m.Cfg.NLayer, st.HeadOnDevice(), g.Err())
				}
				if f := freeOn(t, raw); !whole && f < floor {
					t.Errorf("cycle %d: after %d block(s) left, %.2f GiB free under a %.2f GiB floor",
						cycle, went, float64(f)/(1<<30), float64(floor)/(1<<30))
				}
				release()
				if !wait("grow", func(s gpu.Stats) bool { return s.KeepFreeGrows > s0.KeepFreeGrows }) {
					t.Fatalf("cycle %d: the memory came back and the budget did not rise", cycle)
				}
				step(8)
				if st.GPULayers() != m.Cfg.NLayer || st.Reclaims() != st.Relocations() || !st.HeadOnDevice() {
					t.Fatalf("cycle %d: memory back: %d of %d on the card, %d reclaimed of %d relocated, projection there %v (%q)",
						cycle, st.GPULayers(), m.Cfg.NLayer, st.Reclaims(), st.Relocations(), st.HeadOnDevice(), g.Err())
				}
				l := ledgerOf(g, m, st)
				t.Logf("cycle %d: %d block(s) to the CPU and back; card ledger %d, backend %d, pool %d, frames %d, heap %d",
					cycle, went, l.used, l.alloc, l.pool, l.mapped, l.heap)
				if cycle == 0 {
					base = l
					continue
				}
				if d := l.differs(base); d != "" {
					t.Errorf("cycle %d left memory behind: %s", cycle, d)
				}
			}
			slices.Sort(errs)
			d := errs[len(errs)/2]
			t.Logf("%d positions through three squeezes; vs host %.2e (band %.2e)", len(errs), d, band)
			if d > bound {
				t.Fatalf("the squeezed run parts from the host by %.2e, past %.2e", d, bound)
			}
		})
	}
}

// TestAHostFloorPagesTheFramesAndBack: the host's free memory falling below
// its floor lowers the instance's page quota and its frames evict, and
// coming back raises it to what was asked; the tokens are a static run's, bit
// for bit, and the frames and the heap come back. The violation is the same
// read with no floor: nothing is watched and the quota never moves.
func TestAHostFloorPagesTheFramesAndBack(t *testing.T) {
	m, ids, _ := relocationModel(t)
	ids = ids[:64]
	ref := testInstance(t, m, relocMaxSeq)
	static := teacherForced(t, ref, ids)
	ref.Close()
	const floor = 4 << 30
	for _, watch := range []bool{true, false} {
		t.Run(map[bool]string{true: "watched", false: "violation-unwatched"}[watch], func(t *testing.T) {
			// The host's free memory is what another party and the frames
			// leave of 64 GiB: frames evicted come back as free memory.
			const total = 64 << 30
			var other atomic.Uint64
			var in atomic.Pointer[Instance]
			read := func() (uint64, uint64) {
				used := other.Load()
				if s := in.Load(); s != nil {
					used += s.fr.Held()
				}
				return sat(total, used), total
			}
			o := []Option{withHostFree(read), WithKeepFreeEvery(10 * time.Millisecond)}
			if watch {
				o = append(o, WithKeepFree(floor))
			}
			st := testInstance(t, m, relocMaxSeq, o...)
			defer st.Close()
			in.Store(st)
			asked := st.PageBudget()
			wait := func(done func() bool) bool {
				for end := time.Now().Add(5 * time.Second); time.Now().Before(end); time.Sleep(5 * time.Millisecond) {
					if done() {
						return true
					}
				}
				return false
			}
			// Each row against the static run's as it comes: the rows
			// themselves would be heap the ledger counts.
			pos, differs := 0, -1
			step := func(k int) {
				for end := pos + k; pos < end; pos++ {
					lg, err := st.Forward(ids[pos])
					if err != nil {
						t.Fatal(err)
					}
					if differs < 0 && !slices.Equal(lg, static[pos]) {
						differs = pos
					}
				}
			}
			step(8)
			if h := st.fr.Held(); h < 2*keepBand {
				t.Fatalf("the frames hold %d bytes: a quarter of them is inside the watch's band", h)
			}
			var base keepLedger
			for cycle := 0; cycle < 3; cycle++ {
				held := st.fr.Held()
				k0 := st.KeepFreeStats()
				// A quarter of what the frames hold below the floor.
				other.Store(total - floor - held + held/4)
				squeezed := wait(func() bool { return st.KeepFreeStats().Shrinks > k0.Shrinks })
				step(8)
				if !watch {
					if squeezed || st.PageBudget() != asked {
						t.Fatalf("unwatched: shrink %v, quota %d of %d asked", squeezed, st.PageBudget(), asked)
					}
					t.Logf("unwatched: the host below its floor and the quota stays %d", asked)
					return
				}
				q := st.PageBudget()
				if !squeezed || q >= held || st.fr.Held() > q {
					t.Fatalf("cycle %d: %d held, the floor crossed: shrink %v, quota %d, %d held after", cycle, held, squeezed, q, st.fr.Held())
				}
				other.Store(0)
				if !wait(func() bool { return st.PageBudget() == asked }) {
					t.Fatalf("cycle %d: the memory came back and the quota is %d of %d asked", cycle, st.PageBudget(), asked)
				}
				step(8)
				l := ledgerOf(nil, m, st)
				t.Logf("cycle %d: quota %d -> %d -> %d, frames %d, heap %d", cycle, asked, q, st.PageBudget(), l.mapped, l.heap)
				if cycle == 0 {
					base = l
					continue
				}
				if d := l.differs(base); d != "" {
					t.Errorf("cycle %d left memory behind: %s", cycle, d)
				}
			}
			if differs >= 0 {
				t.Fatalf("paging the frames under the floor changed the answer at position %d", differs)
			}
		})
	}
}

// TestAFloorAboveTheHostIsRefused: a floor at or above the host's memory is
// not memory kept free but nothing to run in, and the instance says so.
func TestAFloorAboveTheHostIsRefused(t *testing.T) {
	m, _, _ := relocationModel(t)
	_, err := NewInstance(m, 64, WithKeepFree(64<<30), withHostFree(func() (uint64, uint64) { return 8 << 30, 16 << 30 }))
	if err == nil || !strings.Contains(err.Error(), "leaves it nothing") {
		t.Fatalf("a 64 GiB floor on a 16 GiB host: %v", err)
	}
}
