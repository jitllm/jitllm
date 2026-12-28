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
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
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

// shareOf is floor bytes as a share of d's total memory, and the bytes that
// share resolves back to there.
func shareOf(t *testing.T, d backend.Device, floor uint64) (sched.Mem, uint64) {
	t.Helper()
	_, total, err := d.Mem()
	if err != nil || total == 0 {
		t.Fatalf("the card's total memory: %d, %v", total, err)
	}
	m := sched.Percent(float64(floor) / float64(total) * 100)
	return m, m.Of(total)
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
func (l keepLedger) differs(base keepLedger) string { return l.past(base, false) }

// grew is what l holds past base: a ledger that may come in under it. A
// device every block and the projection left drops its scratch
// (dropIfEmpty) and builds it again when they return, and not byte for byte
// the scratch the placement made: on the relocation model 1,037,312 bytes
// of scratch and 23,552 of their rounding fewer (gpu.Stats.ScratchBytes),
// in whichever cycle a tier emptied.
func (l keepLedger) grew(base keepLedger) string { return l.past(base, true) }

func (l keepLedger) past(base keepLedger, less bool) string {
	var out []string
	for _, f := range []struct {
		name    string
		got, at uint64
	}{{"card ledger", l.used, base.used}, {"backend allocated", l.alloc, base.alloc},
		{"pool used", l.pool, base.pool}, {"frames mapped", l.mapped, base.mapped}} {
		if f.got != f.at && !(less && f.got < f.at) {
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
	got, n, b := run(gpu.WithKeepFree(gpu.KeepFree{Named: map[string]sched.Mem{device.Name(spec): sched.Bytes(floor)}}),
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
	// The same floor as a share of the card's total memory resolves to the
	// same bytes and places the same blocks; resolved against free memory
	// instead it keeps less and places more.
	pct, pb := shareOf(t, raw, floor)
	_, np, bp := run(gpu.WithKeepFree(gpu.KeepFree{Named: map[string]sched.Mem{device.Name(spec): pct}}),
		gpu.WithoutKeepFreeWatch())
	t.Logf("as %v of the card: floor %.2f GiB, budget %.2f GiB (%s), %d of %d blocks placed",
		pct, float64(bp.Floor)/(1<<30), float64(bp.Limit)/(1<<30), bp.Why, np, m.Cfg.NLayer)
	if bp.Floor != pb || sat(max(pb, floor), min(pb, floor)) > 1<<10 {
		t.Fatalf("%v of the card keeps %d bytes, want %d (the %d-byte floor it stands for)", pct, bp.Floor, pb, floor)
	}
	if np != n {
		t.Fatalf("%v of the card placed %d blocks, its %d bytes %d", pct, np, floor, n)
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
			// The floor leaves the tier room for the whole model and 2 GiB:
			// as a share of the card's total, where the whole card goes
			// by bytes.
			floor := freeOn(t, raw) - (used + 2<<30)
			fig := sched.Bytes(floor)
			if !whole {
				fig, floor = shareOf(t, raw, floor)
			}
			o := []gpu.Option{gpu.WithDevices(spec), gpu.WithKeepFreeEvery(20 * time.Millisecond),
				gpu.WithKeepFree(gpu.KeepFree{Named: map[string]sched.Mem{device.Name(spec): fig}})}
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
			// The rows' walks a squeeze gives back first form again once the
			// memory is back (Instance.reclaim, gpu.GPU.FormOptional).
			walks := walksOf(g)
			if watch && walks == 0 {
				t.Fatalf("the placement formed no rows' walks: the gate cannot see them come back")
			}
			var base keepLedger
			for cycle := 0; cycle < 3; cycle++ {
				s0 := g.Stats()
				// A sixteenth of what the model holds below the floor, past
				// its rows' walks, which go first (walksOf): with the
				// watch's band, less than its blocks, so moving some of them
				// keeps it. Whole, more than the model: every block and the
				// projection go.
				take := freeOn(t, raw) - floor + used/16 + walksOf(g)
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
				if w := walksOf(g); w != 0 {
					release()
					t.Fatalf("cycle %d: %d block(s) moved off the card while its rows' walks held %d bytes", cycle, went, w)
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
				if w := walksOf(g); w != walks {
					t.Fatalf("cycle %d: memory back, every block back, and the rows' walks hold %d bytes, %d before the squeeze gave them back",
						cycle, w, walks)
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

// TestWalksGivenToAPeerComeBack: two models on one card's pool, the first
// with room for its blocks and its rows' walks and little more. The second
// model's block takes its room from the first's walks (fromPeer gives them
// before any block pages); the second model closed, the room is back, and
// the first's next tokens form its walks again, as many bytes as its
// placement formed, coherent with the host. No budget moved, so nothing but
// the room report brings them back: against a card that forms the walks only
// at a placement or a raised budget, they stay given.
func TestWalksGivenToAPeerComeBack(t *testing.T) {
	m, ids, _ := relocationModel(t)
	ids = ids[:48]
	host := relocRun(t, m, nil, ids, false)
	ref := swaTierWith(t)
	band := swaMedian(relocRun(t, m, ref, ids, false), host, 0)
	ref.Close()
	bound := max(1e-3, 10*band)
	probe, err := openGPU(t, relocOpts()...)
	if err != nil || probe == nil {
		noDevice(t, "device", err)
	}
	ps := testInstance(t, m, relocMaxSeq, WithKVPrewarm(false))
	ps.SetDevice(probe)
	for _, id := range ids[:16] {
		if _, err := ps.Forward(id); err != nil {
			t.Fatal(err)
		}
	}
	placed, walks := placedBytes(probe), walksOf(probe)
	ps.Close()
	probe.Close()
	if walks == 0 {
		t.Fatalf("the placement formed no rows' walks: the gate cannot see them come back")
	}
	whole := placed + walks + 64<<20
	reg := gpu.NewPoolRegistry()
	ga, err := openGPU(t, relocOpts(gpu.WithBudget(sched.Bytes(whole)), gpu.WithPoolRegistry(reg))...)
	if err != nil || ga == nil {
		noDevice(t, "device", err)
	}
	defer ga.Close()
	st := testInstance(t, m, relocMaxSeq, WithKVPrewarm(false))
	defer st.Close()
	st.SetDevice(ga)
	st.SetRelocate(true)
	n := m.Cfg.NLayer
	var errs []float64
	pos := 0
	step := func(k int) {
		for ; k > 0 && pos < len(ids); k-- {
			lg, err := st.Forward(ids[pos])
			if err != nil {
				t.Fatalf("position %d: %v", pos, err)
			}
			errs = append(errs, swaNMSE(lg[:min(len(lg), swaSlice)], host[pos]))
			pos++
		}
	}
	step(16)
	if st.GPULayers() != n || walksOf(ga) != walks {
		t.Fatalf("under %d bytes: %d of %d blocks placed, walks %d of %d: the gate tests nothing",
			whole, st.GPULayers(), n, walksOf(ga), walks)
	}
	gb, err := openGPU(t, relocOpts(gpu.WithBudget(sched.Bytes(whole)), gpu.WithPoolRegistry(reg))...)
	if err != nil {
		t.Fatal(err)
	}
	mb, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.jlm")))
	if err != nil {
		gb.Close()
		t.Fatal(err)
	}
	sb := testInstance(t, mb, 64, WithKVPrewarm(false))
	if err := sb.SetDeviceLayers(gb, 1); err != nil || sb.GPULayers() != 1 {
		sb.Close()
		gb.Close()
		mb.Close()
		t.Fatalf("the second model placed %d blocks, not 1: %v %q", sb.GPULayers(), err, gb.Err())
	}
	given := walksOf(ga)
	sb.Close()
	gb.Close()
	mb.Close()
	if given >= walks || st.GPULayers() != n {
		t.Fatalf("the second model's block took no walk: walks %d of %d, %d of %d blocks on the card: the gate tests nothing",
			given, walks, st.GPULayers(), n)
	}
	step(8)
	if got := walksOf(ga); got != walks || st.GPULayers() != n {
		t.Fatalf("the second model closed: the rows' walks hold %d bytes, %d at the placement, %d beside it; %d of %d blocks",
			got, walks, given, st.GPULayers(), n)
	}
	t.Logf("the peer's block took %d of the walks' %d bytes; it closed, and they hold %d again", walks-given, walks, walks)
	slices.Sort(errs)
	if d := errs[len(errs)/2]; d > bound {
		t.Fatalf("the run parts from the host by %.2e, past %.2e", d, bound)
	}
}

// TestABlockComesBackBeforeTheWalks: a floor squeezes the card by the rows'
// walks and some blocks, which move off it. The memory comes back in two parts: first all but 64 MiB
// of what the blocks and the walks held, and the raise forms the walks in
// the room the blocks that left would take, before they are offered. The
// blocks outrank the walks: the next tokens bring every block back, the
// walks giving the room they took; with the rest back the walks form again.
// Against a card that declines a resident block for room its own walks
// hold, the blocks stay on the host.
func TestABlockComesBackBeforeTheWalks(t *testing.T) {
	m, ids, used := relocationModel(t)
	ids = ids[:64]
	spec := testdevices.One("cuda:0")
	raw := rawDevice(t, spec)
	defer raw.Close()
	host := relocRun(t, m, nil, ids, false)
	ref := swaTierWith(t, gpu.WithDevices(spec))
	band := swaMedian(relocRun(t, m, ref, ids, false), host, 0)
	ref.Close()
	bound := max(1e-3, 10*band)
	var widest uint64
	for li := range m.Cfg.NLayer {
		b, _ := m.BlockBytes(li)
		widest = max(widest, b)
	}
	floor := freeOn(t, raw) - (used + 2<<30)
	g, err := openGPU(t, relocOpts(gpu.WithDevices(spec), gpu.WithKeepFreeEvery(20*time.Millisecond),
		gpu.WithKeepFree(gpu.KeepFree{Named: map[string]sched.Mem{device.Name(spec): sched.Bytes(floor)}}))...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	st := testInstance(t, m, relocMaxSeq, WithKVPrewarm(false))
	defer st.Close()
	st.SetDevice(g)
	st.SetRelocate(true)
	n := m.Cfg.NLayer
	var errs []float64
	pos := 0
	step := func(k int) {
		for ; k > 0 && pos < len(ids); k-- {
			lg, err := st.Forward(ids[pos])
			if err != nil {
				t.Fatalf("position %d: %v", pos, err)
			}
			errs = append(errs, swaNMSE(lg[:min(len(lg), swaSlice)], host[pos]))
			pos++
		}
	}
	wait := func(done func(gpu.Stats) bool) bool {
		for end := time.Now().Add(15 * time.Second); time.Now().Before(end); time.Sleep(10 * time.Millisecond) {
			if done(g.Stats()) {
				return true
			}
		}
		return false
	}
	step(16)
	s0, walks := g.Stats(), walksOf(g)
	if st.GPULayers() != n || walks == 0 {
		t.Fatalf("%d of %d blocks placed, walks %d bytes: the gate tests nothing", st.GPULayers(), n, walks)
	}
	take := freeOn(t, raw) - floor + walks + 3*widest
	release := hold(t, raw, take)
	defer func() { release() }()
	if !wait(func(s gpu.Stats) bool { return s.KeepFreeShrinks > s0.KeepFreeShrinks }) {
		t.Fatalf("%.2f GiB taken below the floor and the budget did not fall", float64(take)/(1<<30))
	}
	step(8)
	went := st.Relocations()
	if went == 0 || walksOf(g) != 0 {
		t.Fatalf("squeezed by the walks and three blocks: %d block(s) moved, walks %d bytes: the gate tests nothing",
			went, walksOf(g))
	}
	// The raise's room past what the card holds now: the room it held before
	// the squeeze, less 64 MiB (keepBand is the 256 MiB the watch leaves).
	s1 := g.Stats()
	room := s0.BudgetUsed - 64<<20 - s1.BudgetUsed
	back := freeOn(t, raw) + take - floor - 256<<20
	if back <= room {
		t.Fatalf("the memory coming back holds %d bytes past the floor, not the %d the raise is to give", back, room)
	}
	rest := back - room
	releaseRest := hold(t, raw, rest)
	release()
	release = releaseRest
	if !wait(func(s gpu.Stats) bool { return s.KeepFreeGrows > s1.KeepFreeGrows }) {
		t.Fatalf("part of the memory came back and the budget did not rise")
	}
	raised := walksOf(g)
	if raised == 0 {
		t.Fatalf("the raise formed no walk beside the blocks that left (%q): the gate tests nothing", g.Err())
	}
	step(8)
	if st.GPULayers() != n || st.Reclaims() != st.Relocations() {
		t.Fatalf("room for every block: %d of %d on the card, %d reclaimed of %d relocated, walks %d bytes at the raise, %d now (%q)",
			st.GPULayers(), n, st.Reclaims(), st.Relocations(), raised, walksOf(g), g.Err())
	}
	t.Logf("%d block(s) moved off; the raise formed %d of the walks' %d bytes, and every block came back beside %d",
		went, raised, walks, walksOf(g))
	s2 := g.Stats()
	release()
	release = func() {}
	if !wait(func(s gpu.Stats) bool { return s.KeepFreeGrows > s2.KeepFreeGrows }) {
		t.Fatalf("the memory came back and the budget did not rise")
	}
	step(8)
	if got := walksOf(g); got != walks || st.GPULayers() != n {
		t.Fatalf("the memory back: walks %d of %d bytes, %d of %d blocks", got, walks, st.GPULayers(), n)
	}
	slices.Sort(errs)
	if d := errs[len(errs)/2]; d > bound {
		t.Fatalf("the run parts from the host by %.2e, past %.2e", d, bound)
	}
}

// TestASettledFloorRelocatesWhatCannotPageIn: a card whose budget holds no
// slot to swap a paged-out block through, with relocation on, moves blocks
// off until what stays pages in, and runs, coherent with the host; with the
// room back, every block returns. Two ways the slots go: a floor's squeeze no
// step answers for keepSettleAfter pages the weights out where they are
// (KeepFreePaged), every page and walk less half a block taken below the
// floor, so the free memory sits over it and the watch squeezes no further;
// and a budget the caller lowers to what stays and half a block. Against a
// reservation that does not see the starved slots (devTier.pagesStarve), the
// first token ends with the device declining block 0: nothing can be paged
// out.
func TestASettledFloorRelocatesWhatCannotPageIn(t *testing.T) {
	m, ids, used := relocationModel(t)
	ids = ids[:48]
	spec := testdevices.One("cuda:0")
	raw := rawDevice(t, spec)
	defer raw.Close()
	host := relocRun(t, m, nil, ids, false)
	ref := swaTierWith(t, gpu.WithDevices(spec))
	band := swaMedian(relocRun(t, m, ref, ids, false), host, 0)
	ref.Close()
	bound := max(1e-3, 10*band)
	var widest uint64
	for li := range m.Cfg.NLayer {
		b, _ := m.BlockBytes(li)
		widest = max(widest, b)
	}
	for _, floored := range []bool{true, false} {
		t.Run(map[bool]string{true: "floor", false: "budget"}[floored], func(t *testing.T) {
			floor := freeOn(t, raw) - (used + 2<<30)
			o := []gpu.Option{gpu.WithDevices(spec)}
			if floored {
				o = append(o, gpu.WithKeepFreeEvery(20*time.Millisecond),
					gpu.WithKeepFree(gpu.KeepFree{Named: map[string]sched.Mem{device.Name(spec): sched.Bytes(floor)}}))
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
			n := m.Cfg.NLayer
			if st.GPULayers() != n {
				t.Fatalf("%d of %d blocks placed under a floor that leaves room for them all", st.GPULayers(), n)
			}
			var errs []float64
			pos := 0
			step := func(k int) {
				for ; k > 0 && pos < len(ids); k-- {
					lg, err := st.Forward(ids[pos])
					if err != nil {
						t.Fatalf("position %d: %v", pos, err)
					}
					errs = append(errs, swaNMSE(lg[:min(len(lg), swaSlice)], host[pos]))
					pos++
				}
			}
			wait := func(done func(gpu.Stats) bool) bool {
				for end := time.Now().Add(15 * time.Second); time.Now().Before(end); time.Sleep(10 * time.Millisecond) {
					if done(g.Stats()) {
						return true
					}
				}
				return false
			}
			step(16)
			s0 := g.Stats()
			limit := g.Budgets()[0].Limit
			release := func() {}
			if floored {
				take := freeOn(t, raw) - floor + walksOf(g) + s0.ResidentPageBytes - widest/2
				release = hold(t, raw, take)
				if !wait(func(s gpu.Stats) bool { return s.KeepFreePaged > s0.KeepFreePaged }) {
					release()
					t.Fatalf("%.2f GiB taken below the floor: the squeeze never settled in place (shrinks %d, paged %d)",
						float64(take)/(1<<30), g.Stats().KeepFreeShrinks-s0.KeepFreeShrinks, g.Stats().KeepFreePaged-s0.KeepFreePaged)
				}
			} else if _, err := g.SetBudget(s0.BudgetUsed - s0.ResidentPageBytes - walksOf(g) + widest/2); err != nil {
				t.Fatal(err)
			}
			if s := g.Stats(); s.Slots != 0 || s.ResidentPageBytes != 0 {
				release()
				t.Fatalf("%d slot(s) and %d resident page bytes left: no block is starved, the gate tests nothing",
					s.Slots, s.ResidentPageBytes)
			}
			r0 := st.Relocations()
			step(8)
			went := st.Relocations() - r0
			if went == 0 {
				release()
				t.Fatalf("a budget with no slot ran 8 tokens and moved no block off the card (%q)", g.Err())
			}
			t.Logf("no slot: %d of %d block(s) moved to the CPU, %d on the card", went, n, st.GPULayers())
			release()
			if floored && !wait(func(s gpu.Stats) bool { return s.KeepFreeGrows > s0.KeepFreeGrows }) {
				t.Fatalf("the memory came back and the budget did not rise")
			}
			if !floored {
				if _, err := g.SetBudget(limit); err != nil {
					t.Fatal(err)
				}
			}
			step(8)
			if st.GPULayers() != n || st.Reclaims() != st.Relocations() {
				t.Fatalf("room back: %d of %d on the card, %d reclaimed of %d relocated (%q)",
					st.GPULayers(), n, st.Reclaims(), st.Relocations(), g.Err())
			}
			slices.Sort(errs)
			if d := errs[len(errs)/2]; d > bound {
				t.Fatalf("the starved run parts from the host by %.2e, past %.2e", d, bound)
			}
		})
	}
}

// TestTwoTiersOnACardShareItsFloor: two tiers on one card, each running the
// model, keep one floor through the registry a server passes: memory another
// party takes below the floor comes off the two together once -- the
// shortfall and the band, give or take a block each, about half from each,
// each tier's rows' walks before any of its blocks -- the floor holds, and
// while the memory is held neither budget grows back; released, every block
// returns to both, twice, and neither tier's ledger grows past where the
// first cycle left it. The watches run on the test's clock
// (gpu.WithKeepFreeTicks), a read every 20 ms of it, which moves only when the
// test reads: how long a step takes on the wall, under -race or not, never
// lets a squeeze settle in place (keepSettleAfter), and no tier's weights
// are paged there. The violation is the same two tiers without the registry: each
// reads the card alone and gives back the whole shortfall, twice it
// together, and the budgets grow back.
func TestTwoTiersOnACardShareItsFloor(t *testing.T) {
	for _, shared := range []bool{true, false} {
		t.Run(map[bool]string{true: "registry", false: "violation-no-registry"}[shared], func(t *testing.T) {
			for _, l := range twoTiersShareTheFloor(t, shared) {
				t.Error(l)
			}
		})
	}
}

// twoTiersShareTheFloor is TestTwoTiersOnACardShareItsFloor's run, with
// or without the registry, each tier opened with opts too. It fails t on
// what the floor must do and returns what the ledger check found: what a
// tier held after a later cycle past what it held after the first.
func twoTiersShareTheFloor(t *testing.T, shared bool, opts ...gpu.Option) (left []string) {
	m, ids, used := relocationModel(t)
	ids = ids[:160]
	spec := testdevices.One("cuda:0")
	raw := rawDevice(t, spec)
	defer raw.Close()
	var reg *gpu.PoolRegistry
	if shared {
		reg = gpu.NewPoolRegistry()
	}
	// The floor leaves the tiers room for both models and 2 GiB.
	floor := freeOn(t, raw) - (2*used + 2<<30)
	var gs [2]*gpu.GPU
	var sts [2]*Instance
	var ticks [2]chan time.Time
	// Both tiers open before either places, so each opens at the card's own
	// free memory: a tier reading the card after the other's weights has a
	// budget short of them, which without the registry (the violation) is
	// every byte the first tier spent.
	for i := range gs {
		ticks[i] = make(chan time.Time)
		o := append([]gpu.Option{gpu.WithDevices(spec), gpu.WithKeepFreeTicks(ticks[i]),
			gpu.WithKeepFree(gpu.KeepFree{Named: map[string]sched.Mem{device.Name(spec): sched.Bytes(floor)}})}, opts...)
		if reg != nil {
			o = append(o, gpu.WithPoolRegistry(reg))
		}
		g, err := openGPU(t, relocOpts(o...)...)
		if err != nil || g == nil {
			noDevice(t, spec, err)
		}
		defer g.Close()
		gs[i] = g
	}
	for i, g := range gs {
		st := testInstance(t, m, relocMaxSeq, WithKVPrewarm(false))
		defer st.Close()
		st.SetDevice(g)
		st.SetRelocate(true)
		if st.GPULayers() != m.Cfg.NLayer {
			t.Fatalf("tier %d: %d of %d blocks placed under a floor that leaves room for both models (%q)", i, st.GPULayers(), m.Cfg.NLayer, g.Err())
		}
		sts[i] = st
	}
	// A send returns once the tier's watch has finished the read before it.
	now := time.Now()
	tick := func() {
		t.Helper()
		now = now.Add(20 * time.Millisecond)
		for i, c := range ticks {
			select {
			case c <- now:
			case <-time.After(time.Minute):
				t.Fatalf("tier %d's watch took no read for a minute", i)
			}
		}
	}
	pos := 0
	step := func(k int) {
		for ; k > 0 && pos < len(ids); k-- {
			for _, st := range sts {
				if _, err := st.Forward(ids[pos]); err != nil {
					t.Fatal(err)
				}
			}
			pos++
		}
	}
	stat := func(f func(gpu.Stats) int) (n int) {
		for _, g := range gs {
			n += f(g.Stats())
		}
		return n
	}
	held := func() (n uint64) {
		for _, g := range gs {
			n += g.Budgets()[0].Used
		}
		return n
	}
	step(16)
	var base [2]keepLedger
	for cycle := 0; cycle < 3; cycle++ {
		shrinks, grows := stat(func(s gpu.Stats) int { return s.KeepFreeShrinks }), stat(func(s gpu.Stats) int { return s.KeepFreeGrows })
		h0 := held()
		var each [2]uint64
		for i, g := range gs {
			each[i] = g.Budgets()[0].Used
		}
		// Half of what one model holds below the floor, past their rows'
		// walks, which go first (walksOf): more than a block of either, so
		// once and twice it part.
		release := hold(t, raw, freeOn(t, raw)-floor+used/2+walksOf(gs[:]...))
		need := floor + 256<<20 - freeOn(t, raw)
		both := func() bool {
			for _, g := range gs {
				if g.Stats().KeepFreeShrinks == 0 {
					return false
				}
			}
			return stat(func(s gpu.Stats) int { return s.KeepFreeShrinks }) > shrinks
		}
		for i := 0; i < 8 && !both(); i++ {
			tick()
		}
		step(8)
		// Held while the tokens run: forty reads, two a token.
		for i := 0; i < 20; i++ {
			step(1)
			tick()
			tick()
		}
		tick()
		given := sat(h0, held())
		for i, g := range gs {
			each[i] = sat(each[i], g.Budgets()[0].Used)
		}
		regrew := stat(func(s gpu.Stats) int { return s.KeepFreeGrows }) - grows
		free := freeOn(t, raw)
		t.Logf("cycle %d: %.2f GiB short with the band: %.2f GiB given back by the two (%.2f and %.2f GiB; %d and %d of %d blocks on the card), %.2f GiB free over a %.2f GiB floor, %d grow(s) while held",
			cycle, float64(need)/(1<<30), float64(given)/(1<<30), float64(each[0])/(1<<30), float64(each[1])/(1<<30),
			sts[0].GPULayers(), sts[1].GPULayers(), m.Cfg.NLayer,
			float64(free)/(1<<30), float64(floor)/(1<<30), regrew)
		once := given >= need-need/16 && given < need+need/2
		if !shared {
			release()
			if once && regrew == 0 {
				t.Fatalf("no registry: %.2f GiB given back for %.2f short and no grow: the tiers kept one floor without one", float64(given)/(1<<30), float64(need)/(1<<30))
			}
			return nil
		}
		// The two hold alike, so each gives back about half, and moves
		// its own blocks rather than the first to step moving the
		// card's share and the other paging.
		even := min(each[0], each[1]) >= need/4 && max(sts[0].GPULayers(), sts[1].GPULayers()) <= min(sts[0].GPULayers(), sts[1].GPULayers())+2
		// Each gives the same kind first: no block leaves a tier that still
		// holds its walks.
		kind := true
		for i, g := range gs {
			kind = kind && (sts[i].GPULayers() == m.Cfg.NLayer || g.Stats().OptionalBytes == 0)
		}
		paged := stat(func(s gpu.Stats) int { return s.KeepFreePaged })
		if !once || regrew != 0 || free < floor || !even || !kind || paged != 0 {
			release()
			for i, g := range gs {
				b, s := g.Budgets()[0], g.Stats()
				t.Logf("tier %d: used %d of %d (pool %d of %d, floor %d), %d read(s), %d shrink(s), %d grow(s), %d paged, squeezed %v, %d relocated, %d held by its walks (%q)",
					i, b.Used, b.Limit, b.PoolUsed, b.PoolLimit, b.Floor, s.KeepFreeReads, s.KeepFreeShrinks, s.KeepFreeGrows,
					s.KeepFreePaged, g.Squeezed(), sts[i].Relocations(), s.OptionalBytes, g.Err())
			}
			t.Fatalf("cycle %d: %.2f GiB given back for %.2f short (%.2f and %.2f GiB), %d grow(s) while held, %.2f GiB free under a %.2f GiB floor, %d squeeze(s) paged in place",
				cycle, float64(given)/(1<<30), float64(need)/(1<<30), float64(each[0])/(1<<30), float64(each[1])/(1<<30),
				regrew, float64(free)/(1<<30), float64(floor)/(1<<30), paged)
		}
		release()
		for i := 0; i < 8; i++ {
			tick()
			if gs[0].Stats().KeepFreeGrows > 0 && gs[1].Stats().KeepFreeGrows > 0 && stat(func(s gpu.Stats) int { return s.KeepFreeGrows }) > grows {
				break
			}
		}
		tick()
		step(8)
		for i, st := range sts {
			if st.GPULayers() != m.Cfg.NLayer || st.Reclaims() != st.Relocations() {
				t.Fatalf("cycle %d: memory back: tier %d has %d of %d on the card, %d reclaimed of %d relocated (%q)",
					cycle, i, st.GPULayers(), m.Cfg.NLayer, st.Reclaims(), st.Relocations(), gs[i].Err())
			}
			l := ledgerOf(gs[i], m, st)
			t.Logf("cycle %d: tier %d ledger %+v", cycle, i, l)
			if cycle == 0 {
				base[i] = l
				continue
			}
			if d := l.grew(base[i]); d != "" {
				left = append(left, fmt.Sprintf("cycle %d: tier %d left memory behind: %s", cycle, i, d))
			}
		}
	}
	return left
}

// walksOf is what gs's rows' walks hold (Stats.OptionalBytes): a floor's
// squeeze takes their room before any block moves, so a gate that moves
// blocks takes it past them.
func walksOf(gs ...*gpu.GPU) (n uint64) {
	for _, g := range gs {
		n += g.Stats().OptionalBytes
	}
	return n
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
	for _, mode := range []string{"watched", "watched-share", "violation-unwatched"} {
		watch := mode != "violation-unwatched"
		t.Run(mode, func(t *testing.T) {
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
			switch mode {
			case "watched":
				o = append(o, WithKeepFree(sched.Bytes(floor)))
			case "watched-share":
				// 6.25% of the 64 GiB total is the same 4 GiB.
				o = append(o, WithKeepFree(sched.Percent(6.25)))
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
	_, err := NewInstance(m, 64, WithKeepFree(sched.Bytes(64<<30)), withHostFree(func() (uint64, uint64) { return 8 << 30, 16 << 30 }))
	if err == nil || !strings.Contains(err.Error(), "leaves it nothing") {
		t.Fatalf("a 64 GiB floor on a 16 GiB host: %v", err)
	}
	_, err = NewInstance(m, 64, WithKeepFree(sched.Percent(10)), withHostFree(func() (uint64, uint64) { return 0, 0 }))
	if err == nil || !strings.Contains(err.Error(), "reports no total memory") {
		t.Fatalf("10%% of a host that reports no total: %v", err)
	}
}

// TestAHostShareIsOfTheTotal: a share of the host's memory -- the floor and
// the page quota -- resolves against the total the host reports, not what is
// free: on a host with 8 of 16 GiB free, 25% keeps 4 GiB and a 12.5% quota is
// 2 GiB. Resolved against free memory, the violation, they are half that.
func TestAHostShareIsOfTheTotal(t *testing.T) {
	half := func() (uint64, uint64) { return 8 << 30, 16 << 30 }
	var g sched.GCPlan
	for _, tc := range []struct {
		name         string
		keep, budget sched.Mem
		set          bool
		floor, quota uint64
	}{
		{"floor", sched.Percent(25), sched.Mem{}, false, 4 << 30, 0},
		{"quota", sched.Mem{}, sched.Percent(12.5), true, 0, 2 << 30},
		{"both", sched.Percent(25), sched.Percent(12.5), true, 4 << 30, 2 << 30},
		{"bytes", sched.Bytes(4 << 30), sched.Bytes(2 << 30), true, 4 << 30, 2 << 30},
	} {
		opt := modelOpts{keepFree: tc.keep, pageBudget: tc.budget, pageBudgetSet: tc.set, hostFree: half}
		q, f, err := keepQuota(opt, g, 0)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if f != tc.floor {
			t.Errorf("%s: floor %d, want %d", tc.name, f, tc.floor)
		}
		if tc.quota > 0 && q != tc.quota {
			t.Errorf("%s: quota %d, want %d", tc.name, q, tc.quota)
		}
	}
}

// secondModel is the relocation gates' model opened again: the same
// weights under another model id, as a server's second model is.
func secondModel(t *testing.T) *model.Model {
	t.Helper()
	m, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.jlm")))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

// TestTwoModelsKeepOneHostFloor: two models' instances sharing one
// PageFloor, as a server's do, keep one host floor: memory another party
// takes below it comes off their page quotas together once -- the shortfall
// and the band, a page or so each, about half from each -- and while it is
// held neither quota grows back; released, both quotas return to what was
// asked, the tokens are a static run's bit for bit, and each instance's
// frames and the heap come back to where the first cycle left them. The
// violation is the same two instances each keeping the floor alone: each
// reads the host and gives back the whole shortfall, twice it together, and
// the quotas grow back.
func TestTwoModelsKeepOneHostFloor(t *testing.T) {
	ma, ids, _ := relocationModel(t)
	ids = ids[:96]
	mb := secondModel(t)
	ref := testInstance(t, ma, relocMaxSeq)
	static := teacherForced(t, ref, ids)
	ref.Close()
	const floor = 4 << 30
	const total = 64 << 30
	for _, shared := range []bool{true, false} {
		t.Run(map[bool]string{true: "one-floor", false: "violation-each-alone"}[shared], func(t *testing.T) {
			// The host's free memory is what another party and the two
			// models' frames leave of 64 GiB.
			var other atomic.Uint64
			var in [2]atomic.Pointer[Instance]
			read := func() (uint64, uint64) {
				used := other.Load()
				for i := range in {
					if s := in[i].Load(); s != nil {
						used += s.fr.Held()
					}
				}
				return sat(total, used), total
			}
			// Each asks 16 GiB, as a server divides the host between its
			// models: what was asked of the two fits the host past the floor.
			o := []Option{withHostFree(read), WithKeepFreeEvery(10 * time.Millisecond), WithKeepFree(sched.Bytes(floor)),
				WithPageBudget(sched.Bytes(16 << 30)), sharedCPU(t)}
			if shared {
				o = append(o, WithPageFloor(NewPageFloor()))
			}
			var sts [2]*Instance
			var asked [2]uint64
			for i, m := range []*model.Model{ma, mb} {
				st := testInstance(t, m, relocMaxSeq, o...)
				defer st.Close()
				in[i].Store(st)
				sts[i], asked[i] = st, st.PageBudget()
			}
			stats := func() (k KeepFreeStats) {
				for _, st := range sts {
					s := st.KeepFreeStats()
					k.Reads, k.Shrinks, k.Grows = k.Reads+s.Reads, k.Shrinks+s.Shrinks, k.Grows+s.Grows
				}
				return k
			}
			held := func() (n uint64) {
				for _, st := range sts {
					n += st.fr.Held()
				}
				return n
			}
			wait := func(done func() bool) bool {
				for end := time.Now().Add(5 * time.Second); time.Now().Before(end); time.Sleep(5 * time.Millisecond) {
					if done() {
						return true
					}
				}
				return false
			}
			pos, differs := 0, -1
			step := func(k int) {
				for end := min(pos+k, len(ids)); pos < end; pos++ {
					for _, st := range sts {
						lg, err := st.Forward(ids[pos])
						if err != nil {
							t.Fatal(err)
						}
						if differs < 0 && !slices.Equal(lg, static[pos]) {
							differs = pos
						}
					}
				}
			}
			step(8)
			var base [2]keepLedger
			for cycle := 0; cycle < 3; cycle++ {
				k0 := stats()
				var each [2]uint64
				var shrunk [2]int64
				for i, st := range sts {
					each[i], shrunk[i] = st.fr.Held(), st.KeepFreeStats().Shrinks
				}
				h0 := held()
				// A step in flight on each when the floor is crossed, as on
				// a host serving both: a frame a reader holds leaves when
				// the reader does (jlm.Frames.Enter), so both watches read
				// the host before either model's frames go.
				var leave [2]func()
				for i, st := range sts {
					leave[i] = st.fr.Enter()
				}
				// A quarter of what the two hold below the floor.
				other.Store(total - floor - h0 + h0/4)
				need := floor + keepBand - (total - other.Load() - h0)
				cut := wait(func() bool {
					return sts[0].KeepFreeStats().Shrinks > shrunk[0] && sts[1].KeepFreeStats().Shrinks > shrunk[1]
				})
				// A few more reads with the frames still held.
				time.Sleep(50 * time.Millisecond)
				for _, l := range leave {
					l()
				}
				if !cut {
					t.Fatalf("cycle %d: the host below its floor and the quotas did not both shrink", cycle)
				}
				step(8)
				// Held while the tokens run: a quarter of a second of reads,
				// every 10 ms.
				for end := time.Now().Add(250 * time.Millisecond); time.Now().Before(end); time.Sleep(25 * time.Millisecond) {
					step(1)
				}
				given := sat(h0, held())
				for i, st := range sts {
					each[i] = sat(each[i], st.fr.Held())
				}
				regrew := stats().Grows - k0.Grows
				free, _ := read()
				t.Logf("cycle %d: %.2f GiB short with the band: %.2f GiB given back by the two (%.2f and %.2f GiB), %.2f GiB free over a %.2f GiB floor, %d grow(s) while held, %d read(s)",
					cycle, float64(need)/(1<<30), float64(given)/(1<<30), float64(each[0])/(1<<30), float64(each[1])/(1<<30),
					float64(free)/(1<<30), float64(floor)/(1<<30), regrew, stats().Reads-k0.Reads)
				once := given >= need-need/16 && given < need+need/2
				if !shared {
					if once && regrew == 0 {
						t.Fatalf("each alone: %.2f GiB given back for %.2f short and no grow: the instances kept one floor without one", float64(given)/(1<<30), float64(need)/(1<<30))
					}
					return
				}
				even := min(each[0], each[1]) >= need/4
				if !once || regrew != 0 || free < floor || !even {
					t.Fatalf("cycle %d: %.2f GiB given back for %.2f short (%.2f and %.2f GiB), %d grow(s) while held, %.2f GiB free under a %.2f GiB floor",
						cycle, float64(given)/(1<<30), float64(need)/(1<<30), float64(each[0])/(1<<30), float64(each[1])/(1<<30),
						regrew, float64(free)/(1<<30), float64(floor)/(1<<30))
				}
				other.Store(0)
				if !wait(func() bool { return sts[0].PageBudget() == asked[0] && sts[1].PageBudget() == asked[1] }) {
					t.Fatalf("cycle %d: the memory came back and the quotas are %d and %d of %d and %d asked",
						cycle, sts[0].PageBudget(), sts[1].PageBudget(), asked[0], asked[1])
				}
				step(8)
				for i, st := range sts {
					l := ledgerOf(nil, st.m, st)
					t.Logf("cycle %d: instance %d holds %d bytes of frames, %d mapped, %d resident, %d free", cycle, i, st.fr.Held(), l.mapped, st.fr.ResidentBytes(), st.fr.FreeBytes())
					if cycle == 0 {
						base[i] = l
						continue
					}
					if d := l.differs(base[i]); d != "" {
						t.Errorf("cycle %d: instance %d left memory behind: %s", cycle, i, d)
					}
				}
			}
			if differs >= 0 {
				t.Fatalf("paging the frames under one floor changed the answer at position %d", differs)
			}
		})
	}
}

// TestASiblingTierKeepsItsParentsFloor: a second model given a sibling of
// a tier with a floor (GPU.ForModel) keeps the floor with the first: memory
// another party takes below it comes off both -- their rows' walks first,
// then blocks moved off the card -- the shortfall and the band once between
// them, and released, every block of both comes back. The violation is a sibling that inherits no floor
// (gpu.Faults' "sibling", keepfree_fault_test.go): its blocks never leave.
func TestASiblingTierKeepsItsParentsFloor(t *testing.T) {
	for _, f := range siblingKeepsTheFloor(t) {
		t.Error(f)
	}
}

// siblingKeepsTheFloor is TestASiblingTierKeepsItsParentsFloor's run, the
// tier opened with opts too; it returns what the floor failed to do.
func siblingKeepsTheFloor(t *testing.T, opts ...gpu.Option) (fails []string) {
	m, ids, used := relocationModel(t)
	ids = ids[:320]
	mb := secondModel(t)
	spec := testdevices.One("cuda:0")
	raw := rawDevice(t, spec)
	defer raw.Close()
	floor := freeOn(t, raw) - (2*used + 2<<30)
	o := append([]gpu.Option{gpu.WithDevices(spec), gpu.WithKeepFreeEvery(20 * time.Millisecond),
		gpu.WithKeepFree(gpu.KeepFree{Named: map[string]sched.Mem{device.Name(spec): sched.Bytes(floor)}})}, opts...)
	g, err := openGPU(t, relocOpts(o...)...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	var sts [2]*Instance
	for i, mm := range []*model.Model{m, mb} {
		st := testInstance(t, mm, relocMaxSeq, WithKVPrewarm(false))
		defer st.Close()
		st.SetDevice(g)
		st.SetRelocate(true)
		if st.GPULayers() != mm.Cfg.NLayer {
			t.Fatalf("model %d: %d of %d blocks placed under a floor that leaves room for both (%q)", i, st.GPULayers(), mm.Cfg.NLayer, g.Err())
		}
		sts[i] = st
	}
	sib, ok := g.ForModel(mb.Id).(*gpu.GPU)
	if !ok || sib == g {
		t.Fatalf("the second model was not given a sibling tier: %T", g.ForModel(mb.Id))
	}
	gs := [2]*gpu.GPU{g, sib}
	pos := 0
	step := func(k int) {
		for ; k > 0 && pos < len(ids); k-- {
			for _, st := range sts {
				if _, err := st.Forward(ids[pos]); err != nil {
					t.Fatal(err)
				}
			}
			pos++
		}
	}
	held := func() (n uint64) {
		for _, g := range gs {
			n += g.Budgets()[0].Used
		}
		return n
	}
	step(16)
	for cycle := 0; cycle < 2; cycle++ {
		grows := gs[0].Stats().KeepFreeGrows + gs[1].Stats().KeepFreeGrows
		h0, s0 := held(), sib.Budgets()[0].Used
		var shrinks0, grows0 [2]int
		for i, g := range gs {
			shrinks0[i], grows0[i] = g.Stats().KeepFreeShrinks, g.Stats().KeepFreeGrows
		}
		release := hold(t, raw, freeOn(t, raw)-floor+used/2)
		need := floor + 256<<20 - freeOn(t, raw)
		for end := time.Now().Add(5 * time.Second); gs[0].Stats().KeepFreeShrinks == shrinks0[0] && time.Now().Before(end); time.Sleep(5 * time.Millisecond) {
		}
		step(8)
		least := sts[1].GPULayers()
		// At least a second of tokens, and until the shortfall is given back:
		// a step moves the blocks the squeeze asks for, as many as it reaches.
		for start, end := time.Now(), time.Now().Add(5*time.Second); time.Now().Before(end); {
			step(1)
			least = min(least, sts[1].GPULayers())
			if time.Since(start) >= time.Second && sat(h0, held()) >= need-need/16 {
				break
			}
			time.Sleep(50 * time.Millisecond)
		}
		given, sibGave := sat(h0, held()), sat(s0, sib.Budgets()[0].Used)
		regrew := gs[0].Stats().KeepFreeGrows + gs[1].Stats().KeepFreeGrows - grows
		t.Logf("cycle %d: %.2f GiB short with the band: %.2f GiB given back, %.2f by the sibling; the first model %d and the second %d (at least %d) of %d blocks on the card, their walks %d and %d bytes; the sibling's %d shrink(s), %d grow(s) while held",
			cycle, float64(need)/(1<<30), float64(given)/(1<<30), float64(sibGave)/(1<<30), sts[0].GPULayers(), sts[1].GPULayers(), least, m.Cfg.NLayer,
			walksOf(g), walksOf(sib), sib.Stats().KeepFreeShrinks, regrew)
		// The sibling's share: its rows' walks first, then its blocks.
		if sibGave < need/4 || least == mb.Cfg.NLayer && walksOf(sib) != 0 || sib.Stats().KeepFreeShrinks == 0 {
			fails = append(fails, fmt.Sprintf("cycle %d: the sibling kept its room under the floor: %.2f GiB given back of %.2f short, %d blocks on the card, %d bytes of walks (%d shrink(s) of its own)",
				cycle, float64(sibGave)/(1<<30), float64(need)/(1<<30), least, walksOf(sib), sib.Stats().KeepFreeShrinks))
		}
		if given < need-need/16 || given >= need+need/2 || regrew != 0 {
			fails = append(fails, fmt.Sprintf("cycle %d: %.2f GiB given back for %.2f short, %d grow(s) while held", cycle, float64(given)/(1<<30), float64(need)/(1<<30), regrew))
		}
		release()
		// Each tier the floor lowered is raised by its own watch: the blocks
		// are owed their room once both have been.
		back := func() bool {
			for i, g := range gs {
				if st := g.Stats(); st.KeepFreeShrinks > shrinks0[i] && st.KeepFreeGrows == grows0[i] {
					return false
				}
			}
			return true
		}
		for end := time.Now().Add(15 * time.Second); !back() && time.Now().Before(end); time.Sleep(5 * time.Millisecond) {
		}
		if !back() {
			fails = append(fails, fmt.Sprintf("cycle %d: the memory came back and a tier the floor lowered was not raised", cycle))
		}
		step(8)
		for i, st := range sts {
			if st.GPULayers() != m.Cfg.NLayer || st.Reclaims() != st.Relocations() {
				fails = append(fails, fmt.Sprintf("cycle %d: memory back: model %d has %d of %d on the card, %d reclaimed of %d relocated (%q); budgets %+v and %+v, walks %d and %d",
					cycle, i, st.GPULayers(), m.Cfg.NLayer, st.Reclaims(), st.Relocations(), gs[i].Err(),
					gs[0].Budgets()[0], gs[1].Budgets()[0], walksOf(gs[0]), walksOf(gs[1])))
			}
		}
		if len(fails) > 0 {
			return fails
		}
	}
	return nil
}
