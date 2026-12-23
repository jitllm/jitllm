package engine

import (
	"math"
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// cacheModel is the dense model the page cache gates run.
func cacheModel(t *testing.T) string {
	return jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf"))
}

// cardRun is one arm of a card refilling its blocks: the logits of every
// step, the bytes the model's file was read for after the warm-up, what the
// CPU device's view read and retains, and the cache's counts.
type cardRun struct {
	logits         [][]float32
	pagedAfterWarm uint64
	pageIns        int
	viewChunks     int64
	viewPages      int
	hits           int64
	cacheHeld      uint64
}

// runOnPagedCard runs ntok tokens of path on the card spec under budget
// (0: none), the CPU unlisted, every block on the card, the host's pages
// through pc. The first warm tokens warm the cache.
func runOnPagedCard(t *testing.T, path, spec string, budget uint64, pc *PageCache, ntok, warm int) (cardRun, bool) {
	t.Helper()
	ds := spec
	if budget > 0 {
		ds += "=" + strconv.FormatUint(budget, 10)
	}
	g, err := openGPU(t, gpu.WithDevices(ds), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, ds, err)
	}
	defer g.Close()
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	st := testInstance(t, m, 64, WithKVF16(false), WithDevices(spec), WithPageCache(pc))
	defer st.Close()
	if err := st.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if st.devCount() != m.Cfg.NLayer || !st.HeadOnDevice() {
		return cardRun{}, false
	}
	var r cardRun
	lg, err := st.Prefill(m.Vocab.Encode("The capital of France is a city that", true))
	if err != nil {
		t.Fatal(err)
	}
	var paged uint64
	var ins0 int
	for i := 0; i < ntok; i++ {
		if i == warm {
			paged, ins0 = m.Container.PagedBytes(), g.Stats().PageIns
		}
		r.logits = append(r.logits, append([]float32(nil), lg...))
		if lg, err = st.Forward(Greedy(lg)); err != nil {
			t.Fatal(err)
		}
	}
	r.pagedAfterWarm = m.Container.PagedBytes() - paged
	r.pageIns = g.Stats().PageIns - ins0
	r.viewChunks, r.viewPages = st.fr.ChunksIn(), st.fr.RetainedPages()
	r.hits, r.cacheHeld = pc.Stats().Counts.Hits, pc.Held()
	return r, true
}

// cardPagingBudget is a budget on spec under which the card holds every
// block and the head and pages its blocks every token, the CPU unlisted:
// TestBlocksPageOnTheListedCard's search, two fifths of the blocks cut from
// what the card charges, then bisected between a budget that refuses the
// projection and one that holds every block.
func cardPagingBudget(t *testing.T, path, spec string) uint64 {
	t.Helper()
	probe, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	var blocks uint64
	nl := probe.Cfg.NLayer
	for li := 0; li < nl; li++ {
		n, _ := probe.BlockBytes(li)
		blocks += n
	}
	probe.Close()
	charged := func(budget uint64) (placed bool, ins int, used uint64) {
		ds := spec
		if budget > 0 {
			ds += "=" + strconv.FormatUint(budget, 10)
		}
		g, err := openGPU(t, gpu.WithDevices(ds), gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil || g == nil {
			noDevice(t, ds, err)
		}
		defer g.Close()
		m, err := model.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		st := testInstance(t, m, 64, WithKVF16(false), WithDevices(spec), WithPageCache(NewPageCache(sched.Mem{})))
		defer st.Close()
		if err := st.SetDevice(g); err != nil || st.devCount() != nl || !st.HeadOnDevice() {
			return false, 0, 0
		}
		used = g.Budgets()[0].Used
		ps := g.Stats()
		lg, err := st.Prefill(m.Vocab.Encode("The capital of France is a city that", true))
		if err != nil {
			t.Fatal(err)
		}
		for range 4 {
			if lg, err = st.Forward(Greedy(lg)); err != nil {
				t.Fatal(err)
			}
		}
		rs := g.Stats()
		if rs.PageOuts == ps.PageOuts {
			return true, 0, used
		}
		return true, rs.PageIns - ps.PageIns, used
	}
	_, _, hi := charged(0)
	lo := uint64(0)
	for used := hi; lo == 0; {
		if used <= blocks*2/5 {
			t.Fatalf("the card charges %d bytes for a model whose blocks are %d", used, blocks)
		}
		b := used - blocks*2/5
		switch placed, ins, u := charged(b); {
		case placed && ins > nl:
			return b
		case !placed:
			lo = b
		default:
			hi, used = b, u
		}
	}
	for i := 0; i < 24 && hi-lo > 1; i++ {
		b := lo + (hi-lo)/2
		switch placed, ins, _ := charged(b); {
		case placed && ins > nl:
			t.Logf("budget %d pages the blocks", b)
			return b
		case !placed:
			lo = b
		default:
			hi = b
		}
	}
	t.Fatalf("no budget between %d (the projection refused) and %d (every block resident) pages the blocks", lo, hi)
	return 0
}

// TestACardRefillsFromTheHost: a card whose budget is below the model's
// blocks pages them in every token; with the page cache, every page it
// takes back comes out of host memory after the first pass, so the file is
// read for nothing past the warm-up, the CPU device -- not listed -- reads
// and retains nothing, and the logits are the bits the cacheless run gives.
//
// VIOLATION SIGNATURE. Without the cache (size 0, the pager as it was) the
// card reads its blocks from the file every token: that arm runs beside
// and must read, or the gate cannot tell the two apart.
func TestACardRefillsFromTheHost(t *testing.T) {
	path := cacheModel(t)
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) {
			budget := cardPagingBudget(t, path, spec)
			const ntok, warm = 10, 3
			off, ok := runOnPagedCard(t, path, spec, budget, NewPageCache(sched.Mem{}), ntok, warm)
			if !ok {
				t.Fatal("the cacheless arm did not place every block")
			}
			on, ok := runOnPagedCard(t, path, spec, budget, NewPageCache(sched.Auto()), ntok, warm)
			if !ok {
				t.Fatal("the cached arm did not place every block")
			}
			t.Logf("after warm-up: cacheless %d page-in(s), %d bytes read; cached %d page-in(s), %d bytes read, %d hit(s), %d bytes held",
				off.pageIns, off.pagedAfterWarm, on.pageIns, on.pagedAfterWarm, on.hits, on.cacheHeld)
			switch {
			case off.pageIns == 0 || on.pageIns == 0:
				t.Fatalf("the card did not page (%d and %d page-ins): this proved nothing", off.pageIns, on.pageIns)
			case off.pagedAfterWarm == 0:
				t.Fatal("the cacheless arm read nothing after warm-up: the gate cannot tell the cache from none")
			case on.pagedAfterWarm != 0:
				t.Fatalf("with the cache the card read %d bytes from the file after warm-up", on.pagedAfterWarm)
			case on.hits == 0:
				t.Fatal("the cache served no page")
			case on.viewChunks != 0 || on.viewPages != 0:
				t.Fatalf("the CPU is not listed and its view read %d chunk(s) and retains %d page(s)", on.viewChunks, on.viewPages)
			}
			for s := range off.logits {
				for i := range off.logits[s] {
					if math.Float32bits(on.logits[s][i]) != math.Float32bits(off.logits[s][i]) {
						t.Fatalf("step %d logit %d: %v with the cache, %v without", s, i, on.logits[s][i], off.logits[s][i])
					}
				}
			}
		})
	}
}

// TestTheCacheIsNotADevice: with the CPU unlisted (WithCPU(false)'s
// placement), the cache still keeps the pages a card gives back, and the
// CPU device's view reads and retains nothing: the cache is the process's,
// not the CPU's.
//
// VIOLATION SIGNATURE. A cache owned by the CPU device holds nothing where
// the CPU is not listed, and the card reads the file every token.
func TestTheCacheIsNotADevice(t *testing.T) {
	path := cacheModel(t)
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) {
			budget := cardPagingBudget(t, path, spec)
			r, ok := runOnPagedCard(t, path, spec, budget, NewPageCache(sched.Auto()), 8, 3)
			if !ok {
				t.Fatal("not every block placed")
			}
			if r.cacheHeld == 0 || r.hits == 0 || r.pagedAfterWarm != 0 {
				t.Fatalf("the CPU unlisted: the cache holds %d bytes, served %d hit(s), the file read %d bytes after warm-up",
					r.cacheHeld, r.hits, r.pagedAfterWarm)
			}
			if r.viewChunks != 0 || r.viewPages != 0 {
				t.Fatalf("the CPU unlisted, its view read %d chunk(s) and retains %d page(s)", r.viewChunks, r.viewPages)
			}
		})
	}
}

// TestEachPageIsReadOnce: with room in the cache, a CPU instance paging
// under a budget below its pages, a relocation of its blocks to a card and
// back, and a second instance of the model read every page from the file
// at most once.
//
// VIOLATION SIGNATURE. At size 0 (or a cache that keeps block pages only on
// some event) the thrash and the round trip read pages again: that arm
// runs beside and must.
func TestEachPageIsReadOnce(t *testing.T) {
	path := cacheModel(t)
	run := func(size sched.Mem) int64 {
		m, err := model.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		pc := NewPageCache(size)
		defer pc.Close()
		st := testInstance(t, m, 64, WithPageCache(pc), WithPageBudget(sched.Bytes(3*m.PageSize())))
		lg, err := st.Prefill(m.Vocab.Encode("The capital of France is", true))
		if err != nil {
			t.Fatal(err)
		}
		for range 3 {
			if lg, err = st.Forward(Greedy(lg)); err != nil {
				t.Fatal(err)
			}
		}
		if in, _ := st.fr.Faults(); in < int64(2*m.Cfg.NLayer) {
			t.Fatalf("%d page-in(s) over four steps under a three-page budget: the instance did not page", in)
		}
		if g, err := openGPU(t, gpu.WithDeviceTune(gpu.TuneOff)); err == nil && g != nil {
			defer g.Close()
			if err := st.SetDevice(g); err == nil {
				name := st.WhereIs(0)
				if _, err := st.MoveBlocks(0, m.Cfg.NLayer/2, "cpu"); err != nil {
					t.Fatal(err)
				}
				if _, err := st.MoveBlocks(0, m.Cfg.NLayer/2, name); err != nil {
					t.Fatal(err)
				}
				if lg, err = st.Forward(Greedy(lg)); err != nil {
					t.Fatal(err)
				}
			}
		}
		two := testInstance(t, m, 64, WithPageCache(pc))
		if _, err := two.Prefill(m.Vocab.Encode("Paris", true)); err != nil {
			t.Fatal(err)
		}
		two.Close()
		st.Close()
		return m.Container.ReadAgainBytes()
	}
	if again := run(sched.Mem{}); again == 0 {
		t.Fatal("without the cache nothing was read twice: the gate cannot tell the cache from none")
	}
	if again := run(sched.Auto()); again != 0 {
		t.Fatalf("with room in the cache, %d bytes were read from the file a second time", again)
	}
}

// TestCacheYieldsBeforeTheQuota: under the host's floor the cache gives its
// bytes back before any instance's quota moves, and an instance's page-in
// past the host's ceiling takes the cache's pages first.
//
// VIOLATION SIGNATURE. A floor that squeezes the quota while the cache
// holds bytes moves the quota first; a page-in that does not yield leaves
// the cache above its effective size.
func TestCacheYieldsBeforeTheQuota(t *testing.T) {
	path := cacheModel(t)
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	pc := NewPageCache(sched.Auto())
	defer pc.Close()
	pc.ceiling = func(uint64) uint64 { return 1 << 40 }
	// The instance pages under a small budget, so the cache fills with what
	// it evicts.
	var free uint64 = 1 << 40
	read := func() (uint64, uint64) { return free, 1 << 41 }
	st := testInstance(t, m, 64, WithPageCache(pc), WithPageBudget(sched.Bytes(3*m.PageSize())),
		WithKeepFree(sched.Bytes(1<<30)), withHostFree(read), WithKeepFreeEvery(1<<62))
	lg, err := st.Prefill(m.Vocab.Encode("The capital of France is", true))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.Forward(Greedy(lg)); err != nil {
		t.Fatal(err)
	}
	held := pc.Held()
	if held == 0 {
		t.Fatal("the cache holds nothing after a paging instance's evictions: this proves nothing")
	}
	quota := st.pageQuota.Load()
	// The host drops just below its floor: the shortfall and keepBand,
	// less than the cache holds, come off the cache alone.
	if held <= keepBand+1 {
		t.Fatalf("the cache holds %d bytes, no more than the %d a floor's shortfall takes: this proves nothing", held, keepBand+1)
	}
	free = 1<<30 - 1
	st.keepPageFloor(st.pageKeep)
	if q := st.pageQuota.Load(); q != quota {
		t.Fatalf("the floor moved the quota %d -> %d while the cache held %d bytes", quota, q, held)
	}
	if after := pc.Held(); after >= held {
		t.Fatalf("the floor took nothing off the cache: %d bytes held, %d before", after, held)
	}
	// Past what the cache holds, the quota gives way too.
	free = 1 << 20
	st.keepPageFloor(st.pageKeep)
	if pc.Held() != 0 {
		t.Fatalf("a shortfall past the cache's bytes left it %d", pc.Held())
	}

	// A page-in past the ceiling takes the cache's pages first.
	free = 1 << 40
	st.keepPageFloor(st.pageKeep)
	pc.relax(1 << 62)
	pc.SetSize(sched.Auto())
	if lg, err = st.Forward(Greedy(lg)); err != nil {
		t.Fatal(err)
	}
	held = pc.Held()
	inst := pc.Stats().Pools[0].Instances
	if held == 0 {
		t.Fatal("the cache refilled nothing")
	}
	pc.ceiling = func(uint64) uint64 { return inst + held }
	pc.update()
	st.SetPageBudget(0)
	if lg, err = st.Forward(Greedy(lg)); err != nil {
		t.Fatal(err)
	}
	ps := pc.Stats().Pools[0]
	if ps.Held > ps.Effective {
		t.Fatalf("an instance paged in past the ceiling and the cache holds %d bytes against an effective %d", ps.Held, ps.Effective)
	}
	if ps.Held >= held {
		t.Fatalf("the instance's page-ins took nothing from the cache: %d bytes held, %d before", ps.Held, held)
	}
}

// TestCacheSpansModels: one cache under two models keeps its exclusive
// bytes within its size, and keeps the pages of the model that runs over
// those of one that idles.
//
// VIOLATION SIGNATURE. A cache per model holds both models' pages past the
// one size.
func TestCacheSpansModels(t *testing.T) {
	path := cacheModel(t)
	open := func(pc *PageCache) (*model.Model, *Instance) {
		m, err := model.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { m.Close() })
		return m, testInstance(t, m, 64, WithPageCache(pc), WithPageBudget(sched.Bytes(2*m.PageSize())))
	}
	probe, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	half := uint64(probe.Cfg.NLayer/2) * probe.PageSize()
	probe.Close()
	pc := NewPageCache(sched.Bytes(half))
	defer pc.Close()
	pc.ceiling = func(uint64) uint64 { return 1 << 40 }
	pc.update()
	ma, a := open(pc)
	mb, b := open(pc)
	step := func(st *Instance, m *model.Model, n int) {
		lg, err := st.Prefill(m.Vocab.Encode("The capital of France is", true))
		if err != nil {
			t.Fatal(err)
		}
		for range n {
			if lg, err = st.Forward(Greedy(lg)); err != nil {
				t.Fatal(err)
			}
		}
	}
	step(b, mb, 1)
	step(a, ma, 24)
	step(b, mb, 1)
	pc.jc.Settle()
	if h := pc.Held(); h > half {
		t.Fatalf("two models' pages hold %d bytes in a %d-byte cache", h, half)
	}
	ha, hb := a.fr.CacheHeld(), b.fr.CacheHeld()
	if ha <= hb {
		t.Fatalf("the model that ran 24 steps holds %d bytes of the cache, the idle one %d", ha, hb)
	}
	t.Logf("a %d bytes, b %d bytes of a %d-byte cache", ha, hb, half)
}

// TestCacheGivesEveryByteBack: SetSize(0) leaves the cache holding nothing
// and the model's frames mapping only what its instance retains and the
// dense region; the model's Close returns every byte.
//
// VIOLATION SIGNATURE. A core left in the cache maps its pages after the
// model closed.
func TestCacheGivesEveryByteBack(t *testing.T) {
	path := cacheModel(t)
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	pc := NewPageCache(sched.Auto())
	defer pc.Close()
	st := testInstance(t, m, 64, WithPageCache(pc), WithPageBudget(sched.Bytes(3*m.PageSize())))
	lg, err := st.Prefill(m.Vocab.Encode("The capital of France is", true))
	if err != nil {
		t.Fatal(err)
	}
	if _, err = st.Forward(Greedy(lg)); err != nil {
		t.Fatal(err)
	}
	cv := st.fr.CacheView()
	if pc.Held() == 0 {
		t.Fatal("the cache holds nothing: this proves nothing")
	}
	pc.SetSize(sched.Mem{})
	cv.TrimFree()
	if h := pc.Held(); h != 0 {
		t.Fatalf("SetSize(0) left %d bytes in the cache", h)
	}
	if mb, want := cv.MappedBytes(), st.fr.Held()+m.Container.H.DenseLen; mb > want+1<<16 {
		t.Fatalf("SetSize(0): %d bytes mapped, the instance retains %d and the dense region is %d", mb, st.fr.Held(), m.Container.H.DenseLen)
	}
	pc.SetSize(sched.Auto())
	if lg, err = st.Forward(Greedy(lg)); err != nil {
		t.Fatal(err)
	}
	st.Close()
	if pc.Held() == 0 {
		t.Fatal("the closed instance's pages did not stay in the cache")
	}
	m.Close()
	if mb := cv.MappedBytes(); mb != 0 || pc.Held() != 0 || pc.jc.Cores() != 0 {
		t.Fatalf("the model closed and %d bytes are mapped, %d held, %d file(s) in the cache", mb, pc.Held(), pc.jc.Cores())
	}
}

// TestHotEvictedPagesComeBack: an instance paging under a budget below its
// blocks evicts every page each token; the cache keeps them, so after the
// first pass every page-in is a hit and the file is not read, the logits
// the bits of the cacheless run.
//
// VIOLATION SIGNATURE. A cache that admits only on a device's copy, or that
// drops a page its instance evicted, reads the file every token: the
// cacheless arm runs beside and must.
func TestHotEvictedPagesComeBack(t *testing.T) {
	path := cacheModel(t)
	run := func(size sched.Mem) (logits [][]float32, read uint64, hits, ins int64) {
		m, err := model.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		pc := NewPageCache(size)
		defer pc.Close()
		st := testInstance(t, m, 64, WithPageCache(pc), WithPageBudget(sched.Bytes(3*m.PageSize())))
		defer st.Close()
		lg, err := st.Prefill(m.Vocab.Encode("The capital of France is", true))
		if err != nil {
			t.Fatal(err)
		}
		if lg, err = st.Forward(Greedy(lg)); err != nil {
			t.Fatal(err)
		}
		read0 := m.Container.PagedBytes()
		in0, _ := st.fr.Faults()
		for range 4 {
			logits = append(logits, append([]float32(nil), lg...))
			if lg, err = st.Forward(Greedy(lg)); err != nil {
				t.Fatal(err)
			}
		}
		in, _ := st.fr.Faults()
		return logits, m.Container.PagedBytes() - read0, pc.Stats().Counts.Hits, in - in0
	}
	off, offRead, _, offIns := run(sched.Mem{})
	on, onRead, hits, onIns := run(sched.Auto())
	t.Logf("cacheless: %d page-in(s), %d bytes read; cached: %d page-in(s), %d bytes read, %d hit(s)", offIns, offRead, onIns, onRead, hits)
	switch {
	case offIns == 0 || onIns == 0:
		t.Fatalf("the instance did not page (%d and %d page-ins): this proved nothing", offIns, onIns)
	case offRead == 0:
		t.Fatal("the cacheless arm read nothing: the gate cannot tell the cache from none")
	case onRead != 0:
		t.Fatalf("with the cache, the evicted pages were read from the file again: %d bytes", onRead)
	case hits < onIns:
		t.Fatalf("%d page-in(s) and %d hit(s): a page-in did not come from the cache", onIns, hits)
	}
	for s := range off {
		for i := range off[s] {
			if math.Float32bits(on[s][i]) != math.Float32bits(off[s][i]) {
				t.Fatalf("step %d logit %d: %v with the cache, %v without", s, i, on[s][i], off[s][i])
			}
		}
	}
}

// TestCacheLocksItsMemory: on a card that imports host memory (CUDA), a
// mixture streaming its experts from the host, the expert pages the cache
// keeps stay page-locked for the card, so a miss it serves is one transfer;
// the tier's close gives every registration back.
//
// VIOLATION SIGNATURE. Pages leaving the instance for the cache unlocked
// (the lock tied to the instance's view): the cache holds expert pages and
// none is locked.
func TestCacheLocksItsMemory(t *testing.T) {
	path := jlmOf(t, testmodels.Path(mixedSpaceModel))
	spec := testdevices.One("cuda:0")
	if !strings.HasPrefix(spec, "cuda") {
		t.Skipf("%s imports no host memory: this gate is CUDA's", spec)
	}
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	f := m.Container
	nb := int(f.H.NBlocks) + int(f.H.NRunBlocks)
	var experts uint64
	for p := nb; p < f.NPages(); p++ {
		_, n := f.PageBounds(p)
		experts += n
	}
	pc := NewPageCache(sched.Auto())
	defer pc.Close()
	g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), uploadMisses()}, streamedSpace(splitSlots(m))...)...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	s := testInstance(t, m, 96, WithKVF16(false), WithPageBudget(sched.Bytes(experts/4)), WithPageCache(pc))
	if err := s.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	mix := mixtureBlocks(m)
	if st := g.Stats(); s.GPULayers() != m.Cfg.NLayer || st.Streaming != mix {
		t.Fatalf("%d of %d blocks on %s, %d of %d mixture blocks streaming: the configuration under test was not selected (%s)",
			s.GPULayers(), m.Cfg.NLayer, spec, st.Streaming, mix, declinesOf(st))
	}
	settleWarm(g)
	ids := []int32{2, 7, 11, 19, 23, 31, 37, 43, 47, 53, 59, 61}
	lg, err := s.Prefill(ids)
	if err != nil {
		t.Fatal(err)
	}
	for range 16 {
		if lg, err = s.Forward(Greedy(lg)); err != nil {
			t.Fatal(err)
		}
	}
	s.fr.RunLocks()
	ps := pc.Stats().Pools[0]
	t.Logf("the cache holds %d bytes, %d locked; the card registered %d", ps.Held, ps.Locked, g.Stats().HostLocked)
	if ps.Held == 0 {
		t.Fatal("the cache holds nothing: the instance's budget held every page, this proved nothing")
	}
	if ps.Locked == 0 {
		t.Fatal("the cache holds expert pages and none is page-locked for the card")
	}
	s.Close()
	g.Close()
	if l := pc.Stats().Pools[0].Locked; l != 0 {
		t.Fatalf("the tier closed and %d bytes of the cache are still page-locked", l)
	}
}

// TestAPreloadedPageIsReadOnce: an instance opened through a new auto cache
// over a model that preloads (the server's open) reads every page from the
// file once, and the cache evicts nothing while it has room.
//
// VIOLATION SIGNATURE. A cache that learns its ceiling only once the
// instance has joined it holds nothing while the open reads: every page the
// preload read is evicted, and the instance's first token reads it again
// (on a card's upload, every page the card does not keep is read again each
// time a token needs it).
func TestAPreloadedPageIsReadOnce(t *testing.T) {
	path := cacheModel(t)
	m, err := model.Open(path, model.WithPreload(4))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	pc := NewPageCache(sched.Auto())
	defer pc.Close()
	st := testInstance(t, m, 64, WithPageCache(pc))
	if err := st.fr.WaitPreload(); err != nil {
		t.Fatal(err)
	}
	lg, err := st.Prefill(m.Vocab.Encode("The capital of France is", true))
	if err != nil {
		t.Fatal(err)
	}
	for range 3 {
		if lg, err = st.Forward(Greedy(lg)); err != nil {
			t.Fatal(err)
		}
	}
	c := pc.Stats().Counts
	again := m.Container.ReadAgainBytes()
	t.Logf("%d page read(s) of %d bytes, %d bytes read again; cache admitted %d, evicted %d",
		m.Container.PageReads(), m.Container.PagedBytes(), again, c.Admitted, c.Evicted)
	if m.Container.PageReads() < int64(m.Cfg.NLayer) {
		t.Fatalf("%d page read(s) for %d blocks: the model was not read through the frames", m.Container.PageReads(), m.Cfg.NLayer)
	}
	if again != 0 || c.Evicted != 0 {
		t.Fatalf("with room in the cache, %d bytes were read a second time and %d page(s) evicted", again, c.Evicted)
	}
}
