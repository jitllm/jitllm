package bench

import (
	"os"
	"strconv"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/offheap"
	"github.com/jitllm/jitllm/internal/oracle"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// The host page cache's rows (engine.PageCache), each in one process: its
// arms are the cache's settings, applied to the one cache between rounds
// (PageCache.SetSize, SetReadAhead, SetHalfLife), alternated ABBA round by
// round, each round's tokens timed after two warm-up tokens per model at the
// arm's setting, each model's history reset and its prompt prefilled first
// so the cards' history stays one round's. It reports, per arm, the demanded file bytes a token -- the
// models' file reads less what the cache read ahead -- and the median of the
// per-round tok/s ratios with its IQR (RULE 2). It is a measurement and not
// a gate: it runs only when JITLLM_PC_MODELS names its models.
//
//	JITLLM_PC_MODELS   containers, comma separated: one instance each, the
//	                   requests alternating between them
//	JITLLM_PC_DEVICES  the instance's devices (cuda:0); every model's tier
//	                   on one card registry
//	JITLLM_PC_VRAM     the card's budget (5G), empty for what it has free
//	JITLLM_PC_HOST     each instance's page budget (16G), empty for its share
//	JITLLM_PC_ARMS     two arms: off, auto, auto+ra (read ahead), auto@30s
//	                   (a half-life); off,auto by default, auto,auto the A/A
//	JITLLM_PC_ROUNDS   rounds (20), JITLLM_PC_TOKENS timed tokens a model a
//	                   round (16)
//	JITLLM_PC_COLD     1: each arm's round starts from an empty cache (size 0,
//	                   then the arm's), so reading ahead on growth has
//	                   something to read
//	JITLLM_PC_FEED     spread: each token's id drawn from a sequence over
//	                   the vocabulary, a fresh one each arm's round so
//	                   neither arm finds the other's selections on the card,
//	                   and a mixture's selections spread over its experts;
//	                   empty for the greedy id
func TestPageCacheRow(t *testing.T) {
	list := os.Getenv("JITLLM_PC_MODELS")
	if list == "" {
		t.Skip("JITLLM_PC_MODELS names no model: this row measured nothing")
	}
	paths := strings.Split(list, ",")
	devs := strings.Split(cmpOr(os.Getenv("JITLLM_PC_DEVICES"), "cuda:0"), ",")
	arms := strings.Split(cmpOr(os.Getenv("JITLLM_PC_ARMS"), "off,auto"), ",")
	if len(arms) != 2 {
		t.Fatalf("JITLLM_PC_ARMS=%q: want two arms", os.Getenv("JITLLM_PC_ARMS"))
	}
	rounds, _ := strconv.Atoi(cmpOr(os.Getenv("JITLLM_PC_ROUNDS"), "20"))
	ntok, _ := strconv.Atoi(cmpOr(os.Getenv("JITLLM_PC_TOKENS"), "16"))
	cold := os.Getenv("JITLLM_PC_COLD") == "1"
	spread := os.Getenv("JITLLM_PC_FEED") == "spread"
	const warm = 2

	pc := engine.NewPageCache(sched.Auto())
	defer pc.Close()
	// A read ahead with no residency hook reads the hottest pages held
	// nowhere in HOST memory, which includes every page the cards hold --
	// the hottest pages there are. Pricing read ahead that way prices a
	// different lever, and a wrong guard and a missing one are the same
	// number (RULE 10, RULE 11d).
	readsAhead := false
	for _, a := range arms {
		readsAhead = readsAhead || strings.Contains(a, "+ra")
	}
	if readsAhead && !pc.Cache().HasElsewhere() {
		t.Fatal("the page cache has no residency hook (jlm.PageCache.SetElsewhere): a read-ahead arm would read the pages the cards hold, so this row would price a read ahead this engine does not have")
	}
	reg := gpu.NewPoolRegistry()
	var gopts []gpu.Option
	spec := strings.Join(devs, ",")
	if v := os.Getenv("JITLLM_PC_VRAM"); v != "" {
		var b []string
		for _, d := range devs {
			if d != "cpu" {
				d += "=" + v
			}
			b = append(b, d)
		}
		spec = strings.Join(b, ",")
	}
	gopts = append(gopts, gpu.WithAdmit(testdevices.Admit()), gpu.WithDevices(spec), gpu.WithPoolRegistry(reg))
	g, err := gpu.OpenWith(gopts...)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()

	type run struct {
		m      *model.Model
		in     *engine.Instance
		lg     []float32
		prompt []int32
	}
	var runs []*run
	onCard := 0
	for i, p := range paths {
		m, err := model.Open(p)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		opts := []engine.Option{engine.WithDevices(devs...), engine.WithPageCache(pc)}
		if v := os.Getenv("JITLLM_PC_HOST"); v != "" {
			mem, err := gpu.ParseMem(v)
			if err != nil {
				t.Fatal(err)
			}
			opts = append(opts, engine.WithPageBudget(mem))
		}
		maxSeq := 64 + ntok + warm + 8
		in, err := engine.NewInstance(m, maxSeq, opts...)
		if err != nil {
			t.Fatal(err)
		}
		defer in.Close()
		var dev device.Layer = g
		if i > 0 {
			dev = g.ForModel(m.Id)
		}
		if err := in.SetDevice(dev); err != nil {
			t.Fatal(err)
		}
		prompt := m.Vocab.Encode("The history of the printing press began", true)
		t.Logf("%s: %d of %d blocks on the devices", p, in.GPULayers(), m.Cfg.NLayer)
		onCard += in.GPULayers()
		runs = append(runs, &run{m: m, in: in, prompt: prompt})
	}
	apply := func(arm string) {
		size, rest, _ := strings.Cut(arm, "@")
		ra := strings.HasSuffix(size, "+ra")
		size = strings.TrimSuffix(size, "+ra")
		hl := engine.DefaultHalfLife
		if rest != "" {
			d, err := time.ParseDuration(rest)
			if err != nil {
				t.Fatalf("arm %q: %v", arm, err)
			}
			hl = d
		}
		mem, err := engine.ParsePageCache(size)
		if err != nil {
			t.Fatalf("arm %q: %v", arm, err)
		}
		pc.SetHalfLife(hl)
		pc.SetReadAhead(ra)
		if cold {
			pc.SetSize(sched.Mem{})
		}
		pc.SetSize(mem)
	}
	read := func() (paged uint64, ahead int64) {
		for _, r := range runs {
			paged += r.m.Container.PagedBytes()
		}
		return paged, pc.Stats().Counts.ReadAheadBytes
	}
	var seed uint64
	step := func(n int) {
		for _, r := range runs {
			for range n {
				id := oracle.Argmax(r.lg)
				if spread {
					seed = seed*6364136223846793005 + 1442695040888963407
					id = int32((seed >> 33) % uint64(r.m.Cfg.NVocab))
				}
				if r.lg, err = r.in.Forward(id); err != nil {
					t.Fatal(err)
				}
			}
		}
	}
	type armRow struct {
		secs  []float64
		bytes []uint64
	}
	rows := [2]armRow{}
	var ratios []float64
	for r := 0; r < rounds; r++ {
		order := [2]int{0, 1}
		if r%2 == 1 {
			order = [2]int{1, 0}
		}
		var rate [2]float64
		for _, a := range order {
			apply(arms[a])
			seed = uint64(2*r + a)
			for _, r := range runs {
				r.in.Reset()
				if r.lg, err = r.in.Prefill(r.prompt); err != nil {
					t.Fatal(err)
				}
			}
			step(warm)
			p0, ra0 := read()
			t0 := time.Now()
			step(ntok)
			dt := time.Since(t0).Seconds()
			p1, ra1 := read()
			demanded := (p1 - p0) - uint64(ra1-ra0)
			rows[a].secs = append(rows[a].secs, dt)
			rows[a].bytes = append(rows[a].bytes, demanded)
			rate[a] = float64(ntok*len(runs)) / dt
		}
		ratios = append(ratios, rate[1]/rate[0])
	}
	tok := float64(ntok * len(runs))
	for a := range arms {
		var s float64
		var b uint64
		for i := range rows[a].secs {
			s += rows[a].secs[i]
			b += rows[a].bytes[i]
		}
		n := float64(len(rows[a].secs))
		t.Logf("arm %-10s %.2f tok/s, %.1f MiB demanded from the files a token", arms[a], tok*n/s, float64(b)/(tok*n)/(1<<20))
	}
	med, q1, q3 := ratioMedian(ratios)
	gate := "PASS"
	if (q3-q1)/med > 0.10 {
		gate = "REJECTED (IQR/median > 0.10)"
	}
	t.Logf("%s / %s tok/s: median %.4f, IQR %.4f-%.4f (IQR/median %.4f) over %d rounds of %d tokens x %d model(s): %s",
		arms[1], arms[0], med, q1, q3, (q3-q1)/med, rounds, ntok, len(runs), gate)
	st := pc.Stats()
	t.Logf("%s", st)
	// The guard is asserted by its count, not by the hook being installed:
	// "it made no difference" and "it never ran" are the same number
	// without one (RULE 10).
	if readsAhead {
		switch c := st.Counts; {
		case c.ReadAhead == 0 && c.ReadAheadElsewhere == 0:
			t.Errorf("a read-ahead arm read no page ahead and passed none over: this row measured no read ahead at all (JITLLM_PC_COLD=1 gives a round's cache the room to read into)")
		case onCard > 0 && c.ReadAheadElsewhere == 0:
			t.Errorf("%d page(s) read ahead with %d block(s) on the cards and not one passed over as a device's: the residency guard never fired, so this row priced a read ahead that spends host memory on the pages the cards hold",
				c.ReadAhead, onCard)
		}
	}
	gs := g.Stats()
	t.Logf("card: %d page-in(s), %d page-out(s), %d slot(s)", gs.PageIns, gs.PageOuts, gs.Slots)
}

func cmpOr(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

// TestHostImportCost is the time a backend takes to register host memory it
// can import (cuMemHostRegister on CUDA, a host-pointer import on Vulkan)
// and to release it, per GiB, in pages of 64 MiB: what page-locking the
// cache's memory costs when a page comes in and when it goes.
func TestHostImportCost(t *testing.T) {
	const page, total = 64 << 20, 1 << 30
	mem, mapped, err := offheap.MapOffHeap(total)
	if err != nil || !mapped {
		t.Skipf("no anonymous mapping here: %v", err)
	}
	defer offheap.UnmapOffHeap(mem)
	for i := 0; i < total; i += 4096 {
		mem[i] = 1
	}
	measured := 0
	for _, d := range backend.OpenWith(backend.Opts{Admit: testdevices.Admit()}) {
		defer d.Close()
		imp, ok := d.(backend.HostImport)
		if !ok || imp.ImportAlign() <= 0 || page%imp.ImportAlign() != 0 {
			continue
		}
		measured++
		t.Run(d.API()+"/"+d.Name(), func(t *testing.T) {
			var reg, rel []float64
			for range 5 {
				bufs := make([]backend.Buf, 0, total/page)
				t0 := time.Now()
				for off := 0; off < total; off += page {
					b, err := imp.Import(unsafe.Pointer(&mem[off]), page)
					if err != nil {
						t.Fatal(err)
					}
					bufs = append(bufs, b)
				}
				t1 := time.Now()
				for _, b := range bufs {
					b.Free()
				}
				reg, rel = append(reg, t1.Sub(t0).Seconds()), append(rel, time.Since(t1).Seconds())
			}
			r, _, _ := ratioMedian(reg)
			u, _, _ := ratioMedian(rel)
			t.Logf("register %.1f ms/GiB, unregister %.1f ms/GiB (median of 5, 64 MiB pages)", r*1e3, u*1e3)
		})
	}
	if measured == 0 {
		t.Skip("no admitted device imports host memory: this measured nothing")
	}
}
