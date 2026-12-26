package engine

import (
	"math"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestStreamedExpertsComeFromTheHost: a card streaming a mixture's experts
// through a page space too small for them reads each expert page from the
// host's frames, which keep what the card streams while their budget has
// room (jlm.Frames.SetSource): a miss is a copy from host memory, never a
// read of the file, and the host holds each expert page once -- for the
// card and for the misses the host runs itself (hostMisses) alike.
// synth-hf-ergo and the mixed-format Qwen3 mixture, every block on the
// card, a space of one selection a block, the misses priced to the host and
// to the card in turn, under two page budgets:
//
//   - holds: every page with room to spare. Once the warm read behind
//     placement has settled and a prompt and sixteen tokens have run, eight
//     more tokens read no expert page from the file: the card's frames read
//     nothing (ChunksIn), and the host holds every expert page, none of them
//     also in the card's frames. What the file serves them is a block's
//     first miss run on the host, which reads the chunks of the block's own
//     page the host's share needs (the host let the page go when the card
//     took the block): a read with no such page newly in the host fails.
//     The card sends each miss from the host's frame it lies in: on a card
//     that page-locks host memory (CUDA) the frames are registered with it
//     (hostlock.go) and the measured tokens copy no byte on the host
//     (Stats.StreamStaged); the same arm with the host's frames left
//     pageable (StreamPageableFrames) must copy some, or the counter counts
//     nothing.
//   - part: half the expert pages. The pages the host has no room for are
//     read from the file, and the answer is the same: each token's logits
//     bit-equal to the holds arm's, and within the card's band of the CPU's
//     with the same greedy ids. On CUDA a page read in for a miss is locked
//     before it is sent, so these tokens copy no byte on the host either.
//
// With the misses priced to the card, the measured tokens allocate nothing
// (the principle: a warm token makes no heap allocation), the part arm's
// among them: their page-ins read the file (jlm.Frames.ReadPages) and, on
// CUDA, register each page with the card on its way there
// (backend.HostImport), and neither allocates. The other arms log their
// count: a split's first run of a block on the host binds its form
// (cpudev.Bindings) and grows its scratch, and the pageable control stages
// through page-locked halves packed on goroutines of their own.
//
// VIOLATION SIGNATURE. The card's frames reading the file themselves and
// holding the streamed banks (main before this gate): with the misses run
// on the host, the host's budget left after the card's banks cannot hold
// the pages the host reads, so the measured tokens read the file, and the
// pages the host read are held twice. The card copying each miss out of
// the host's pageable frames into page-locked staging before sending it
// (this branch before the host's frames were registered): the measured
// tokens copy every miss. A page read in for a miss left to the locker's
// goroutine, which the fill races (this branch before Locked took it): the
// part arm copies a third of what the pageable arm does. A registration that
// allocates its buffer and the call into the card (this branch's Import
// before cudaImport), or a cold selection read on a goroutine per page
// (readExperts before ReadPages): the part arm's tokens allocate.
func TestStreamedExpertsComeFromTheHost(t *testing.T) {
	for _, name := range oneSpaceModels() {
		t.Run(name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(name))
			for _, spec := range testdevices.Specs("cuda:0") {
				t.Run(spec, func(t *testing.T) { hostExperts(t, path, spec, name == mixedSpaceModel) })
			}
		})
	}
}

// real says the fixture is a real checkpoint, whose teacher-forced tokens
// can tie within the card's band of the CPU: there the card is held to the
// band and not the id.
func hostExperts(t *testing.T, path, spec string, real bool) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	f := m.Container
	nb := int(f.H.NBlocks) + int(f.H.NRunBlocks)
	var total, experts uint64
	for p := range f.NPages() {
		_, n := f.PageBounds(p)
		total += n
		if p >= nb {
			experts += n
		}
	}
	if experts == 0 {
		t.Fatal("the fixture has no expert pages: nothing streams through the host")
	}
	prompt := []int32{2, 7, 11, 19, 23, 31, 37, 43, 47, 53, 59, 61}
	warm := []int32{1, 5, 9, 13, 17, 21, 25, 29, 4, 6, 10, 12, 15, 16, 18, 20}
	meas := []int32{3, 8, 14, 22, 27, 33, 40, 45}
	ids := append(append([]int32(nil), warm...), meas...)
	maxSeq := len(prompt) + len(ids) + 8
	cpu := func() costLogits {
		s := testInstance(t, m, maxSeq, WithKVF16(false))
		defer s.Close()
		return costRun(t, s, prompt, ids, nil)
	}()
	// The part arms run at both of the page cache's ends: at size 0 the
	// pager re-reads what the budget let go, and at auto the cache keeps it.
	type budget struct {
		name     string
		bytes    uint64
		holds    bool
		pageable bool
		cache    sched.Mem
	}
	locks := strings.HasPrefix(spec, "cuda")
	for _, rate := range []struct {
		name string
		opt  gpu.Option
	}{{"host-cheaper", hostMisses()}, {"upload-cheaper", uploadMisses()}} {
		t.Run(rate.name, func(t *testing.T) {
			var holds costLogits
			// Each budget names the always-resident dense region beside the
			// pages it means to hold: the quota covers the region too, and a
			// region wider than a quarter of the pages would otherwise make
			// the "holds" arm one that does not hold them.
			dense := f.H.DenseLen
			bs := []budget{{"holds", dense + total + total/4, true, false, sched.Auto()},
				{"part", dense + experts/2, false, false, sched.Mem{}}, {"part, cached", dense + experts/2, false, false, sched.Auto()}}
			if locks && rate.name == "upload-cheaper" {
				bs = append(bs, budget{"holds, pageable", dense + total + total/4, true, true, sched.Auto()})
			}
			for _, b := range bs {
				t.Run(b.name, func(t *testing.T) {
					opts := []gpu.Option{rate.opt}
					if b.pageable {
						opts = append(opts, gpu.WithConfig(func(c *gpu.Config) { c.StreamPageableFrames = true }))
					}
					pc := NewPageCache(b.cache)
					defer pc.Close()
					got, staged, locked, pageReads := hostExpertsArm(t, m, spec, opts, pc, b.bytes, b.holds, rate.name == "upload-cheaper" && !b.pageable, maxSeq, prompt, warm, meas)
					cached := !b.holds && !b.cache.Zero()
					checkCardLogits(t, got, cpu, !real)
					switch {
					case b.pageable && staged == 0:
						t.Fatalf("the host's frames left pageable, the measured tokens copied nothing on the host: the staging counter counts nothing")
					case b.pageable:
						return
					case b.holds && staged != 0:
						t.Fatalf("with a budget that holds every page, the measured tokens copied %d bytes on the host before sending them: a miss is staged, not sent from its frame", staged)
					case locks && staged != 0:
						t.Fatalf("with half the experts held, the measured tokens copied %d bytes on the host before sending them: a page read in for a miss was not locked before its send", staged)
					case cached && pc.Stats().Counts.Evicted+pc.Stats().Counts.Refused != 0:
						// The file's earlier arms read every page already, so a
						// first read here counts as read again; what the cache
						// let go is what would be read twice.
						t.Fatalf("with room for every page, the page cache let pages go: %v", pc.Stats())
					case cached && pc.Stats().Counts.Hits == 0:
						t.Fatal("the part arm at auto took no page from the cache: the arm did not page through it")
					case !cached && locks && !b.holds && rate.name == "upload-cheaper" && pageReads == 0:
						t.Fatalf("with half the experts held, the measured tokens read no page: nothing was registered in the window the allocation count covers")
					case b.holds && locks && locked == 0:
						t.Fatalf("%s registered none of the host's frames: the misses were not sent from page-locked memory", spec)
					}
					if b.holds {
						holds = got
						return
					}
					if holds.pre == nil {
						t.Fatal("the holds arm did not run: nothing to hold the part arm to")
					}
					for p := range got.toks {
						for i := range got.toks[p] {
							if got.toks[p][i] != holds.toks[p][i] {
								t.Fatalf("token %d logit %d: %v with half the experts held, %v with every one", p, i, got.toks[p][i], holds.toks[p][i])
							}
						}
					}
				})
			}
		})
	}
}

// hostExpertsArm runs prompt, warm and meas teacher-forced on an instance of
// page budget bytes with every block on the card streaming its experts, and
// holds the arm to what its budget promises (TestStreamedExpertsComeFromTheHost).
func hostExpertsArm(t *testing.T, m *model.Model, spec string, opts []gpu.Option, pc *PageCache, bytes uint64, holds, allocFree bool, maxSeq int, prompt, warm, meas []int32) (r costLogits, staged, locked, pageReads int64) {
	t.Helper()
	g, err := openGPU(t, append(append([]gpu.Option{gpu.WithDevices(spec)}, opts...), streamedSpace(splitSlots(m))...)...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	s := testInstance(t, m, maxSeq, WithKVF16(false), WithPageBudget(sched.Bytes(bytes)), WithPageCache(pc))
	defer s.Close()
	if err := s.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	mix := mixtureBlocks(m)
	if st := g.Stats(); s.GPULayers() != m.Cfg.NLayer || st.Streaming != mix || st.SpaceBlocks != mix {
		t.Fatalf("%d of %d blocks on %s, %d of %d mixture blocks streaming, %d in the space: the configuration under test was not selected (%s)",
			s.GPULayers(), m.Cfg.NLayer, spec, st.Streaming, mix, st.SpaceBlocks, declinesOf(st))
	}
	settleWarm(g)
	f := m.Container
	r = costRun(t, s, prompt, warm, nil)
	card := g.FramesOf(spec, f)
	if card == nil {
		t.Fatalf("%s holds no frames over the model: its experts were never streamed", spec)
	}
	nb := int(f.H.NBlocks) + int(f.H.NRunBlocks)
	had := make([]bool, nb)
	for p := range had {
		had[p] = s.fr.Resident(p)
	}
	reads, paged, cardIn := f.Reads(), f.PagedBytes(), card.ChunksIn()
	staged0 := g.Stats().StreamStaged
	// The logits are kept in rows made before the window, so what it counts
	// is the engine's.
	rows := make([][]float32, len(meas))
	for i := range rows {
		rows[i] = make([]float32, m.Cfg.NVocab)
	}
	var ferr error
	w := countAllocs(func() {
		for i, id := range meas {
			l, err := s.Forward(id)
			if err != nil {
				ferr = err
				return
			}
			copy(rows[i], l)
		}
	})
	if ferr != nil {
		t.Fatal(ferr)
	}
	r.toks = append(r.toks, rows...)
	dReads, dPaged, dCard := f.Reads()-reads, f.PagedBytes()-paged, card.ChunksIn()-cardIn
	st := g.Stats()
	staged, locked = st.StreamStaged-staged0, st.HostLocked
	copied, handed := g.HostSourced()
	var touched int
	for p := range had {
		if !had[p] && s.fr.Resident(p) {
			touched++
		}
	}
	var host, twice int
	for p := nb; p < f.NPages(); p++ {
		h := s.fr.Resident(p)
		if h {
			host++
		}
		if h && card.Resident(p) {
			twice++
		}
	}
	t.Logf("%d misses, %d hits, %d on the host, %d gates filled; the measured tokens read the file %d time(s), %d bytes, %d chunk(s) of it into the card's frames, %d block page(s) the host had let go, and copied %d bytes on the host before sending; %d bytes copied from the host's frames, %d handed to them; %d of %d expert pages on the host, %d also in the card's frames, %d bytes of them page-locked",
		st.StreamCacheMisses, st.StreamCacheHits, st.MissHosted[0]+st.MissHosted[1], st.CardGates, dReads, dPaged, dCard, touched, staged, copied, handed, host, f.NPages()-nb, twice, locked)
	if st.StreamCacheMisses == 0 {
		t.Fatal("no miss: the space was never short of a page, so nothing streamed")
	}
	t.Logf("the measured tokens: %d engine allocation(s), %d unattributed, %d in the runtime's per-P caches",
		w.engine, max(w.unattributed, 0), w.caches)
	// A page read in for a miss is registered with the card on its way
	// there; that, and the page-in itself, allocate nothing.
	if allocFree && !raceEnabled && (w.engine != 0 || w.unattributed > 0) {
		t.Fatalf("the measured tokens (%d page read(s), %d bytes page-locked) allocate: %d object(s), of which\n%s"+
			"and %d the profile did not show", dReads, locked, w.engine+max(w.unattributed, 0), w.where, max(w.unattributed, 0))
	}
	if !holds {
		return r, staged, locked, dReads
	}
	switch {
	case dCard != 0:
		t.Fatalf("with a budget that holds every page, the card's frames read %d chunk(s) from the file in the measured tokens: a miss is a disk read", dCard)
	case dReads != 0 && touched == 0:
		t.Fatalf("with a budget that holds every page, the measured tokens read the file %d time(s), %d bytes, and no block page the host had let go", dReads, dPaged)
	case twice != 0:
		t.Fatalf("%d expert page(s) held by both the host's frames and the card's: the host holds the experts twice", twice)
	case host != f.NPages()-nb:
		t.Fatalf("%d of %d expert pages on the host with room for every one: the host did not keep what the card streams", host, f.NPages()-nb)
	}
	return r, staged, locked, dReads
}

// settleWarm waits for the warm read behind placement to stop reading.
func settleWarm(g *gpu.GPU) {
	last, still := -1, 0
	for range 300 {
		n := g.Stats().StreamWarmed
		if n == last {
			if still++; still == 5 {
				return
			}
		} else {
			last, still = n, 0
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// checkCardLogits holds a card's prompt and teacher-forced logits to the
// CPU's: within the card's band, and with ids the same greedy ids.
func checkCardLogits(t *testing.T, got, cpu costLogits, ids bool) {
	t.Helper()
	if gid, cid := Greedy(got.pre), Greedy(cpu.pre); ids && gid != cid {
		t.Fatalf("the prompt: the card's greedy id %d, the CPU's %d", gid, cid)
	}
	if e := logitNMSE(got.pre, cpu.pre); !(e <= cardBand) {
		t.Fatalf("the prompt: the card's logits %.3e NMSE from the CPU's (bound %.0e)", e, cardBand)
	}
	if len(got.toks) != len(cpu.toks) {
		t.Fatalf("%d tokens run, the CPU %d", len(got.toks), len(cpu.toks))
	}
	for p := range got.toks {
		if gid, cid := Greedy(got.toks[p]), Greedy(cpu.toks[p]); ids && gid != cid {
			t.Fatalf("token %d: the card's greedy id %d, the CPU's %d", p, gid, cid)
		}
		if e := logitNMSE(got.toks[p], cpu.toks[p]); !(e <= cardBand) {
			t.Fatalf("token %d: the card's logits %.3e NMSE from the CPU's (bound %.0e)", p, e, cardBand)
		}
	}
}

// TestPlacementReadsEachPageOnce: a model preloaded into the host's frames
// and placed on a card that streams its experts reads each page of its
// container from the file once. The card's frames copy every page the host
// holds -- a placed block's page at its offer, the streamed banks' pages at
// the warm read behind placement and at every miss -- rather than read it
// again (jlm.Frames.SetSource). The two fixtures of the one-space gates,
// every block on the card, the experts streamed through a space of one
// selection a block, the preload waited for before the placement; once the
// placement and the warm read behind it have settled, the file's paged
// bytes (jlm.File.PagedBytes, every frames' fills) are at most its pages'
// bytes, each rounded up to the fill chunk. A prompt and eight tokens then
// run, so the copies are read by a forward.
//
// VIOLATION SIGNATURE. The card's frames reading the file themselves (main
// before this gate): the offers read the placed blocks' pages a second time
// and the warm read every streamed bank a second time, well past the pages'
// bytes.
func TestPlacementReadsEachPageOnce(t *testing.T) {
	for _, name := range oneSpaceModels() {
		t.Run(name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(name))
			for _, spec := range testdevices.Specs("cuda:0") {
				t.Run(spec, func(t *testing.T) { placementReadsOnce(t, path, spec) })
			}
		})
	}
}

func placementReadsOnce(t *testing.T, path, spec string) {
	m, err := model.Open(path, model.WithPreload(4))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	f := m.Container
	var pages uint64
	cs := f.H.Chunk
	for p := range f.NPages() {
		_, n := f.PageBounds(p)
		pages += (n + cs - 1) / cs * cs
	}
	prompt := []int32{2, 7, 11, 19, 23, 31, 37, 43, 47, 53, 59, 61}
	ids := []int32{1, 5, 9, 13, 17, 21, 25, 29}
	s := testInstance(t, m, len(prompt)+len(ids)+8, WithKVF16(false))
	defer s.Close()
	if err := s.fr.WaitPreload(); err != nil {
		t.Fatal(err)
	}
	preloaded := f.PagedBytes()
	g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec)}, streamedSpace(splitSlots(m))...)...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	if err := s.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	mix := mixtureBlocks(m)
	if st := g.Stats(); s.GPULayers() != m.Cfg.NLayer || st.Streaming != mix {
		t.Fatalf("%d of %d blocks on %s, %d of %d mixture blocks streaming: the configuration under test was not selected (%s)",
			s.GPULayers(), m.Cfg.NLayer, spec, st.Streaming, mix, declinesOf(st))
	}
	settleWarm(g)
	read := f.PagedBytes()
	costRun(t, s, prompt, ids, nil)
	copied, _ := g.HostSourced()
	t.Logf("the pages are %d bytes; the preload read %d, and with the placement and the warm read the file was read for %d, with the tokens %d; the card copied %d from the host's frames",
		pages, preloaded, read, f.PagedBytes(), copied)
	switch {
	case preloaded < pages*9/10:
		t.Fatalf("the preload read %d of the pages' %d bytes: the host did not hold the model before the placement", preloaded, pages)
	case read > pages:
		t.Fatalf("the placement read the file for %d bytes, its pages are %d: the card read again what the host held", read, pages)
	}
}

// TestAWarmPromptReadsNoExpertPage: a card streaming a mixture's experts,
// the CPU unlisted (its staging's source is the page cache's view), its
// frames capped below the banks it streams (the instance's page budget, one
// expert page) so they keep their staging and not the banks, runs a prompt
// twice; with the cache's room for every page, the second run reads
// nothing from the file: each expert page the first run's misses read is
// in host memory, and the misses the second run takes copy it from there.
// synth-hf-ergo and the mixed-format Qwen3 mixture, every block on the
// card, a space of one selection a block, the misses sent to the card;
// the second run's logits are the first's, bit for bit, in both arms.
//
// VIOLATION SIGNATURE. Staging that hands host memory the ranges of an
// earlier read rather than the page it read (jlm.Frames.readPlanned before
// this gate) leaves the cache without the expert pages, and the second
// prompt reads every miss from the file again. The arm without a cache
// (size 0) must read the file the second time too, or the gate cannot tell
// the cache from none.
func TestAWarmPromptReadsNoExpertPage(t *testing.T) {
	prompt := []int32{2, 7, 11, 19, 23, 31, 37, 43, 47, 53, 59, 61}
	for _, name := range oneSpaceModels() {
		t.Run(name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(name))
			for _, spec := range testdevices.Specs("cuda:0") {
				t.Run(spec, func(t *testing.T) {
					var ref []float32
					for _, arm := range []struct {
						name  string
						cache sched.Mem
					}{{"cache", sched.Auto()}, {"no cache", sched.Mem{}}} {
						t.Run(arm.name, func(t *testing.T) {
							first, second, paged := warmPromptArm(t, path, spec, arm.cache, prompt)
							t.Logf("the second prompt read %d bytes from the file", paged)
							switch keeps := !arm.cache.Zero(); {
							case keeps && paged != 0:
								t.Fatalf("with room for every page, the second prompt read %d bytes from the file", paged)
							case !keeps && paged == 0:
								t.Fatal("without the cache the second prompt read nothing: the gate cannot tell the cache from none")
							}
							for i := range first {
								if math.Float32bits(first[i]) != math.Float32bits(second[i]) {
									t.Fatalf("logit %d: %v the second run, %v the first", i, second[i], first[i])
								}
							}
							if ref == nil {
								ref = first
								return
							}
							for i := range ref {
								if math.Float32bits(first[i]) != math.Float32bits(ref[i]) {
									t.Fatalf("logit %d: %v %s, %v with the cache", i, first[i], arm.name, ref[i])
								}
							}
						})
					}
				})
			}
		})
	}
}

// warmPromptArm runs prompt twice on spec, the CPU unlisted, the host's
// pages through a page cache of size, and returns both runs' logits and the
// bytes the second read from the file.
func warmPromptArm(t *testing.T, path, spec string, size sched.Mem, prompt []int32) (first, second []float32, paged uint64) {
	t.Helper()
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), uploadMisses()}, streamedSpace(splitSlots(m))...)...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	pc := NewPageCache(size)
	defer pc.Close()
	// Frames that hold the banks read nothing a second time, cache or none
	// (TestACardKeepsTheBanksItStreams): one expert page is below them.
	var page uint64
	for li := range m.Cfg.NLayer {
		if page = m.Container.ExpertPageBytes(li); page > 0 {
			break
		}
	}
	s := testInstance(t, m, len(prompt)+8, WithKVF16(false), WithDevices(spec), WithPageCache(pc), WithPageBudget(sched.Bytes(page)))
	defer s.Close()
	if err := s.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	mix := mixtureBlocks(m)
	if st := g.Stats(); s.GPULayers() != m.Cfg.NLayer || st.Streaming != mix || st.SpaceBlocks != mix {
		t.Fatalf("%d of %d blocks on %s, %d of %d mixture blocks streaming, %d in the space: the configuration under test was not selected (%s)",
			s.GPULayers(), m.Cfg.NLayer, spec, st.Streaming, mix, st.SpaceBlocks, declinesOf(st))
	}
	settleWarm(g)
	if w := g.Stats().StreamWarmed; w != 0 {
		t.Fatalf("the warm read read %d experts into the card's frames: they hold the banks, and the configuration under test was not selected", w)
	}
	run := func() []float32 {
		l, err := s.Prefill(prompt)
		if err != nil {
			t.Fatal(err)
		}
		return append([]float32(nil), l...)
	}
	first = run()
	s.Reset()
	misses, before := g.Stats().StreamCacheMisses, m.Container.PagedBytes()
	second = run()
	if g.Stats().StreamCacheMisses == misses {
		t.Fatal("the second prompt missed no expert: nothing streamed, and the file had nothing to serve")
	}
	return first, second, m.Container.PagedBytes() - before
}

// TestACardListedAloneKeepsTheExpertsOnTheHost: a caller that lists one card
// and not the CPU still has its streamed experts held in host memory, in the
// card's own frames, which the card sends from page-locked. Its source is the
// process's cache, which holds a page only while the cache judges it worth
// its bytes, so frames sized to their staging would read every miss from the
// file again: the sheet lookup and host read that halved a prompt's rate on
// Qwen4-35B-A3B.
//
// VIOLATION SIGNATURE. With the card's frames sized to their staging for a
// cache source, no expert page but the last two read is in them.
func TestACardListedAloneKeepsTheExpertsOnTheHost(t *testing.T) {
	name := oneSpaceModels()[0]
	path := jlmOf(t, testmodels.Path(name))
	ran := 0
	for _, spec := range testdevices.Specs("cuda:0") {
		if !strings.HasPrefix(spec, "cuda") {
			continue
		}
		ran++
		t.Run(spec, func(t *testing.T) {
			m, err := model.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			var total uint64
			for p := range m.Container.NPages() {
				_, n := m.Container.PageBounds(p)
				total += n
			}
			prompt := []int32{2, 7, 11, 19, 23, 31, 37, 43, 47, 53, 59, 61}
			warm := []int32{1, 5, 9, 13, 17, 21, 25, 29, 4, 6, 10, 12, 15, 16, 18, 20}
			arm := func(t *testing.T, cache sched.Mem) (costLogits, int, int) {
				g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), uploadMisses()}, streamedSpace(splitSlots(m))...)...)
				if err != nil || g == nil {
					noDevice(t, spec, err)
				}
				defer g.Close()
				pc := NewPageCache(cache)
				defer pc.Close()
				s := testInstance(t, m, len(prompt)+len(warm)+8, WithKVF16(false), WithDevices(spec),
					WithPageBudget(sched.Bytes(total+total/4)), WithPageCache(pc))
				defer s.Close()
				if err := s.SetDevice(g); err != nil {
					t.Fatal(err)
				}
				if s.listed(routeLanes) {
					t.Fatal("the CPU is listed: the configuration under test was not selected")
				}
				if mix := mixtureBlocks(m); g.Stats().Streaming != mix {
					t.Fatalf("%d of %d mixture blocks streaming: the configuration under test was not selected", g.Stats().Streaming, mix)
				}
				settleWarm(g)
				r := costRun(t, s, prompt, warm, nil)
				card := g.FramesOf(spec, m.Container)
				if card == nil {
					t.Fatalf("%s holds no frames over the model: its experts were never streamed", spec)
				}
				nb := int(m.Container.H.NBlocks) + int(m.Container.H.NRunBlocks)
				held := 0
				for p := nb; p < m.Container.NPages(); p++ {
					if card.Resident(p) {
						held++
					}
				}
				return r, held, m.Container.NPages() - nb
			}
			cached, held, experts := arm(t, sched.Auto())
			if held < experts {
				t.Fatalf("%s's frames hold %d of the model's %d expert pages with the CPU unlisted: each miss is read from the file again", spec, held, experts)
			}
			t.Logf("%d of %d expert pages held in the card's frames for a card listed alone", held, experts)
			// With no cache the card still pages and answers alike.
			bare, _, _ := arm(t, sched.Mem{})
			checkCardLogits(t, bare, cached, true)
		})
	}
	if ran == 0 {
		t.Skip("no CUDA device listed: nothing page-locks host memory")
	}
}
