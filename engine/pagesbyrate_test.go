package engine

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestPagesPlacedByUseRate: a device is filled with pages in order of use
// rate per byte. The pages every token reads -- the head, the dense blocks,
// the mixtures' bases -- go on first, and the routed experts' pages share
// what they leave as one space, least recently used among them; a block
// resident whole holds its experts as a static set, which the space beats.
//
// A mixture on one card (synth-hf-ergo's banks, 24 KB a block, are below a
// card's allocation grain: resident and streamed it takes the same room, so
// no budget separates them): with the card's whole budget every
// block is resident and nothing streams. Budgeted halfway between what that
// took and what every mixture streamed with no space took, every block and
// the head are on the card, every mixture block streams into the card's one
// page space, the space holds more than a selection and is still there once
// the instance has decoded, and the ids are the CPU's, teacher-forced.
// Budgeted just short of what every block whole took, the plan's room is
// misjudged and the card refuses the head beside every block: the head's
// room comes from the fewest mixture blocks streamed, the rest resident, and
// the card holds no fewer experts than every mixture streamed on the same
// budget would (a sheet of the space takes more than an expert resident). What a
// run took is its bytes less the optional parts' (the rows' walks,
// Stats.OptionalBytes): they give their room back before a block streams, so
// a budget counting them holds every block whole.
//
// The real arm (JITLLM_PAGES_MODEL, Ergo's first eight blocks in BF16) runs
// on every CUDA card the run lists. Offered one block fewer than the cards,
// each block fits a card of its own and the head another: every block is
// resident, nothing streams. Offered every block, more mixture blocks than
// cards and no card holding two: every block and the head are on the cards,
// every mixture block streams into its card's space. Both arms' ids are the
// CPU's, teacher-forced.
//
// VIOLATION SIGNATURE. A placement that offers whole blocks until the card
// refuses one leaves the first blocks resident with their experts and
// streams the rest: fewer streaming blocks than mixtures. A head placed
// after the space took the room it would have had stays on the host. At the
// margin, a head that buys its room by streaming every mixture block leaves
// the card fewer experts than the blocks it streamed held resident.
func TestPagesPlacedByUseRate(t *testing.T) {
	for _, name := range []string{mixedSpaceModel} {
		t.Run(name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(name))
			for _, spec := range testdevices.Specs("cuda:0") {
				t.Run(spec, func(t *testing.T) { pagesByRateOnOneCard(t, path, spec) })
			}
		})
	}
	t.Run("real", pagesByRateOnTheCards)
}

func pagesByRateOnOneCard(t *testing.T, path, spec string) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	mix, experts := mixtureBytes(m, 0, m.Cfg.NLayer)
	if mix < 2 {
		t.Fatalf("the fixture has %d mixture blocks; the gate needs two", mix)
	}
	pagesIDs := []int32{1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45}
	io := []Option{WithKVF16(false)}
	maxSeq := len(pagesIDs) + 8
	cpu := pagesCPU(t, m, maxSeq, pagesIDs, io...)
	tune := gpu.WithDeviceTune(gpu.TuneOff)
	whole := pagesRun(t, m, spec, maxSeq, -1, pagesIDs, cpu, io, tune)
	if whole.st.Streaming != 0 || !whole.head {
		t.Fatalf("with the card's whole budget: %d blocks streaming, the head on the card %v; the model fits whole", whole.st.Streaming, whole.head)
	}
	rate1 := pagesRun(t, m, spec, maxSeq, -1, pagesIDs, cpu, io, append(streamedSpace(-1), tune)...)
	if rate1.st.Streaming != mix || whole.need() < rate1.need()+2*spaceGrain {
		t.Fatalf("every mixture streamed takes %d bytes of the card with %d of %d streaming, resident %d: the routed banks (%d bytes) take no more than a card's allocation grain resident, so no budget holds the rate-1 pages and not the experts",
			rate1.need(), rate1.st.Streaming, mix, whole.need(), experts)
	}
	logRun := func(t *testing.T, budget uint64, r pagesResult) {
		t.Logf("budget %d (rate-1 %d, whole %d, past %d and %d optional; %d routed): %d of %d blocks on the card, %d of %d mixtures streaming, %d in a space of %d sheets (%d bytes), %d made, %d head(s) from the space, %d dropped, %d hits, %d misses, %d optional, %d walks withheld",
			budget, rate1.need(), whole.need(), rate1.st.OptionalBytes, whole.st.OptionalBytes, experts, r.on, m.Cfg.NLayer, r.st.Streaming, mix, r.st.SpaceBlocks, r.st.StreamCacheSize, r.st.StreamCacheBytes, r.st.SpacesMade, r.st.SpaceYields, r.st.CachesDropped, r.st.StreamCacheHits, r.st.StreamCacheMisses, r.st.OptionalBytes, r.st.RowWalksWithheld)
	}
	t.Run("halfway", func(t *testing.T) {
		budget := rate1.need() + (whole.need()-rate1.need())/2
		r := pagesRun(t, m, spec, maxSeq, -1, pagesIDs, cpu, io, tune, gpu.WithBudget(sched.Bytes(budget)))
		logRun(t, budget, r)
		ratedFirst(t, r, m.Cfg.NLayer, mix, m.Cfg.NExpertUsed)
	})
	t.Run("short", func(t *testing.T) {
		budget := whole.need() - 4*spaceGrain
		r := pagesRun(t, m, spec, maxSeq, -1, pagesIDs, cpu, io, tune, gpu.WithBudget(sched.Bytes(budget)))
		logRun(t, budget, r)
		all := pagesRun(t, m, spec, maxSeq, -1, pagesIDs, cpu, io, append(streamedSpace(0), gpu.WithBudget(sched.Bytes(budget)))...)
		logRun(t, budget, all)
		held := (mix-r.st.Streaming)*m.Cfg.NExpert + r.st.StreamCacheSize
		switch {
		case r.on != m.Cfg.NLayer || !r.head:
			t.Fatalf("%d of %d blocks on the card, the head on it %v: a budget %d bytes short of the whole model holds every block and the head (%s)", r.on, m.Cfg.NLayer, r.head, whole.need()-budget, declinesOf(r.st))
		case r.st.Streaming == 0:
			t.Fatal("no mixture block streams 8 MB short of the whole model: the arm never reached the margin")
		case r.st.Streaming >= mix:
			t.Fatalf("%d of %d mixture blocks streaming for the head's room: the fewest that buy it stream, the rest stay resident", r.st.Streaming, mix)
		case held < all.st.StreamCacheSize:
			t.Fatalf("the card holds %d experts (%d resident blocks of %d, %d sheets), every mixture streamed on the same budget %d sheets", held, mix-r.st.Streaming, m.Cfg.NExpert, r.st.StreamCacheSize, all.st.StreamCacheSize)
		}
		t.Logf("%d experts on the card at the margin, %d sheets with every mixture streamed", held, all.st.StreamCacheSize)
	})
}

// spaceGrain is a card allocation's page (backend.cudaFootprint): a margin
// below it is rounding, not room.
const spaceGrain = 2 << 20

// pagesByRateOnTheCards is the real arm over every CUDA card listed.
func pagesByRateOnTheCards(t *testing.T) {
	path := os.Getenv("JITLLM_PAGES_MODEL")
	if path == "" {
		path = filepath.Join(testmodels.Dir(), "Ergo-cut8-bf16.jlm")
	}
	if !fileExists(path) {
		testmodels.Missing(t, "MODEL MISSING: %s -- JITLLM_PAGES_MODEL names Ergo's first eight blocks in BF16 (RULE 11)", path)
	}
	var cards []string
	for _, s := range testdevices.Selection() {
		if strings.HasPrefix(s, "cuda:") {
			cards = append(cards, s)
		}
	}
	if len(cards) < 2 {
		t.Fatalf("%s lists %d CUDA card(s); the real arm needs two or more: name two CUDA cards in %s", testdevices.Var, len(cards), testdevices.Var)
	}
	spec := strings.Join(cards, ",")
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	n := m.Cfg.NLayer
	g, err := openGPU(t, gpu.WithDevices(spec))
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	distinctCards(t, g)
	var least uint64
	for i, b := range g.Budgets() {
		if free := b.Limit - min(b.Limit, b.Used); i == 0 || free < least {
			least = free
		}
	}
	g.Close()
	mix, _ := mixtureBytes(m, 0, n)
	var smallest, largest uint64
	for li := range n {
		total, bank := m.BlockBytes(li)
		largest = max(largest, total)
		if bank > 0 && (smallest == 0 || total < smallest) {
			smallest = total
		}
	}
	k := len(cards) - 1
	t.Logf("%d blocks over %s, %d mixtures: blocks %d to %d bytes, head %d, a card's room %d", n, spec, mix, smallest, largest, m.HeadReadBytes(), least)
	switch {
	case k >= n:
		t.Fatalf("%d cards for %d blocks: the spilling arm needs more mixture blocks than cards", len(cards), n)
	case mix <= len(cards) || 2*smallest <= least:
		t.Fatalf("%d mixture blocks of %d bytes or more over %d cards of %d: the spilling arm needs more mixture blocks than cards and no card holding two", mix, smallest, len(cards), least)
	case largest > least*4/5 || m.HeadReadBytes() > least*4/5:
		t.Fatalf("a block of %d bytes or a head of %d against a card's %d: the fitting arm needs each on a card of its own", largest, m.HeadReadBytes(), least)
	}
	ids := make([]int32, 8)
	for i := range ids {
		ids[i] = int32(1000 + 37*i)
	}
	io := []Option{WithKVF16(false)}
	maxSeq := len(ids) + 8
	cpu := pagesCPU(t, m, maxSeq, ids, io...)
	t.Run("fits", func(t *testing.T) {
		r := pagesRun(t, m, spec, maxSeq, k, ids, cpu, io)
		t.Logf("%d blocks offered: %d on the cards, %d streaming, the head on a card %v", k, r.on, r.st.Streaming, r.head)
		if r.on != k || r.st.Streaming != 0 || !r.head {
			t.Fatalf("%d of %d offered blocks on the cards, %d streaming, the head on a card %v: each fits a card of its own, resident (%s)",
				r.on, k, r.st.Streaming, r.head, declinesOf(r.st))
		}
	})
	t.Run("spills", func(t *testing.T) {
		r := pagesRun(t, m, spec, maxSeq, -1, ids, cpu, io)
		t.Logf("%d of %d blocks on the cards, %d of %d mixtures streaming, %d in a space (%d bytes), %d head(s) from a space, %d dropped, %d hits, %d misses",
			r.on, n, r.st.Streaming, mix, r.st.SpaceBlocks, r.st.StreamCacheBytes, r.st.SpaceYields, r.st.CachesDropped, r.st.StreamCacheHits, r.st.StreamCacheMisses)
		ratedFirst(t, r, n, mix, m.Cfg.NExpertUsed)
	})
}

// pagesResult is what a card run of the gate placed and counted.
type pagesResult struct {
	on   int
	head bool
	used uint64
	st   gpu.Stats
}

// need is what the run took that a budget must hold: its bytes less the
// optional parts', which give their room back before a block streams.
func (r pagesResult) need() uint64 { return r.used - min(r.used, r.st.OptionalBytes) }

// ratedFirst fails a run that did not put every rate-1 page on the cards
// before any expert page.
func ratedFirst(t *testing.T, r pagesResult, n, mix, k int) {
	t.Helper()
	switch {
	case r.on != n:
		t.Fatalf("%d of %d blocks on the card(s): a rate-1 page was left on the host (%s)", r.on, n, declinesOf(r.st))
	case !r.head:
		t.Fatal("the head is on the host while the card(s) hold expert pages")
	case r.st.Streaming != mix:
		t.Fatalf("%d of %d mixture blocks streaming: the rest hold their experts resident, a static set placed before the pages every token reads", r.st.Streaming, mix)
	case r.st.SpaceBlocks != r.st.Streaming || r.st.StreamCacheBytes == 0:
		t.Fatalf("%d of %d streaming blocks in a space of %d bytes: the experts are not paged on the card(s)", r.st.SpaceBlocks, r.st.Streaming, r.st.StreamCacheBytes)
	case r.st.StreamCacheSize <= k:
		t.Fatalf("a space of %d sheets for a selection of %d keeps nothing", r.st.StreamCacheSize, k)
	}
}

// mixtureBytes is the mixture blocks of [lo, hi) and their routed banks'
// bytes.
func mixtureBytes(m *model.Model, lo, hi int) (int, uint64) {
	n, b := 0, uint64(0)
	for li := lo; li < hi; li++ {
		if _, bank := m.BlockBytes(li); bank > 0 {
			n++
			b += bank
		}
	}
	return n, b
}

// pagesCPU is the CPU device's logits of ids, teacher-forced.
func pagesCPU(t *testing.T, m *model.Model, maxSeq int, ids []int32, io ...Option) [][]float32 {
	t.Helper()
	s := testInstance(t, m, maxSeq, io...)
	defer s.Close()
	out := make([][]float32, len(ids))
	for i, id := range ids {
		l, err := s.Forward(id)
		if err != nil {
			t.Fatal(err)
		}
		out[i] = append([]float32(nil), l...)
	}
	return out
}

// pagesRun places m on spec (max blocks offered, -1 every block), decodes
// ids teacher-forced, holds each position to the CPU's logits (the greedy id
// and the card's band) and reports the placement and the cards' counters.
func pagesRun(t *testing.T, m *model.Model, spec string, maxSeq, max int, ids []int32, cpu [][]float32, io []Option, opts ...gpu.Option) pagesResult {
	t.Helper()
	g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec)}, opts...)...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	s := testInstance(t, m, maxSeq, io...)
	defer s.Close()
	if err := s.SetDeviceLayers(g, max); err != nil {
		t.Fatal(err)
	}
	r := pagesResult{on: s.GPULayers(), head: s.head != nil}
	flips := 0
	for p, id := range ids {
		l, err := s.Forward(id)
		if err != nil {
			t.Fatalf("Forward: %v (%s)", err, g.Err())
		}
		// A real checkpoint's teacher-forced ids can tie within the card's
		// band of a logit (RULE 11c): a flip is held to that band, and to
		// few of them.
		if got, want := Greedy(l), Greedy(cpu[p]); got != want {
			if gap := cpu[p][want] - cpu[p][got]; !(gap <= 1) {
				t.Fatalf("pos %d: the cards' greedy id %d, the CPU's %d, %.3f apart in the CPU's logits", p, got, want, gap)
			}
			if flips++; 4*flips > len(ids) {
				t.Fatalf("%d of %d greedy ids differ from the CPU's", flips, len(ids))
			}
			t.Logf("pos %d: the cards' greedy id %d, the CPU's %d, within a logit", p, got, want)
		}
		if e := logitNMSE(l, cpu[p]); !(e <= cardBand) {
			t.Fatalf("pos %d: the cards' logits %.3e NMSE from the CPU's (bound %.0e)", p, e, cardBand)
		}
	}
	if on := s.GPULayers(); on != r.on {
		t.Fatalf("%d blocks on the card(s) at placement, %d after the decode (%s)", r.on, on, g.Err())
	}
	r.used, r.st = g.Bytes(), g.Stats()
	return r
}
