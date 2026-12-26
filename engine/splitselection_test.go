package engine

import (
	"fmt"
	"math"
	"os"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"
)

// splitSlots is a page space holding each mixture block's first selection:
// every block keeps pages of its own, so a later token's selection both
// hits and misses.
func splitSlots(m *model.Model) int { return m.Cfg.NExpertUsed * mixtureBlocks(m) }

// TestSplitSelectionRunsWhereItsPagesAre: a decode step of a mixture block
// streaming its experts through the card's page space runs where the pages
// are -- the selected experts the space holds on the card, the rest on the
// CPU device from the host's pages, their sum added to the card's before
// the rest of the block reads it (nn.SplitOut, graph.SplitAdd: Ergo's
// post norm reads the routed and shared experts' sum, so the host's share
// cannot wait for the block's end). synth-hf-ergo, every block on the card,
// its experts in a space of K pages, one block's selection each, the miss
// rates set so the host is the cheaper (hostMisses): per token,
// each streamed block either splits or, holding none of its own pages,
// fills; the experts run on the card are the space's hits (Stats.SplitHits,
// StreamCacheHits) and those run on the host its misses, counted where the
// host's pager made them resident (blockLease.made), no miss uploaded
// (StreamCacheMisses only at the fills); both are above zero. The logits
// are within the card's band of the CPU's and the greedy ids equal,
// teacher-forced, and a warm split token allocates nothing. Every step that
// left experts to the host launched the card's codes past its banks before
// the host ran them (Stats.SplitAhead against MissHosted), the card running
// its picks while the host runs the misses.
//
// VIOLATION SIGNATURE. Every expert forced to the card
// (JITLLM_SPLIT_VIOLATION=1, WithSplitSelection(false)): the misses upload,
// nothing runs on the host, and the counts fail. The card's codes held back
// until the host returns (an empty aheadRun in launchCut): "0 of N steps".
func TestSplitSelectionRunsWhereItsPagesAre(t *testing.T) {
	name := "synth-hf-ergo"
	path := jlmOf(t, testmodels.Path(name))
	for _, spec := range testdevices.Specs("cuda:0") {
		for _, missed := range []bool{true, false} {
			name := spec + "/rerun"
			if missed {
				name = spec + "/missed"
			}
			t.Run(name, func(t *testing.T) { splitRunsWhereItsPagesAre(t, path, spec, missed) })
		}
	}
}

func splitRunsWhereItsPagesAre(t *testing.T, path, spec string, missed bool) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	k, e, mix := m.Cfg.NExpertUsed, m.Cfg.NExpert, mixtureBlocks(m)
	if k < 2 || e <= k || mix < 2 {
		t.Fatalf("the fixture routes %d of %d experts over %d mixture blocks; the gate needs a selection of two or more, fewer than the experts, over two blocks", k, e, mix)
	}
	ids := []int32{1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61}
	io := []Option{WithKVF16(false), WithMissedPicks(missed)}
	if os.Getenv("JITLLM_SPLIT_VIOLATION") == "1" {
		io = append(io, WithSplitSelection(false))
	}
	cpu := func() [][]float32 {
		s := testInstance(t, m, len(ids)+16, WithKVF16(false))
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
	}()
	g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), hostMisses()}, streamedSpace(splitSlots(m))...)...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	s := testInstance(t, m, len(ids)+16, io...)
	defer s.Close()
	if err := s.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if s.GPULayers() != m.Cfg.NLayer {
		t.Fatalf("%d of %d blocks on %s (%s)", s.GPULayers(), m.Cfg.NLayer, spec, declinesOf(g.Stats()))
	}
	if st := g.Stats(); st.Streaming != mix || st.SpaceBlocks != mix || st.StreamCacheSize != splitSlots(m) {
		t.Fatalf("%d of %d mixture blocks streaming, %d in a space of %d sheets (want %d): the configuration under test was not selected",
			st.Streaming, mix, st.SpaceBlocks, st.StreamCacheSize, splitSlots(m))
	}
	var hits, misses, hostedSteps int
	for p, id := range ids {
		b, made := g.Stats(), s.lease.made
		l, err := s.Forward(id)
		if err != nil {
			t.Fatalf("pos %d: %v (%s)", p, err, g.Err())
		}
		a := g.Stats()
		steps, fills := a.SplitSteps-b.SplitSteps, a.SplitFills-b.SplitFills
		dh, dm, host := a.SplitHits-b.SplitHits, a.SplitMisses-b.SplitMisses, s.lease.made-made
		t.Logf("pos %d: %d blocks split, %d filled: %d experts on the card, %d on the host (%d made resident there), %d uploaded",
			p, steps, fills, dh, dm, host, a.StreamCacheMisses-b.StreamCacheMisses)
		switch {
		case steps+fills != mix:
			t.Fatalf("pos %d: %d blocks split and %d filled of %d streamed", p, steps, fills, mix)
		case dh+dm != k*steps:
			t.Fatalf("pos %d: %d experts on the card and %d on the host over %d split steps of %d", p, dh, dm, steps, k)
		case a.StreamCacheHits-b.StreamCacheHits != dh:
			t.Fatalf("pos %d: the space hit %d experts and the card ran %d of them", p, a.StreamCacheHits-b.StreamCacheHits, dh)
		case host != dm:
			t.Fatalf("pos %d: %d experts left to the host and %d made resident there", p, dm, host)
		case a.StreamCacheMisses-b.StreamCacheMisses != k*fills:
			t.Fatalf("pos %d: %d experts uploaded over %d fills of %d: a split step's miss went to the card", p, a.StreamCacheMisses-b.StreamCacheMisses, fills, k)
		}
		hosted := a.MissHosted[0] + a.MissHosted[1] - b.MissHosted[0] - b.MissHosted[1]
		if ahead := a.SplitAhead - b.SplitAhead; ahead != hosted {
			t.Fatalf("pos %d: %d of %d steps that left experts to the host ran the card's banks ahead of it", p, ahead, hosted)
		}
		hits, misses, hostedSteps = hits+dh, misses+dm, hostedSteps+hosted
		if gid, cid := Greedy(l), Greedy(cpu[p]); gid != cid {
			t.Fatalf("pos %d: the card's greedy id %d, the CPU's %d", p, gid, cid)
		}
		if e := logitNMSE(l, cpu[p]); !(e <= cardBand) {
			t.Fatalf("pos %d: the card's logits %.3e NMSE from the CPU's (bound %.0e)", p, e, cardBand)
		}
	}
	if hits == 0 || misses == 0 {
		t.Fatalf("%d experts ran on the card and %d on the host: the selection never split both ways", hits, misses)
	}
	// Each miss of the cold tokens ran on the host, or none did.
	if ran := s.missedRuns; missed && ran != misses || !missed && ran != 0 {
		for li := range m.Cfg.NLayer {
			if m.Cfg.MoEAt(li) {
				_, _, _, err := graph.SplitMissed(m.Composing().BlockGraph(li))
				t.Logf("block %d states one pick: %v", li, err)
			}
		}
		t.Fatalf("%d missed picks ran of the %d left to the host, with missed picks %v", ran, misses, missed)
	}
	// A block's missed picks of a step run in one call of several rows.
	if calls := s.missedCalls; missed && calls != hostedSteps || !missed && calls != 0 {
		t.Fatalf("%d calls ran the missed picks of %d steps that left experts to the host", calls, hostedSteps)
	}
	if missed {
		missedStepMatchesByRow(t, s)
		missedPromptMatchesTheCPU(t, m, g, ids, io)
	}
	// Warm: the host reads an expert page the first time a split leaves
	// it there, a read a later token of the same selections does not make.
	for range 8 {
		if _, err := s.Forward(ids[0]); err != nil {
			t.Fatal(err)
		}
	}
	b := g.Stats()
	allocs := testing.AllocsPerRun(4, func() {
		if _, err := s.Forward(ids[0]); err != nil {
			t.Fatal(err)
		}
	})
	a := g.Stats()
	t.Logf("%d experts on the card, %d on the host over %d tokens; a warm token %.1f allocations over %d split steps", hits, misses, len(ids), allocs, a.SplitSteps-b.SplitSteps)
	if a.SplitMisses == b.SplitMisses {
		t.Fatal("the warm tokens left nothing to the host: the allocation count measured no split")
	}
	// Under -race the count is the instrumented build's, which allocates
	// where the ordinary one does not (dozens a token, before and after the
	// host kept the streamed experts); the gate counts in every ordinary
	// build, as hostleak_test.go's measures RSS only there.
	if allocs != 0 && !raceEnabled {
		t.Fatalf("a warm split token made %.1f allocations", allocs)
	}
}

// TestSplitRunsAtAnyPageBudget: a split step's host share runs at the
// smallest page budget the host can be given, one byte, every page it reads
// evicted as soon as nothing holds it, with the answer of a budget that
// holds the model. A split block's page on the host is a frame holding only
// the ranges its share reads (the cut's plan), and its kernels read them
// after the selected experts are faulted in: the faults must not evict it
// from under them (model.Model.EnsureExperts holds it, jlm.Frames.
// HoldResident). The pager admits what is held past its budget, as it does
// a card's selection being sent, so there is no budget below which a split
// must be refused: a page held is the working set, and the budget is what
// stays once it is let go. synth-hf-ergo, every block on the card, its
// experts streamed through a space of one selection a block, the misses
// priced to the host: at one byte and at one expert page, each token's
// logits bit-equal to the unbudgeted run's, the host running misses and
// reading pages in the window.
//
// VIOLATION SIGNATURE. The block page held only when its whole page is in
// (HoldFilled, before this gate): the experts' faults evict the cut frame
// and its kernels read freed memory -- a SIGSEGV in a generated kernel
// under RunSplit, or logits that are not the unbudgeted run's.
func TestSplitRunsAtAnyPageBudget(t *testing.T) {
	path := jlmOf(t, testmodels.Path("synth-hf-ergo"))
	for _, spec := range testdevices.Specs("cuda:0") {
		for _, missed := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s/missed-%v", spec, missed), func(t *testing.T) { splitAtAnyBudget(t, path, spec, missed) })
		}
	}
}

func splitAtAnyBudget(t *testing.T, path, spec string, missed bool) {
	m0, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	f0 := m0.Container
	nb := int(f0.H.NBlocks) + int(f0.H.NRunBlocks)
	if f0.NPages() <= nb {
		t.Fatal("the fixture has no expert pages: the host's share reads nothing it can evict")
	}
	_, expPage := f0.PageBounds(nb)
	slots := splitSlots(m0)
	m0.Close()
	ids := []int32{1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45}
	// Each run opens the model afresh: the frames one run filled would
	// hold the pages the next reads, and a budget cannot make a run read
	// what is resident already.
	run := func(budget uint64) ([][]float32, int, int64) {
		m, err := model.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		f := m.Container
		g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), hostMisses()}, streamedSpace(slots)...)...)
		if err != nil || g == nil {
			noDevice(t, spec, err)
		}
		defer g.Close()
		io := []Option{WithKVF16(false), WithMissedPicks(missed)}
		if budget > 0 {
			io = append(io, WithPageBudget(sched.Bytes(budget)))
		}
		s := testInstance(t, m, len(ids)+16, io...)
		defer s.Close()
		if err := s.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		if s.GPULayers() != m.Cfg.NLayer {
			t.Fatalf("%d of %d blocks on %s (%s)", s.GPULayers(), m.Cfg.NLayer, spec, declinesOf(g.Stats()))
		}
		b, reads := g.Stats(), f.Reads()
		out := make([][]float32, len(ids))
		for i, id := range ids {
			l, err := s.Forward(id)
			if err != nil {
				t.Fatalf("budget %d, pos %d: %v (%s)", budget, i, err, g.Err())
			}
			out[i] = append([]float32(nil), l...)
		}
		return out, g.Stats().SplitMisses - b.SplitMisses, f.Reads() - reads
	}
	want, _, _ := run(0)
	for _, budget := range []uint64{1, expPage} {
		got, misses, reads := run(budget)
		t.Logf("budget %d bytes: %d experts run on the host, the file read %d time(s)", budget, misses, reads)
		switch {
		case misses == 0:
			t.Fatalf("budget %d bytes: no expert ran on the host: no split step ran", budget)
		case reads == 0:
			t.Fatalf("budget %d bytes: the file was never read: the budget held the pages", budget)
		}
		for p := range got {
			for i := range got[p] {
				if got[p][i] != want[p][i] {
					t.Fatalf("budget %d bytes, pos %d logit %d: %v, %v unbudgeted", budget, p, i, got[p][i], want[p][i])
				}
			}
		}
	}
}

// missedStepMatchesByRow: a split step's missed picks over several rows run
// as one call, the picks in expert order (runMissedStep), write what they
// write run a call a row (runMissed), at every count of rows from two to
// five and of picks left to the host from one to every pick, rows picking
// the same experts and others: each pick's output at its place in its row's
// sum, the hits' places and the floats past the sum untouched, and one call
// a step against one a row.
//
// VIOLATION SIGNATURE. A pick's output landing at the place of the pick
// before it, or the picks not put back after the sort: "row r pick j".
func missedStepMatchesByRow(t *testing.T, s *Instance) {
	li := -1
	for i, b := range s.splits {
		if b.missed {
			li = i
			break
		}
	}
	if li < 0 {
		t.Fatal("no block runs its missed picks apart")
	}
	b, ne := s.splits[li], s.m.Cfg.NExpert
	const guard = 16
	run := func(out *nn.SplitOut, byRow bool) ([]float32, int) {
		for i := range out.Sum {
			out.Sum[i] = float32(math.NaN())
		}
		for i := range out.Rows * b.sum {
			out.Sum[i] = 7
		}
		calls := s.missedCalls
		s.missedByRow = byRow
		defer func() { s.missedByRow = false }()
		agreed, err := s.splitRest.SplitRest(li, out)
		if err != nil || !agreed {
			t.Fatalf("block %d: the split's misses ran %v: %v", li, agreed, err)
		}
		return append([]float32(nil), out.Sum...), s.missedCalls - calls
	}
	for rows := 2; rows <= 5; rows++ {
		for live := 1; live <= b.k; live++ {
			out := &nn.SplitOut{Rows: rows, Sel: make([]uint32, rows*b.k), Picks: make([]uint32, rows*b.k),
				Row: make([]float32, rows*b.in), Sum: make([]float32, rows*b.sum+guard), Ran: make([]bool, rows)}
			for r := range rows {
				out.Ran[r] = true
				for i := range b.w {
					out.Row[r*b.in+i] = float32(math.Sin(float64(1+r*b.w+i+live))) * 0.5
				}
				for j := range b.k {
					// Rows two apart pick the same experts, in another order.
					out.Sel[r*b.k+j] = uint32(((r%2)*7 + (j*5+r/2)%b.k*3 + live) % ne)
					if (j+r)%b.k < live {
						out.Row[r*b.in+b.w+j] = 1
					}
				}
			}
			want, wc := run(out, true)
			got, gc := run(out, false)
			if gc != 1 || wc != rows {
				t.Fatalf("%d rows, %d picks each: %d call(s) a step, %d a row by row: the arms did not run as stated", rows, live, gc, wc)
			}
			for i := range want {
				if i >= rows*b.sum {
					if !math.IsNaN(float64(got[i])) {
						t.Fatalf("%d rows, %d picks each: the float %d past the sum was written", rows, live, i-rows*b.sum)
					}
					continue
				}
				// A hit's place is the card's: the row by row arm stages its
				// outputs there before moving them.
				if r, j := i/b.sum, i%b.sum/b.unit; out.Row[r*b.in+b.w+j] == 0 {
					continue
				}
				if d := math.Abs(float64(got[i] - want[i])); !(d <= 1e-5*(1+math.Abs(float64(want[i])))) {
					t.Fatalf("%d rows, %d picks each: row %d pick %d float %d: %v, %v a call a row", rows, live, i/b.sum, i%b.sum/b.unit, i%b.unit, got[i], want[i])
				}
			}
		}
	}
}

// missedPromptMatchesTheCPU: a prompt whose split steps leave several rows'
// picks to the host, run in one call a step (runMissedStep), ends at the
// CPU's logits within the card's band, the greedy id equal, and at least
// one step ran its rows' picks so.
func missedPromptMatchesTheCPU(t *testing.T, m *model.Model, g *gpu.GPU, ids []int32, io []Option) {
	c := testInstance(t, m, len(ids)+16, WithKVF16(false))
	defer c.Close()
	want, err := c.Prefill(ids)
	if err != nil {
		t.Fatal(err)
	}
	want = append([]float32(nil), want...)
	s := testInstance(t, m, len(ids)+16, io...)
	defer s.Close()
	if err := s.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	b := g.Stats()
	got, err := s.Prefill(ids)
	if err != nil {
		t.Fatalf("the prompt: %v (%s)", err, g.Err())
	}
	a := g.Stats()
	t.Logf("a prompt of %d rows: %d steps split, %d picks run on the host in %d call(s) over %d distinct experts",
		len(ids), a.SplitSteps-b.SplitSteps, s.missedRuns, s.missedCalls, s.missedExperts)
	if s.missedExperts == 0 || s.missedRuns <= s.missedCalls {
		t.Fatalf("%d picks in %d calls, %d experts counted: no prompt step ran its rows' picks in one call", s.missedRuns, s.missedCalls, s.missedExperts)
	}
	if gid, cid := Greedy(got), Greedy(want); gid != cid {
		t.Fatalf("the prompt's greedy id on the card %d, the CPU's %d", gid, cid)
	}
	if e := logitNMSE(got, want); !(e <= cardBand) {
		t.Fatalf("the prompt's logits %.3e NMSE from the CPU's (bound %.0e)", e, cardBand)
	}
}
