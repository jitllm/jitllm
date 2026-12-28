//go:build amd64 || arm64

package engine

import (
	"fmt"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestThePredictionBlockRunsOnTheCard is the prediction block placed as any
// block is: with room on the card, the block, its head and its entry run
// there -- the card serves every entry call, the CPU device none of them --
// and the block's host page goes once the card holds it, its experts' with
// it. Its tokens are plain greedy decode's on the card, a flip judged in the
// device's band (devFlip). The placement forces it home: a placement naming
// the block's index on the CPU runs it, and its entry, on the CPU device,
// with the same tokens.
func TestThePredictionBlockRunsOnTheCard(t *testing.T) {
	n := min(specTokens(), 64)
	specs := testdevices.Specs("cuda:0", "vulkan:0", "metal") // metal takes no selector
	for name, path := range specModels(t) {
		t.Run(name, func(t *testing.T) {
			m, io := openSpecModel(t, path, WithKVF16(false))
			defer m.Close()
			ran := 0
			for _, spec := range specs {
				t.Run(spec, func(t *testing.T) {
					g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec),
						gpu.WithDeviceTune(gpu.TuneOff)}, testTierOpts(t)...)...)
					if err != nil || g == nil {
						noDevice(t, spec, err)
					}
					defer g.Close()
					ran++
					card := device.Name(spec)
					prompt := m.Vocab.Encode(specPrompts()[0], true)
					want := plainGreedy(t, m, prompt, n, g, io...)
					judge := func(arm string, got []int32) {
						t.Helper()
						i := firstDiff(got, want)
						if i < 0 {
							return
						}
						if gap, pert := devFlip(t, m, g, prompt, want[:i], want[i], got[i], io...); gap > pert {
							t.Fatalf("%s: token %d is %d, plain greedy on %s says %d, %.4f apart against a %.4f "+
								"reach of the band", arm, i, got[i], spec, want[i], gap, pert)
						}
					}

					oracle := oracleFor(name, want)
					got, e := specEntry(t, m, io, prompt, n, g, oracle, card)
					judge("on the card", got)
					specRan(t, "on "+spec, draftsAgree(name, oracle), e.drafted, e.accepted)
					if !e.onCard {
						t.Fatalf("the prediction block is not on %s with its head: %s", spec, e.where)
					}
					if e.cpuServed != 0 || e.cpuDeclined != 0 {
						t.Fatalf("the CPU device ran %d of the prediction block's entry calls (%d declined) with the "+
							"block on %s", e.cpuServed, e.cpuDeclined, spec)
					}
					if e.cardServed == 0 {
						t.Fatalf("%s served none of the prediction block's entry calls (%d drafted)", spec, e.drafted)
					}
					if e.pageHeld {
						t.Fatalf("the host holds the prediction block's page (%d bytes resident) with the block on %s",
							e.resident, spec)
					}
					if e.walks != 0 {
						t.Fatalf("%s walked a range's blocks %d times in %d warm steps over rows: a step asks what "+
							"placement answered", spec, e.walks, e.steps)
					}
					t.Logf("%s %s: %d entry call(s) on the card, %d drafted, %d accepted, %d bytes resident on the host; "+
						"%d warm steps over rows", name, spec, e.cardServed, e.drafted, e.accepted, e.resident, e.steps)

					home := append(append([]Option(nil), io...), WithPlacement(Placement{
						Blocks: map[int]Place{m.Cfg.NLayer: {On: device.CPU}}}))
					onCard := e
					got, e = specEntry(t, m, home, prompt, n, g, oracle, card)
					judge("placed on the CPU", got)
					specRan(t, "placed on the CPU", draftsAgree(name, oracle), e.drafted, e.accepted)
					// The block's drafts are the same function on either device: the
					// card's accepted at half the CPU's or less computes other rows.
					if draftsAgree(name, oracle) && 2*onCard.accepted <= e.accepted {
						t.Fatalf("%s accepted %d of %d drafts, the same block on the CPU %d of %d: the card's drafts "+
							"are not the block's", spec, onCard.accepted, onCard.drafted, e.accepted, e.drafted)
					}
					if e.blockOnCard || e.cpuServed == 0 || e.cardServed != 0 {
						t.Fatalf("the placement names the prediction block's index on the CPU, and the block is on "+
							"the card %v, its entry served %d times on the CPU and %d on %s", e.blockOnCard, e.cpuServed,
							e.cardServed, spec)
					}
				})
			}
			if ran == 0 {
				t.Skip("no device on this host -- this gate proved nothing")
			}
		})
	}
}

// entryRun is where a speculation's prediction block ran and what each
// device served of its entry.
type entryRun struct {
	onCard, blockOnCard   bool
	where                 string
	cardServed, cpuServed int
	cpuDeclined           int
	drafted, accepted     int64
	pageHeld              bool
	resident              uint64
	// walks is how often the card walked a range's blocks to answer whether
	// the composer serves it in the reserved width, over the warm steps, and
	// steps the warm steps over rows: the answer is held from placement to
	// placement, so none.
	walks, steps int
}

// specEntry is n tokens through a Speculator whose trunk is on g, and where
// its prediction block and entry ran.
func specEntry(t *testing.T, m *model.Model, io []Option, prompt []int32, n int, g *gpu.GPU, oracle []int32,
	card string) ([]int32, entryRun) {
	t.Helper()
	st := testInstance(t, m, len(prompt)+n+8, io...)
	defer st.Close()
	if err := st.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	sp, err := st.Speculate(WithSpecDraft(3))
	if err != nil {
		t.Fatal(err)
	}
	defer sp.Close()
	sp.oracle, sp.corrupt = oracle, oracleCorrupt
	d := sp.Draft()
	cardBefore, _ := d.Account(card).Steps.Of(composedMTP)
	y, err := sp.Start(prompt, nil)
	if err != nil {
		t.Fatalf("%v (the device's last error: %s)", err, g.Err())
	}
	out := []int32{y}
	var e entryRun
	walks, steps := -1, 0
	for len(out) < n {
		ys, err := sp.Next(nil)
		if err != nil {
			t.Fatalf("%v (the device's last error: %s)", err, g.Err())
		}
		out = append(out, ys...)
		if gs := g.Stats(); walks < 0 {
			walks, steps = gs.RangeWalks, gs.RowsSteps
		} else {
			e.walks, e.steps = gs.RangeWalks-walks, gs.RowsSteps-steps
		}
	}
	e.blockOnCard = d.GPULayers() == 1
	e.onCard = e.blockOnCard && d.HeadOnDevice()
	e.where = fmt.Sprintf("the draft: %d block, head %v (%v); %s", d.GPULayers(), d.HeadOnDevice(), d.DeviceDeclines(), g.Err())
	served, _ := d.Account(card).Steps.Of(composedMTP)
	e.cardServed = served - cardBefore
	var declined [device.NumDeclines]int
	e.cpuServed, declined = d.Account(device.CPU).Steps.Of(composedMTP)
	for _, k := range declined {
		e.cpuDeclined += k
	}
	stats := sp.Stats()
	e.drafted, e.accepted = stats.Drafted, stats.Accepted
	e.pageHeld = d.fr.Retains(m.Container.PageOf(d.lo))
	e.resident = d.fr.ResidentBytes()
	return out[:n], e
}

// eachSpecModel runs fn on every model with a prediction block (specModels):
// the block's arm of a principle gate.
func eachSpecModel(t *testing.T, fn func(t *testing.T, name, path string)) {
	for name, path := range specModels(t) {
		t.Run("spec/"+name, func(t *testing.T) { fn(t, name, path) })
	}
}

// specRun is a Speculator over a trunk on dev (nil: the CPU device) with the
// tokens it returned so far.
type specRun struct {
	st  *Instance
	sp  *Speculator
	out []int32
}

func newSpecRun(t *testing.T, m *model.Model, io []Option, prompt []int32, n int, dev device.Card, oracle []int32) *specRun {
	t.Helper()
	st := testInstance(t, m, len(prompt)+n+8, io...)
	if dev != nil {
		if err := st.SetDevice(dev); err != nil {
			st.Close()
			t.Fatal(err)
		}
	}
	sp, err := st.Speculate(WithSpecDraft(3))
	if err != nil {
		st.Close()
		t.Fatal(err)
	}
	sp.oracle, sp.corrupt = oracle, oracleCorrupt
	y, err := sp.Start(prompt, nil)
	if err != nil {
		st.Close()
		t.Fatal(err)
	}
	return &specRun{st: st, sp: sp, out: []int32{y}}
}

// to runs rounds until the run holds n tokens.
func (r *specRun) to(t *testing.T, n int) {
	t.Helper()
	for len(r.out) < n {
		ys, err := r.sp.Next(nil)
		if err != nil {
			t.Fatal(err)
		}
		r.out = append(r.out, ys...)
	}
}

func (r *specRun) close() { r.sp.Close(); r.st.Close() }

// entryCalls is what the draft's devices served of its entry: the CPU
// device's and card's.
func entryCalls(d *Instance, card string) (cpu, dev int) {
	cpu, _ = d.Account(device.CPU).Steps.Of(composedMTP)
	dev, _ = d.Account(card).Steps.Of(composedMTP)
	return cpu, dev
}

// specBlockRelocates is TestLayerRelocatesToAnotherDevice's arm for a
// prediction block: mid-speculation the block moves from the card to the
// CPU device and back, its entry with it, and the tokens stay plain greedy
// decode's on the card (devFlip's band); back on the card the CPU runs no
// more of its entry and the host lets its page go again.
func specBlockRelocates(t *testing.T, name, path string) {
	n := min(specTokens(), 48)
	m, io := openSpecModel(t, path, WithKVF16(false))
	defer m.Close()
	ran := 0
	for _, spec := range testdevices.Specs("cuda:0", "vulkan:0", "metal") {
		t.Run(spec, func(t *testing.T) {
			g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff)}, testTierOpts(t)...)...)
			if err != nil || g == nil {
				noDevice(t, spec, err)
			}
			defer g.Close()
			ran++
			card := device.Name(spec)
			prompt := m.Vocab.Encode(specPrompts()[2], true)
			want := plainGreedy(t, m, prompt, n, g, io...)
			oracle := oracleFor(name, want)
			r := newSpecRun(t, m, io, prompt, n, g, oracle)
			defer r.close()
			d := r.sp.Draft()
			if d.GPULayers() != 1 {
				t.Fatalf("the prediction block is not on %s to move: %v", spec, d.DeviceDeclines())
			}
			// Each stretch drafts on one device: each must have its drafts accepted.
			var was SpecStats
			ranOn := func(where string) {
				t.Helper()
				st := r.sp.Stats()
				specRan(t, where, draftsAgree(name, oracle), st.Drafted-was.Drafted, st.Accepted-was.Accepted)
				was = st
			}
			r.to(t, n/3)
			ranOn("on " + spec)
			if _, err := d.MoveBlocks(d.lo, d.lo+1, device.CPU); err != nil {
				t.Fatal(err)
			}
			if d.GPULayers() != 0 {
				t.Fatalf("the prediction block stayed on %s after a move to the CPU", spec)
			}
			cpu0, _ := entryCalls(d, card)
			r.to(t, 2*n/3)
			ranOn("moved to the CPU")
			cpu1, dev1 := entryCalls(d, card)
			if cpu1 == cpu0 {
				t.Fatalf("the prediction block on the CPU device, and the CPU ran none of its entry calls")
			}
			if _, err := d.MoveBlocks(d.lo, d.lo+1, card); err != nil {
				t.Fatal(err)
			}
			if d.GPULayers() != 1 {
				t.Fatalf("the prediction block did not come back to %s: %v", spec, d.DeviceDeclines())
			}
			r.to(t, n)
			ranOn("back on " + spec)
			cpu2, dev2 := entryCalls(d, card)
			if cpu2 != cpu1 || dev2 == dev1 {
				t.Fatalf("back on %s the CPU ran %d more entry calls and the card %d", spec, cpu2-cpu1, dev2-dev1)
			}
			if d.fr.Retains(m.Container.PageOf(d.lo)) {
				t.Fatalf("the host holds the prediction block's page with the block back on %s", spec)
			}
			got := r.out[:n]
			if i := firstDiff(got, want); i >= 0 {
				if gap, pert := devFlip(t, m, g, prompt, want[:i], want[i], got[i], io...); gap > pert {
					t.Fatalf("token %d is %d, plain greedy on %s says %d, %.4f apart against a %.4f reach of the band",
						i, got[i], spec, want[i], gap, pert)
				}
			}
		})
	}
	if ran == 0 {
		t.Skip("no device on this host -- this gate proved nothing")
	}
}

// specPagesWithTheSameAnswer is TestPagingDoesNotChangeTheAnswer's arm for a
// prediction block: on the CPU device, under a page budget of two pages the
// trunk and the block share, the block's page is evicted and read again
// between rounds, and the tokens are plain greedy decode's with every page
// resident, exactly.
func specPagesWithTheSameAnswer(t *testing.T, name, path string) {
	n := min(specTokens(), 48)
	m, io := openSpecModel(t, path, WithKVF16(false))
	defer m.Close()
	prompt := m.Vocab.Encode(specPrompts()[1], true)
	want := plainGreedy(t, m, prompt, n, nil, io...)
	paged := append(append([]Option(nil), io...), WithPageBudget(sched.Bytes(2*m.PageSize())))
	oracle := oracleFor(name, want)
	r := newSpecRun(t, m, paged, prompt, n, nil, oracle)
	defer r.close()
	r.to(t, n)
	if i := firstDiff(r.out[:n], want); i >= 0 {
		t.Fatalf("paged to two pages, token %d is %d where every page resident says %d", i, r.out[i], want[i])
	}
	_, in, out := m.PageStats(r.st.fr)
	if out == 0 || in <= int64(m.Cfg.NLayer+1) {
		t.Fatalf("a budget of two pages read %d pages and evicted %d: nothing paged", in, out)
	}
	st := r.sp.Stats()
	specRan(t, "paged to two pages", draftsAgree(name, oracle), st.Drafted, st.Accepted)
}

// specEntryDoesNotAllocate is TestDecodeDoesNotAllocate's arm for a
// prediction block: a warm draft row's entry makes no heap allocation, on
// the card and on the CPU device.
func specEntryDoesNotAllocate(t *testing.T, name, path string) {
	m, io := openSpecModel(t, path, WithKVF16(false))
	defer m.Close()
	prompt := m.Vocab.Encode(specPrompts()[0], true)
	measure := func(t *testing.T, r *specRun, wantCard bool) {
		t.Helper()
		sp, d := r.sp, r.sp.Draft()
		w := m.Cfg.Streams() * m.Cfg.NEmbd
		x := make([]float32, w)
		toks := []int32{r.out[len(r.out)-1]}
		sp.ze = grow32(sp.ze, w)
		run := func() {
			if wantCard {
				if !d.deviceEntry(sp.ze[:w], x, toks, 1) {
					t.Fatal("the card declined the prediction block's entry")
				}
				return
			}
			if _, err := d.pageIn(sp.mli); err != nil {
				t.Fatal(err)
			}
			if err := sp.cpuEntry(toks, x, 1); err != nil {
				t.Fatal(err)
			}
		}
		defer d.fr.Enter()()
		run()
		if a := testing.AllocsPerRun(50, run); a != 0 {
			t.Fatalf("a warm entry row allocates %.1f times (card %v)", a, wantCard)
		}
	}
	t.Run("cpu", func(t *testing.T) {
		r := newSpecRun(t, m, io, prompt, 64, nil, nil)
		defer r.close()
		r.to(t, 8)
		measure(t, r, false)
	})
	for _, spec := range testdevices.Specs("cuda:0", "vulkan:0", "metal") {
		t.Run(spec, func(t *testing.T) {
			g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff)}, testTierOpts(t)...)...)
			if err != nil || g == nil {
				noDevice(t, spec, err)
			}
			defer g.Close()
			r := newSpecRun(t, m, io, prompt, 64, g, nil)
			r.to(t, 8)
			measure(t, r, true)
			r.close()
			t.Run("round", func(t *testing.T) { specRoundAllocs(t, m, io, name, prompt, g, specFaultNone) })
			// The violation: a round that allocates its returned tokens, as
			// every round once did, must read red -- the window runs the
			// round's own code.
			t.Run("round-violation", func(t *testing.T) {
				if w := specRoundAllocs(t, m, io, name, prompt, g, faultAllocRound); w.engine == 0 {
					t.Fatal("a round allocating its tokens read zero allocations: the window does not run the round")
				}
			})
		})
	}
	t.Run("cpu/round", func(t *testing.T) { specRoundAllocs(t, m, io, name, prompt, nil, specFaultNone) })
}

// specRoundAllocs holds a warm speculation round -- the drafts, the
// verification, the acceptance, the rollback and the catch-up -- at zero
// engine allocations, on the card g or the CPU device (g nil). The drafts
// are plain greedy's tokens on a fixture (oracleFor), every oracleCorrupt-th
// one wrong, so rounds accept all, some and none. The window stays inside one
// of the card's score grains past the first (decodeAllocs). With fault set it
// only measures: the caller judges the count.
func specRoundAllocs(t *testing.T, m *model.Model, io []Option, name string, prompt []int32, g *gpu.GPU, fault specFault) windowAllocs {
	t.Helper()
	const warm, rounds, n = 160, 12, 256
	var dev device.Card
	if g != nil {
		dev = g
	}
	want := plainGreedy(t, m, prompt, n, dev, io...)
	oracle := oracleFor(name, want)
	r := newSpecRun(t, m, io, prompt, n, dev, oracle)
	defer r.close()
	for r.st.bpos[0] < warm {
		r.to(t, len(r.out)+1)
	}
	if err := prefaultExperts(r.st, r.sp.Draft()); err != nil {
		t.Fatal(err)
	}
	r.sp.fault = fault
	var c0 gpu.Stats
	if g != nil {
		c0 = g.Stats()
	}
	r0, a0 := m.Container.Reads(), r.sp.Stats().Accepted
	toks := 0
	w := countAllocs(func() {
		for range rounds {
			ys, err := r.sp.Next(nil)
			if err != nil {
				t.Fatal(err)
			}
			toks += len(ys)
		}
	})
	if fault != specFaultNone {
		return w
	}
	captures := 0
	if g != nil {
		captures = g.Stats().Captures - c0.Captures
	}
	acc := r.sp.Stats().Accepted - a0
	if draftsAgree(name, oracle) && acc == 0 {
		t.Fatalf("%d rounds accepted no draft: the window never ran an accepting round", rounds)
	}
	allocVerdict(t, fmt.Sprintf("%d rounds, %d tokens, %d drafts accepted, positions to %d", rounds, toks, acc, r.st.bpos[0]),
		w, rounds, m.Container.Reads()-r0, captures)
	return w
}
