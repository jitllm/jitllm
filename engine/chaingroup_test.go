package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestEveryRunOnOneCardIsOneSubmission holds the grouped submission path
// against the unchained one. A token whose runs span several cards, or one of
// whose blocks gathers from row tables -- whose ids are read back and rows
// read in mid-block (cutRun), so that run is issued and not recorded -- is not
// one chain, and GPU.chain declines the whole token for either reason. Each
// maximal group of consecutive runs on ONE card still is one, so the residual
// crosses the host once a group instead of once a run.
//
// Qwen4-35B-A3B measures what the decline costs: three linear blocks to one
// attention block over 40, on three cards, with an n-gram row table, is 22
// submissions a token unchained. Grouped it is about 10, and decode read
// 54.93 tok/s against 51.09 with the same 128 greedy tokens byte for byte.
//
// Both halves are gated and neither is enough. Tokens alone would pass with
// the grouping never taken (it is a submission boundary, not arithmetic), so
// the chained arm must report chains -- and chains alone would pass while the
// answer moved. A model that reports no chain fails rather than passing
// quietly, because every figure but Chains reads alike when chainable()
// declines before anything runs (RULE 10).
func TestEveryRunOnOneCardIsOneSubmission(t *testing.T) {
	path := jlmOf(t, testmodels.Path("synth-qwen4exp.gguf"))
	m, err := model.Open(path)
	if err != nil {
		testmodels.Missing(t, "model not present: %v -- this gate proved nothing", err)
	}
	defer m.Close()
	if !m.Cfg.Hybrid() {
		t.Fatalf("%s reports no hybrid layer mix, so its runs share one geometry and nothing would group",
			path)
	}

	ids := []int32{5, 11, 23, 41, 67, 89}
	const gen = 12
	a, b := moveDevices(t)
	devs := a + "," + b

	// A budget that spreads the BLOCKS over both cards with the projection
	// left on the host: headBesideHalf's includes the projection, which on
	// this fixture is 73x a block, so every block fits beside it on one card
	// and nothing groups. The head on the host is also the case the grouping
	// covers, since a group carrying one is left to the per-run path.
	// The blocks are PLACED across the two cards rather than budgeted onto
	// them: a budget is arithmetic over a charge this gate would then have to
	// trust, and a fixture whose projection dwarfs a block fits whole on the
	// first card under any budget that admits the projection. Strict makes a
	// placement that cannot be honoured fail rather than quietly put the
	// blocks where the engine would (RULE 10). The head goes to the host,
	// which is also the case the grouping covers: a group that would ride one
	// is left to the per-run path.
	blocks := map[int]Place{}
	for i := 0; i < int(m.Cfg.NLayer); i++ {
		on := a
		if i >= int(m.Cfg.NLayer)/2 {
			on = b
		}
		blocks[i] = Place{On: on, Pin: true}
	}
	instOpts := []Option{WithPlacement(Placement{Blocks: blocks, Head: &Place{On: device.CPU}, Strict: true})}

	run := func(noChain bool) ([]int32, int, int) {
		t.Helper()
		opts := []gpu.Option{gpu.WithDevices(devs), gpu.WithDeviceTune(gpu.TuneOff)}
		if noChain {
			opts = append(opts, gpu.WithConfig(func(c *gpu.Config) { c.NoChain = true }))
		}
		g, err := openGPU(t, opts...)
		if err != nil || g == nil {
			noDevice(t, devs, err)
		}
		defer g.Close()
		distinctCards(t, g)

		st := testInstance(t, m, len(ids)+gen+1, instOpts...)
		defer st.Close()
		st.SetDeviceLayers(g, -1)
		busy := 0
		for _, n := range g.Placed() {
			if n > 0 {
				busy++
			}
		}
		if busy < 2 {
			t.Skipf("every block landed on one card (%v): a token of runs on two cards is what groups", g.Placed())
		}
		var next int32
		for _, id := range ids {
			if next, err = st.ForwardGreedy(id); err != nil {
				t.Fatal(err)
			}
		}
		out := make([]int32, 0, gen)
		for len(out) < gen {
			out = append(out, next)
			if next, err = st.ForwardGreedy(next); err != nil {
				t.Fatal(err)
			}
		}
		s := g.Stats()
		return out, s.Chains, s.ChainRuns
	}

	got, chains, chainRuns := run(false)
	want, noChains, _ := run(true)

	t.Logf("chained: %v over %d chain(s) of %d run(s); unchained: %v over %d chain(s)",
		got, chains, chainRuns, want, noChains)

	if chains == 0 {
		t.Fatalf("the chained arm ran %d chain(s): its runs were submitted one by one, so this gate held "+
			"nothing -- every figure but Chains reads alike when chainable() declines", chains)
	}
	if chainRuns <= chains {
		t.Errorf("%d chain(s) carried %d run(s): a chain of one run is the per-run path under another name",
			chains, chainRuns)
	}
	if noChains != 0 {
		t.Errorf("the NoChain arm ran %d chain(s), so the two arms are the same arm", noChains)
	}
	if len(got) != len(want) {
		t.Fatalf("chained drew %d token(s) and unchained %d", len(got), len(want))
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("token %d: chained %d, unchained %d -- grouping a card's runs into one submission "+
				"moved the answer\nchained   %v\nunchained %v", i, got[i], want[i], got, want)
		}
	}
}

// TestAChainGrowsItsScratchBeforeReadingIt: a session asking a longer context
// than the card's scratch was built for grows every set's scratch at its first
// token (ensureKVCap), and the growth frees the sets it replaces. A chained
// token that took its sets before growing ran in freed ones, which read a
// capacity of 0: "position 0 is past this device's capacity of 0".
//
// A second instance on the card asks 32 times the first's context and decodes
// past the first's; its tokens chain, every block runs on the card, and it
// draws the tokens the unchained arm draws.
func TestAChainGrowsItsScratchBeforeReadingIt(t *testing.T) {
	path := jlmOf(t, testmodels.Path("synth-qwen4exp.gguf"))
	m, err := model.Open(path)
	if err != nil {
		testmodels.Missing(t, "model not present: %v -- this gate proved nothing", err)
	}
	defer m.Close()
	const short, long, gen = 16, 512, 30
	ids := []int32{5, 11, 23, 41, 67, 89}
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			blocks := map[int]Place{}
			for i := 0; i < int(m.Cfg.NLayer); i++ {
				blocks[i] = Place{On: dev, Pin: true}
			}
			opts := []Option{WithPlacement(Placement{Blocks: blocks, Head: &Place{On: device.CPU}, Strict: true})}
			run := func(noChain bool) ([]int32, int) {
				t.Helper()
				gopts := []gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff)}
				if noChain {
					gopts = append(gopts, gpu.WithConfig(func(c *gpu.Config) { c.NoChain = true }))
				}
				g, err := openGPU(t, gopts...)
				if err != nil || g == nil {
					noDevice(t, dev, err)
				}
				defer g.Close()
				first := testInstance(t, m, short, opts...)
				defer first.Close()
				first.SetDeviceFallback(false)
				if err := first.SetDeviceLayers(g, -1); err != nil {
					t.Fatal(err)
				}
				for _, id := range ids {
					if _, err := first.ForwardGreedy(id); err != nil {
						t.Fatalf("the %d-position instance: %v (%s)", short, err, g.Err())
					}
				}
				second := testInstance(t, m, long, opts...)
				defer second.Close()
				second.SetDeviceFallback(false)
				if err := second.SetDeviceLayers(g, -1); err != nil {
					t.Fatal(err)
				}
				if n := second.GPULayers(); n != int(m.Cfg.NLayer) {
					t.Fatalf("%d of %d blocks on %s", n, m.Cfg.NLayer, dev)
				}
				before := g.Stats().Chains
				var next int32
				for _, id := range ids {
					if next, err = second.ForwardGreedy(id); err != nil {
						t.Fatalf("the %d-position instance's prompt: %v (%s)", long, err, g.Err())
					}
				}
				out := make([]int32, 0, gen)
				for len(out) < gen {
					out = append(out, next)
					if next, err = second.ForwardGreedy(next); err != nil {
						t.Fatalf("the %d-position instance at position %d: %v (%s)", long, len(ids)+len(out), err, g.Err())
					}
				}
				if n := second.GPULayers(); n != int(m.Cfg.NLayer) {
					t.Fatalf("%d of %d blocks on %s after the tokens", n, m.Cfg.NLayer, dev)
				}
				return out, g.Stats().Chains - before
			}
			got, chains := run(false)
			want, unchained := run(true)
			t.Logf("%s: %d tokens past position %d over %d chain(s), the unchained arm %d chain(s)", dev, len(got), short, chains, unchained)
			if chains == 0 {
				t.Fatalf("the chained arm ran no chain: the gate held nothing")
			}
			if unchained != 0 {
				t.Fatalf("the NoChain arm ran %d chain(s): the two arms are one", unchained)
			}
			for i := range got {
				if got[i] != want[i] {
					t.Fatalf("token %d: chained %d, unchained %d\nchained   %v\nunchained %v", i, got[i], want[i], got, want)
				}
			}
		})
	}
}
