package engine

import (
	"os"
	"strconv"
	"testing"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestAFullCardSpillsABlockOntoTheNextOne runs a prompt whose history outgrows
// the first card of two, and demands the first card hand its highest block to
// the second (Instance.Spills) instead of demoting the model -- with the tokens
// the host produces. With only the first card full the second has room; with
// both full the block comes home (a relocation).
//
// "Full" is measured, not guessed: a first placement, fill-first, shows what
// each card holds, and the run caps each card at that plus a MiB, which the growth past
// the 2048 positions a device reserves (tier initKVCap) cannot fit in. A budget
// picked by hand left whatever room placement's rounding happened to leave,
// and on some budgets that held the growth and nothing spilled.
//
// The two devices are two cards (distinctCards); one card under two backends
// is TestOneCardUnderTwoBackendsSpillsAndRelocates.
func TestAFullCardSpillsABlockOntoTheNextOne(t *testing.T) {
	fullCardSpills(t, testdevices.Take(t, 2, "cuda:0,cuda:1"), distinctCards, false)
}

// fullCardSpills is the spill gate over devs; card holds the opened tier to
// the cards the caller means. onePool says devs are one card's devices,
// spending one pool, which is the largest of its devices' caps: the
// relocate arm sizes it at what both hold, the last device's cap raised to
// the sum. At the larger cap alone the pool is short of what both hold
// placed, its blocks stream from the start, and paging them absorbs the
// history: nothing comes home, and the arm measured paging.
func fullCardSpills(t *testing.T, devs []string, card func(testing.TB, *gpu.GPU), onePool bool) {
	p := jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.jlm"))
	if _, err := os.Stat(p); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", err)
	}
	m, err := model.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	var prompt []int32
	for len(prompt) < 2600 { // past the 2048 positions a device reserves (tier initKVCap)
		prompt = append(prompt, m.Vocab.Encode("The capital of France is Paris. Water boils at 100 degrees. ", false)...)
	}
	const gen = 8
	// formed counts what the CPU device composed while the tokens ran: a
	// spill moves a block between cards and composes nothing on the way.
	formed := 0
	run := func(t *testing.T, g *gpu.GPU) (*Instance, []int32) {
		st := testInstance(t, m, len(prompt)+gen+1)
		if g != nil {
			st.SetDevice(g)
		}
		lg, err := st.Prefill(prompt)
		if err != nil {
			t.Fatal(err)
		}
		before := append([]int(nil), st.Account(device.CPU).Forms...)
		out := []int32{Greedy(lg)}
		for len(out) < gen {
			next, err := st.ForwardGreedy(out[len(out)-1])
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, next)
		}
		formed = 0
		for li, n := range st.Account(device.CPU).Forms {
			if li < len(before) {
				n -= before[li]
			}
			formed += n
		}
		return st, out
	}
	host, want := run(t, nil)
	host.Close()
	// The first card is capped so the second takes blocks too (chosen with
	// JITLLM_SPILL_BUDGET).
	first := spillBudget(380_000_000)
	// open opens the two cards, capping the ones caps names.
	open := func(t *testing.T, caps map[string]uint64) *gpu.GPU {
		spec := ""
		for _, name := range devs {
			if spec != "" {
				spec += ","
			}
			spec += name
			if b := caps[name]; b > 0 {
				spec += "=" + strconv.FormatUint(b, 10)
			}
		}
		// Fill-first: the proportional plan leaves every card room for the
		// batched prefill's scratch, far more than this history grows by.
		// openGPU's step width adds forms and rows the caps have no room for.
		d, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff),
			gpu.WithConfig(func(c *gpu.Config) { c.FillFirst = true }), noStepWidth())
		if err != nil || d == nil || len(d.Placed()) != 2 {
			if d != nil {
				d.Close()
			}
			return nil
		}
		card(t, d)
		return d
	}
	// What each card holds once placed; the arms cap them there.
	probe := open(t, map[string]uint64{devs[0]: first})
	if probe == nil {
		t.Skip("no two devices -- this gate proved nothing")
	}
	pst := testInstance(t, m, len(prompt)+gen+1)
	if err := pst.SetDevice(probe); err != nil {
		t.Fatal(err)
	}
	held := map[string]uint64{}
	for _, b := range probe.Budgets() {
		held[b.Name] = b.Used + 1<<20
		t.Logf("probe: %s (%s) holds %d of %d, placed %v", b.Name, b.Device, b.Used, b.Limit, probe.Placed())
	}
	pst.Close()
	probe.Close()
	full := held
	if onePool {
		full = map[string]uint64{}
		for i, name := range devs {
			full[name] = held[name]
			if i > 0 {
				full[name] += full[devs[i-1]]
			}
		}
	}
	for _, c := range []struct {
		name         string
		caps         map[string]uint64
		spill, reloc bool
	}{{"spill", map[string]uint64{devs[0]: held[devs[0]]}, true, false}, {"relocate", full, false, true}} {
		t.Run(c.name, func(t *testing.T) {
			g := open(t, c.caps)
			if g == nil {
				t.Skip("no two devices -- this gate proved nothing")
			}
			defer g.Close()
			st, got := run(t, g)
			defer st.Close()
			t.Logf("placed %v, %d spill(s), %d relocation(s), %d demotion(s), %d/%d blocks, %d charge(s) past the pool", g.Placed(),
				st.Spills(), st.Relocations(), st.DeviceDemotions(), st.GPULayers(), m.Cfg.NLayer, g.Stats().PoolOver)
			if over := g.Stats().PoolOver; over != 0 {
				t.Fatalf("%d charge(s) left a pool past its limit", over)
			}
			if c.spill && formed != 0 {
				t.Fatalf("the spill composed %d block(s) on the CPU while the tokens ran", formed)
			}
			if st.DeviceDemotions() != 0 || (c.spill && st.Spills() == 0) || (c.reloc && st.Relocations() == 0) {
				for _, s := range g.DevStats() {
					t.Logf("%s: %d of %d history bytes in its pool, %d page-out(s), %d KV eviction(s), %d KV growth(s)",
						s.Device, s.KVBytes, s.KVPoolBytes, s.PageOuts, s.KVEvictions, s.KVGrows)
				}
				t.Fatalf("want spill %v, relocation %v and no demotion: %d spill(s), %d relocation(s), %d demotion(s) (%s)",
					c.spill, c.reloc, st.Spills(), st.Relocations(), st.DeviceDemotions(), g.Err())
			}
			for j := range want {
				if got[j] == want[j] {
					continue
				}
				if gap := hostGap(t, m, prompt, want[:j], want[j], got[j]); gap > batchTie {
					t.Fatalf("token %d: device %d, host %d, %.4f apart\ngot  %v\nwant %v", j, got[j], want[j], gap, got, want)
				}
				t.Logf("token %d: a tie, not compared past it", j)
				break
			}
		})
	}
}

// spillBudget is def, or JITLLM_SPILL_BUDGET to re-derive the choice on other
// hardware.
func spillBudget(def uint64) uint64 {
	if v, err := strconv.ParseUint(os.Getenv("JITLLM_SPILL_BUDGET"), 10, 64); err == nil {
		return v
	}
	return def
}
