package engine

import (
	"os"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// hostMisses prices a step's missed expert pages so the host runs them,
// whatever the step's rows.
func hostMisses() gpu.Option { return gpu.WithMissRates(1e3, 1e12) }

// uploadMisses prices them so the card is sent them.
func uploadMisses() gpu.Option { return gpu.WithMissRates(1e12, 1e3) }

// TestMissesFollowTheMeasuredCost: a step whose selection misses the card's
// page space uploads the missed pages or runs them on the host where they
// are, whichever the rates price lower (devTier.missUploads): the union of
// the misses at the upload rate against each row's misses at the host's.
// synth-hf-ergo, every block on the card, its experts streamed through a
// space of one selection a block, the rates handed in by option: with a
// high upload rate every step that misses uploads, the prompt's (several
// rows a call) and the decode's (one row) alike, and none runs on the
// host; with a low one every step that misses runs its misses on the
// host, the prompt's (several rows a call, each row's split its own) and
// the decode's alike, but those of a block whose space holds no page to
// stand in for a miss, counted as not offered (Stats.MissUnoffered). Each
// count is per phase (Stats.MissUploads, MissHosted). The prompt's logits
// and each teacher-forced token's are within the card's band of the CPU's
// and their greedy ids equal, both ways.
//
// VIOLATION SIGNATURE. The rates read the other way round
// (JITLLM_COST_VIOLATION=1, the arms' rates swapped): each arm's counts
// fail.
func TestMissesFollowTheMeasuredCost(t *testing.T) {
	path := jlmOf(t, testmodels.Path("synth-hf-ergo"))
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) { missesFollowTheCost(t, path, spec) })
	}
}

func missesFollowTheCost(t *testing.T, path, spec string) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if k, e, mix := m.Cfg.NExpertUsed, m.Cfg.NExpert, mixtureBlocks(m); k < 2 || e <= k || mix < 2 {
		t.Fatalf("the fixture routes %d of %d experts over %d mixture blocks; the gate needs a selection of two or more, fewer than the experts, over two blocks", k, e, mix)
	}
	prompt := []int32{2, 7, 11, 19, 23, 31, 37, 43, 47, 53, 59, 61}
	ids := []int32{1, 5, 9, 13, 17, 21, 25, 29}
	maxSeq := len(prompt) + len(ids) + 8
	cpu := func() costLogits {
		s := testInstance(t, m, maxSeq, WithKVF16(false))
		defer s.Close()
		return costRun(t, s, prompt, ids, nil)
	}()
	up, host := uploadMisses(), hostMisses()
	if os.Getenv("JITLLM_COST_VIOLATION") == "1" {
		up, host = host, up
	}
	for _, arm := range []struct {
		name  string
		rates gpu.Option
		up    bool
	}{{"upload-cheaper", up, true}, {"host-cheaper", host, false}} {
		t.Run(arm.name, func(t *testing.T) {
			g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), arm.rates}, streamedSpace(splitSlots(m))...)...)
			if err != nil || g == nil {
				noDevice(t, spec, err)
			}
			defer g.Close()
			s := testInstance(t, m, maxSeq, WithKVF16(false))
			defer s.Close()
			if err := s.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			mix := mixtureBlocks(m)
			if st := g.Stats(); s.GPULayers() != m.Cfg.NLayer || st.Streaming != mix || st.SpaceBlocks != mix {
				t.Fatalf("%d of %d blocks on %s, %d of %d mixture blocks streaming, %d in the space: the configuration under test was not selected (%s)",
					s.GPULayers(), m.Cfg.NLayer, spec, st.Streaming, mix, st.SpaceBlocks, declinesOf(st))
			}
			var at [3]gpu.Stats
			at[0] = g.Stats()
			got := costRun(t, s, prompt, ids, func(p int) { at[p] = g.Stats() })
			a := at[2]
			for p, name := range []string{"decode", "prompt"} {
				b, e := at[1], at[2]
				if p == 1 {
					b, e = at[0], at[1]
				}
				ups, hosted, unoff := e.MissUploads[p]-b.MissUploads[p], e.MissHosted[p]-b.MissHosted[p], e.MissUnoffered[p]-b.MissUnoffered[p]
				t.Logf("%s: %d steps uploaded their misses, %d ran them on the host, %d uploaded where the host was not offered", name, ups, hosted, unoff)
				switch {
				case arm.up && (ups == 0 || hosted != 0 || unoff != 0):
					t.Fatalf("%s, the upload the cheaper: %d steps uploaded, %d ran on the host", name, ups, hosted)
				case !arm.up && (hosted == 0 || ups != unoff):
					t.Fatalf("%s, the host the cheaper: %d steps ran on the host, %d uploaded of which %d for want of a page to stand in", name, hosted, ups, unoff)
				}
			}
			upRate, hostRate := a.MissRates(1)
			t.Logf("measured beside the rates given: upload %.3g B/s, host %.3g B/s", upRate, hostRate)
			if gid, cid := Greedy(got.pre), Greedy(cpu.pre); gid != cid {
				t.Fatalf("the prompt: the card's greedy id %d, the CPU's %d", gid, cid)
			}
			if e := logitNMSE(got.pre, cpu.pre); !(e <= cardBand) {
				t.Fatalf("the prompt: the card's logits %.3e NMSE from the CPU's (bound %.0e)", e, cardBand)
			}
			for p := range ids {
				if gid, cid := Greedy(got.toks[p]), Greedy(cpu.toks[p]); gid != cid {
					t.Fatalf("token %d: the card's greedy id %d, the CPU's %d", p, gid, cid)
				}
				if e := logitNMSE(got.toks[p], cpu.toks[p]); !(e <= cardBand) {
					t.Fatalf("token %d: the card's logits %.3e NMSE from the CPU's (bound %.0e)", p, e, cardBand)
				}
			}
		})
	}
}

// costLogits is a prompt's last logits and each teacher-forced token's.
type costLogits struct {
	pre  []float32
	toks [][]float32
}

// costRun is costLogits on s; mark, where set, is called with 1 after the
// prompt and 2 after the tokens.
func costRun(t *testing.T, s *Instance, prompt, ids []int32, mark func(int)) (r costLogits) {
	t.Helper()
	// In two calls: a block's first call finds none of its pages in the space
	// to stand in for a miss, so only the second can run its misses on the host.
	half := len(prompt) / 2
	if _, err := s.Prefill(prompt[:half]); err != nil {
		t.Fatalf("the prompt: %v", err)
	}
	l, err := s.Prefill(prompt[half:])
	if err != nil {
		t.Fatalf("the prompt: %v", err)
	}
	r.pre = append([]float32(nil), l...)
	if mark != nil {
		mark(1)
	}
	for p, id := range ids {
		l, err := s.Forward(id)
		if err != nil {
			t.Fatalf("token %d: %v", p, err)
		}
		r.toks = append(r.toks, append([]float32(nil), l...))
	}
	if mark != nil {
		mark(2)
	}
	return r
}
