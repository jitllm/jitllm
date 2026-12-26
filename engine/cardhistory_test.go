package engine

import (
	"os"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// cardHistoryModel is the hybrid these gates run: synth-qwen4exp, whose
// blocks are linear, attention, linear, attention -- two geometries over
// four blocks, which is the 40-block shape (every fourth block attends) at a
// size a gate can run. Its attention selects (QSA with an indexer), so the
// attending blocks' scratch set is a set of its own (geoIndexKey).
const cardHistoryModel = "synth-qwen4exp.gguf"

// openCardHistory opens the hybrid and a card with its history page pinned to
// the pool's smallest, so a context of a few pages grows by more than one.
func openCardHistory(t *testing.T, dev string) (*model.Model, *gpu.GPU) {
	t.Helper()
	p := testmodels.Path(cardHistoryModel)
	if !fileExists(p) {
		testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS)", p)
	}
	m, err := model.Open(jlmOf(t, p))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	opts := append([]gpu.Option{
		gpu.WithDevices(dev),
		gpu.WithDeviceTune(gpu.TuneOff),
		gpu.WithConfig(func(c *gpu.Config) { c.KVPage = 64 }),
	}, testTierOpts(t)...)
	g, err := openGPU(t, opts...)
	if err != nil || g == nil {
		noDevice(t, dev, err)
	}
	t.Cleanup(func() { g.Close() })
	return m, g
}

// attendingBlocks is how many of the model's blocks hold an attention
// history: the ones that are not recurrent.
func attendingBlocks(m *model.Model) int {
	n := 0
	for li := 0; li < m.Cfg.NLayer; li++ {
		if !m.Cfg.LayerKind(li).Recurrent() {
			n++
		}
	}
	return n
}

// TestACardHoldsTheHistoryOfTheBlocksItRuns pins what a card's history
// figure means. gpu.Stats.KVBytes is what the SESSIONS hold there;
// KVPoolBytes is the pool reserved for them, and the two are not the same
// number. A card's text history is paged (devTier.pagedPlan, which initKVCap
// turns on for every text plan) and a paged history's pages belong to a
// sequence, taken as that sequence's rows are written -- so with every block
// placed and no row written yet the pool is charged and the sessions hold
// nothing, and once the rows are there the card holds the attending blocks'
// history and it grows with the positions.
//
// The gate exists because the first figure was read as the second: a
// 40-block model with every block on four cards and nothing on the CPU
// reported zero history on every card, over three contexts, and the figure
// had been read at placement -- before a token ran -- where it is zero by
// construction. A counter that read zero because nothing had written it is
// not evidence (RULE 10), so both readings are gated here, and the arm that
// makes the gate discriminate is the one that offers the card no block at
// all: without it "the card holds the history" and "the counter counts
// anything a session does" are the same pass.
func TestACardHoldsTheHistoryOfTheBlocksItRuns(t *testing.T) {
	devs := stepDevices()
	if len(devs) == 0 {
		t.Fatal("no card listed (JITLLM_TEST_DEVICES): the gate holds a card's history")
	}
	const nctx, half = 192, 96
	// Two history types a card pages. The default on this fixture is f32,
	// and kvPoolOf reads "none for a history of floats": that names the row
	// PACKING and is not an absence, a float history takes pool layers of its
	// own, so the default arm is already the float one. The second arm asks
	// for binary16 -- the type a card narrows its rows to -- and checks the
	// instance selected it, because two arms at one history type are one arm
	// run twice.
	types := []struct {
		name  string
		opts  []Option
		want  model.KVType
		asked bool
	}{
		{"default", nil, 0, false},
		{"f16", []Option{WithKVF16(true)}, model.KVF16, true},
	}
	for _, dev := range devs {
		t.Run(dev, func(t *testing.T) {
			for _, kt := range types {
				t.Run(kt.name, func(t *testing.T) {
					m, g := openCardHistory(t, dev)
					if attendingBlocks(m) == 0 || attendingBlocks(m) == m.Cfg.NLayer {
						t.Fatalf("%s has %d attending block(s) of %d: the gate wants a hybrid, so that "+
							"a card holding every block still holds history for only some of them",
							cardHistoryModel, attendingBlocks(m), m.Cfg.NLayer)
					}
					s := testInstance(t, m, nctx, kt.opts...)
					defer s.Close()
					s.SetDeviceFallback(false)
					if err := s.SetDevice(g); err != nil {
						t.Fatal(err)
					}
					if s.GPULayers() != m.Cfg.NLayer {
						t.Fatalf("%s took %d of %d blocks: %s", dev, s.GPULayers(), m.Cfg.NLayer, g.Err())
					}
					// The arm's configuration was selected: two arms holding
					// the same history type are one arm run twice.
					t.Logf("history type %v", s.KVType())
					if kt.asked && s.KVType() != kt.want {
						t.Fatalf("a %v history was asked for and %v selected", kt.want, s.KVType())
					}
					// What the load banner reads: every block placed, no row
					// written.
					placed := g.Stats()
					t.Logf("placed: pool %d B, held %d B", placed.KVPoolBytes, placed.KVBytes)
					if placed.KVPoolBytes == 0 {
						t.Fatalf("%s charged no history pool with every block placed: the gate's two "+
							"figures are the same number and it cannot tell them apart", dev)
					}
					if placed.KVBytes != 0 {
						t.Fatalf("%s holds %d B of session history before a row was written: "+
							"a paged history's pages are taken as a sequence writes its rows",
							dev, placed.KVBytes)
					}
					for i := 0; i < half; i++ {
						if _, err := s.Forward(int32(1000 + i*7)); err != nil {
							t.Fatal(err)
						}
					}
					mid := g.Stats().KVBytes
					for i := half; i < nctx-1; i++ {
						if _, err := s.Forward(int32(1000 + i*7)); err != nil {
							t.Fatal(err)
						}
					}
					full := g.Stats()
					t.Logf("%d position(s): held %d B; %d position(s): held %d B of a %d B pool, "+
						"%d page(s) in host memory; %d session decline(s), %d over budget",
						half, mid, nctx-1, full.KVBytes, full.KVPoolBytes, full.KVHomePages,
						full.SessionDeclines, full.Declined)
					if mid == 0 {
						t.Fatalf("%s holds no session history after %d positions with every block on it: "+
							"the blocks are on the card and their history is not", dev, half)
					}
					if full.KVBytes <= mid {
						t.Errorf("%s held %d B at %d positions and %d B at %d: a history that does not "+
							"grow with the context is not the session's history", dev, mid, half, full.KVBytes, nctx-1)
					}
					if full.KVBytes > full.KVPoolBytes {
						t.Errorf("%s holds %d B of a %d B pool: what the sessions hold is part of the pool",
							dev, full.KVBytes, full.KVPoolBytes)
					}
					if full.KVHomePages != 0 {
						t.Errorf("%s sent %d page(s) of a %d-position history to host memory with room "+
							"to spare: HistoryRoom makes room for a history that outgrows its card, "+
							"and this one did not", dev, full.KVHomePages, nctx-1)
					}
				})
			}
			// The discriminating arm: the same card, the same positions, no
			// block offered to it. A counter that reads the same here reads
			// something other than this card's history.
			t.Run("no-block", func(t *testing.T) {
				m2, g2 := openCardHistory(t, dev)
				s2 := testInstance(t, m2, nctx)
				defer s2.Close()
				if err := s2.SetDeviceLayers(g2, 0); err != nil {
					t.Fatal(err)
				}
				if s2.GPULayers() != 0 {
					t.Fatalf("%s took %d block(s) when it was offered none", dev, s2.GPULayers())
				}
				for i := 0; i < nctx-1; i++ {
					if _, err := s2.Forward(int32(1000 + i*7)); err != nil {
						t.Fatal(err)
					}
				}
				st := g2.Stats()
				t.Logf("no block on the card: held %d B of a %d B pool", st.KVBytes, st.KVPoolBytes)
				if st.KVBytes != 0 {
					t.Fatalf("%s holds %d B of history with no block on it", dev, st.KVBytes)
				}
			})
		})
	}
}

// TestASetChangeIsNotADeviceChange pins what gpu.GPU.Crossings counts. A
// device holds one contiguous run of blocks (prepLayer), so a token crosses
// a device boundary at most (devices - 1) times; runsInto cuts a run at a
// change of SCRATCH SET as well, which a hybrid attending at one geometry
// and recurring at another does at every other block. Crossings was
// (runs - 1) and counted those as device changes: this hybrid's four blocks
// on ONE card read "3 device change(s) per token: the residual stream comes
// home and goes out again at each one", with no second device in the run,
// and the 40-block shape read 20. The set boundaries are real submissions
// (SetChanges) and cost a submission each unless the runs chain (chain.go),
// so they are counted -- apart.
func TestASetChangeIsNotADeviceChange(t *testing.T) {
	devs := stepDevices()
	if len(devs) == 0 {
		t.Fatal("no card listed (JITLLM_TEST_DEVICES): the gate places a hybrid's blocks on a card")
	}
	for _, dev := range devs {
		t.Run(dev, func(t *testing.T) {
			const nctx = 64
			m, g := openCardHistory(t, dev)
			s := testInstance(t, m, nctx)
			defer s.Close()
			s.SetDeviceFallback(false)
			if err := s.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			if s.GPULayers() != m.Cfg.NLayer {
				t.Fatalf("%s took %d of %d blocks: %s", dev, s.GPULayers(), m.Cfg.NLayer, g.Err())
			}
			if _, err := s.Forward(1000); err != nil {
				t.Fatal(err)
			}
			cross, sets := g.Crossings(), g.SetChanges()
			t.Logf("%d block(s) on one card: %d device change(s), %d scratch-set change(s)",
				m.Cfg.NLayer, cross, sets)
			if cross != 0 {
				t.Errorf("%d device change(s) per token with every block on %s: one device "+
					"cannot be left and returned to", cross, dev)
			}
			// The violation this gate is for: the set boundaries exist, so a
			// counter that reads zero here is not telling the two apart --
			// it has stopped counting instead of started distinguishing.
			if sets == 0 {
				t.Fatalf("%s reports no scratch-set change over %d blocks of a model that "+
					"alternates linear and attention: the gate cannot see the boundaries it "+
					"is about", dev, m.Cfg.NLayer)
			}
			// And every set boundary is accounted for: the runs chained, or
			// the call named what declined the chain. A declined chain costs
			// a submission per run with the residual read back between them
			// -- a change of device's cost paid on one card -- so "it
			// chained" and "nothing was ever attempted" must not be the same
			// zero (RULE 10).
			st := g.Stats()
			why := map[string]int{}
			declines := 0
			for i, n := range st.ChainDeclines {
				if n > 0 {
					why[gpu.ChainDeclineName(i)], declines = n, declines+n
				}
			}
			t.Logf("%d chained submission(s) over %d run(s); declined %v", st.Chains, st.ChainRuns, why)
			if st.Chains == 0 && declines == 0 {
				t.Fatalf("%s chained nothing over %d scratch-set change(s) and named no reason: "+
					"a chain declined without a count is a submission per run that no run can report",
					dev, sets)
			}
		})
	}
}

// TestCardHistoryIsBinary16 holds an instance a card serves to the width the
// user decided for a card's history -- binary16 K and V -- whatever width the
// host CPU beside it narrows to by default. Each arm is held to the counter
// that says what it selected: the instance's own format and the card's pool
// (VRAM.KVTyped), and the pool's bytes against the forced-f32 arm's, which
// is the violation of the first -- a card whose history stayed f32 fails the
// pool check, and a history forced to f32 must still read as one. The answers
// differ by the binary16 band and no more.
func TestCardHistoryIsBinary16(t *testing.T) {
	for _, file := range []string{"synth-qwen35moe-hybrid-mtp-q8_0.gguf", "synth-deepseek-lite", "Llama-3.2-1B-Instruct-Q4_K_M.gguf"} {
		t.Run(file, func(t *testing.T) {
			path := testmodels.Path(file)
			if _, err := os.Stat(fixtureSource(path)); err != nil {
				testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS)", path)
			}
			m, err := model.Open(jlmOf(t, path))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			text, err := os.ReadFile("testdata/prompt-28k.txt")
			if err != nil {
				t.Fatal(err)
			}
			ids := m.Vocab.Encode(string(text), true)
			ids = ids[:min(len(ids), 256)]
			toks, _ := trainedToks(t, m, ids, 16)
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					run := func(t *testing.T, force ...Option) ([][]float32, gpu.VRAM, cpudev.KVFmt) {
						g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff), uploadMisses())
						if err != nil || g == nil {
							noDevice(t, dev, err)
						}
						defer g.Close()
						open := func() (device.Layer, error) { return g, nil }
						s := testInstance(t, m, len(ids)+len(toks)+4, append([]Option{WithAttach(open, -1)}, force...)...)
						defer s.Close()
						s.SetDeviceFallback(false)
						if s.GPULayers() != m.Cfg.NLayer {
							t.Fatalf("%d of %d blocks on the card: %s", s.GPULayers(), m.Cfg.NLayer, g.Err())
						}
						l, err := s.Prefill(ids)
						if err != nil {
							t.Fatal(err)
						}
						out := [][]float32{slices.Clone(l)}
						for _, tok := range toks {
							if l, err = s.Forward(tok); err != nil {
								t.Fatal(err)
							}
							out = append(out, slices.Clone(l))
						}
						return out, g.VRAM()[0], s.kvFmt
					}
					got, v, fmtGot := run(t)
					want, vf, fmtF32 := run(t, WithKVType(model.KVF32))
					if fmtF32 != cpudev.KVF32 || vf.KVTyped {
						t.Fatalf("a history forced to f32 reads %v and a narrowed pool %v: the forcing did not reach the card", fmtF32, vf.KVTyped)
					}
					if v.KVLayers == 0 {
						t.Fatalf("the card holds no history pool: the gate proved nothing")
					}
					if fmtGot != cpudev.KVF16 || !v.KVTyped {
						t.Errorf("a card's history is %v and its pool narrowed %v by default, want binary16 whatever the host CPU narrows to", fmtGot, v.KVTyped)
					}
					if v.KVPageBytes*2 > vf.KVPageBytes+vf.KVPageBytes/16 {
						t.Errorf("a binary16 page is %d bytes against f32's %d: the history is not half", v.KVPageBytes, vf.KVPageBytes)
					}
					worst, agree := 0.0, 0
					for i := range want {
						n, _ := nmseOf(got[i], want[i])
						worst = max(worst, n)
						if Greedy(got[i]) == Greedy(want[i]) {
							agree++
						}
					}
					t.Logf("binary16 history against f32 on the card: worst NMSE %.2e, the same greedy token at %d of %d steps, a page %d against %d bytes",
						worst, agree, len(want), v.KVPageBytes, vf.KVPageBytes)
					if !(worst < 1e-2) {
						t.Errorf("the binary16 history moves the logits by an NMSE of %.2e, past the band", worst)
					}
				})
			}
		})
	}
}
