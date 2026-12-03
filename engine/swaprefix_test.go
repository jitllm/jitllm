package engine

import (
	"fmt"
	"testing"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// prefixWindowFixtures are the models the prefix-cache window gate runs:
// exaone4's sliding window of 4 beside full layers, and Ergo's window of 8
// beside unrotated full layers.
func prefixWindowFixtures() []string { return []string{"synth-exaone4.gguf", "synth-hf-ergo"} }

// TestPrefixCacheRestoresAWindowedLayer runs the prefix cache on a model with
// windowed layers, on the host and with every block on each device: a prompt
// long enough that the device releases its windowed pages during the prefill
// fills the store, and a second prompt sharing it must restore nearly all of
// the shared part and continue with the tokens of an uncached run.
//
// A windowed layer stores only what its window reached, so its pages are not
// walked from zero: the coverage is the full layers', and restoreWin faults the
// window of the restored length. Each device runs twice. Its pinned arm, split
// tuner off and float tiles, compares the tokens for equality: the uncached run
// prefills the prompt in other chunks than the restored one, and binary16
// tiles round them differently (on a V100 Ergo's restored run lost the
// uncached run's 8e-3 lead at its seventh token; on float tiles the two agree
// bit for bit). Its shipping arm, the device's own tiles and tuner, feeds the
// restored run the uncached run's tokens and holds every step's logits
// coherent with the uncached run's (RULE 11c). The violation walks a windowed
// layer from zero as a full layer is walked (kvCache.walkWindow); on a device,
// where the pages behind the window were never sent home, that restores
// nothing.
func TestPrefixCacheRestoresAWindowedLayer(t *testing.T) {
	type arm struct {
		spec   string
		pinned bool
	}
	arms := []arm{{"", true}}
	for _, spec := range testdevices.Specs("cuda", "vulkan", "metal") {
		arms = append(arms, arm{spec, true}, arm{spec, false})
	}
	for _, fx := range prefixWindowFixtures() {
		t.Run(fx, func(t *testing.T) {
			m, err := model.Open(jlmOf(t, testmodels.Path(fx)))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			// f32: an f16 host cache cannot come home from a device (MigrateKV takes
			// []float32), and then nothing is stored at all.
			const maxSeq, gen = 1024, 12
			shared := make([]int32, 700)
			for i := range shared {
				shared[i] = int32(3 + (i*11)%61)
			}
			first := append(append([]int32{}, shared...), 41, 42, 43)
			second := append(append([]int32{}, shared...), 51, 52, 53, 54, 55)
			for _, a := range arms {
				spec := a.spec
				name := spec
				switch {
				case spec == "":
					name = "host"
				case a.pinned:
					name += "-pinned"
				}
				t.Run(name, func(t *testing.T) {
					var g *gpu.GPU
					if spec != "" {
						opts := []gpu.Option{gpu.WithDevices(spec)}
						if a.pinned {
							opts = append(opts, gpu.WithDeviceTune(gpu.TuneOff),
								gpu.WithConfig(func(c *gpu.Config) { c.NoMMA = true }))
						}
						var err error
						g, err = openGPU(t, append(opts, testTierOpts(t)...)...)
						if err != nil || g == nil {
							noDevice(t, spec, err)
						}
						defer g.Close()
					}
					run := func(st KVStore, p []int32, walk bool, forced []int32) ([]int32, [][]float32, int, uint64) {
						s := testInstance(t, m, maxSeq, WithKVF16(false))
						defer s.Close()
						if g != nil {
							if err := s.SetDevice(g); err != nil {
								t.Fatal(err)
							}
							if s.GPULayers() != m.Cfg.NLayer {
								t.Skipf("CARD TOO SMALL: %d of %d blocks -- this arm proved nothing",
									s.GPULayers(), m.Cfg.NLayer)
							}
						}
						s.kv.walkWindow = walk
						if st != nil {
							s.SetKVStore(st)
							mustKey(t, s, "window/prefix")
						}
						before := 0
						if g != nil {
							before = composedBlockSteps(g)
						}
						lg, err := s.PrefillCached(p)
						if err != nil {
							t.Fatal(err)
						}
						out := make([]int32, 0, gen)
						logits := make([][]float32, 0, gen)
						for i := 0; i < gen; i++ {
							logits = append(logits, append([]float32(nil), lg...))
							id := int32(argmax(lg))
							if forced != nil {
								id = forced[i]
							}
							out = append(out, id)
							if lg, err = s.Forward(id); err != nil {
								t.Fatal(err)
							}
						}
						if g != nil {
							// The decode's steps, and the prompt's last row
							// where it is the one the store left to prefill.
							steps := gen
							if len(p)-s.KVRestored() == 1 {
								steps++
							}
							composedBlocksRan(t, composedOf(m, g), before, steps*s.GPULayers(), g)
						}
						stored, fetched, _ := s.KVPageStats()
						t.Logf("restored %d: %d page(s) stored, %d fetched, %d sync failure(s), %d unmigratable, %d mismatched",
							s.KVRestored(), stored, fetched, s.KVDeviceSyncFailures(), s.KVPrefixUnmigratable(), s.KVStoreMismatches())
						wb := uint64(0)
						for li := range s.kv.layers {
							if s.kv.layers[li].win > 0 {
								wb = max(wb, s.kv.layers[li].bytes())
							}
						}
						return out, logits, s.KVRestored(), wb
					}
					// held is what a restored run's tokens and logits must keep of the
					// uncached run's: its tokens on a pinned arm, and on the shipping
					// arm, fed the uncached run's tokens, logits coherent at every step.
					held := func(want, got []int32, wantL, gotL [][]float32) (bool, string) {
						if a.pinned {
							return equalTokens(want, got), ""
						}
						for i := range wantL {
							if nmse, ok := coherentWithTheHost(wantL[i], gotL[i]); !ok {
								return false, fmt.Sprintf("step %d: NMSE %.2e, argmax %d against the uncached run's %d",
									i, nmse, argmaxID(gotL[i]), argmaxID(wantL[i]))
							}
						}
						return true, ""
					}
					want, wantL, _, _ := run(nil, second, false, nil)
					forced := want
					if a.pinned {
						forced = nil
					}
					st := NewMemStore()
					if _, _, n, _ := run(st, first, false, nil); n != 0 {
						t.Fatalf("the first pass restored %d positions from an empty store", n)
					}
					got, gotL, reused, wb := run(st, second, false, forced)
					floor := len(shared) / 32 * 32
					t.Logf("%d of %d shared positions restored; a windowed layer holds %d host bytes after",
						reused, len(shared), wb)
					if reused < floor || reused > len(shared) {
						t.Fatalf("restored %d positions of a %d-token shared prefix, want at least %d",
							reused, len(shared), floor)
					}
					if a.pinned {
						sameTokens(t, "windowed prefix", want, got)
					} else if ok, why := held(want, got, wantL, gotL); !ok {
						t.Fatalf("windowed prefix on the device's own tiles: the restored run is not coherent with the uncached one at %s", why)
					}
					// The violation, on a fresh store so nothing of the gated run's
					// pages is reused.
					sv := NewMemStore()
					run(sv, first, true, nil)
					bad, badL, badN, _ := run(sv, second, true, forced)
					t.Logf("violation (windowed layers walked from zero): %d restored", badN)
					if ok, _ := held(want, bad, wantL, badL); spec != "" && badN >= floor && ok {
						t.Fatal("walking a windowed layer from zero restored the prefix on a device that released " +
							"its pages: the gate cannot tell the window restore from the full walk")
					}
				})
			}
		})
	}
}
