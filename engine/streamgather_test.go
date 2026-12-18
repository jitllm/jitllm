package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
)

// TestAStreamedBlockGatheringRowsFillsItsExperts runs synth-qwen4exp, whose
// n-gram block gathers its table's rows and routes a mixture, with every
// block on each device and its experts streamed, with and without an expert
// cache, against the same blocks with their banks resident. Every mixture
// block fills its experts every token, the gathers run, and a decode is the
// resident one bit for bit; a prompt, whose calls a streamed block cuts to
// the rows its pages hold, is the resident one within 1e-5.
func TestAStreamedBlockGatheringRowsFillsItsExperts(t *testing.T) {
	m, _, openOpts := openQ4E(t, "synth-qwen4exp")
	defer m.Close()
	both, moe := 0, 0
	for li := range m.Cfg.NLayer {
		gr := m.Composing().BlockGraph(li)
		if gr == nil || !m.Cfg.MoEAt(li) {
			continue
		}
		moe++
		if len(gr.TableRows([]jlm.Role{jlm.RoleNGramTable})) > 0 {
			both++
		}
	}
	if both == 0 {
		t.Fatal("no block of the fixture both gathers a row table and routes experts")
	}
	ids := []int32{1, 2, 3, 4, 5, 6, 7, 8}
	ran := 0
	for _, spec := range stepDevices() {
		type result struct {
			decode, prompt [][]float32
			fills, rows    int
		}
		run := func(t *testing.T, cfg func(*gpu.Config)) (result, bool) {
			t.Helper()
			g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff), gpu.WithConfig(cfg)},
				testTierOpts(t)...)...)
			if err != nil || g == nil {
				return result{}, false
			}
			defer g.Close()
			var r result
			for _, prompt := range []bool{false, true} {
				st := testInstance(t, m, len(ids)+2, append(append([]Option(nil), openOpts...), WithSplitSelection(false))...)
				st.SetDeviceLayers(g, -1)
				if st.GPULayers() != cardBlocks(m) {
					st.Close()
					t.Fatalf("placed %d of %d blocks: %v %v", st.GPULayers(), cardBlocks(m), st.DeviceDeclines(), g.Err())
				}
				s0 := g.Stats()
				var out [][]float32
				at := 0
				if prompt {
					lg, err := st.Prefill(ids[:6])
					if err != nil {
						st.Close()
						t.Fatal(err)
					}
					out, at = append(out, append([]float32(nil), lg...)), 6
				}
				for _, id := range ids[at:] {
					lg, err := st.Forward(id)
					if err != nil {
						st.Close()
						t.Fatal(err)
					}
					out = append(out, append([]float32(nil), lg...))
				}
				s1 := g.Stats()
				st.Close()
				if prompt {
					r.prompt = out
					continue
				}
				r.decode, r.fills, r.rows = out, s1.StreamFills-s0.StreamFills, s1.TableRowsRead-s0.TableRowsRead
			}
			return r, true
		}
		t.Run(spec, func(t *testing.T) {
			want, ok := run(t, func(c *gpu.Config) {})
			if !ok {
				t.Skipf("%s: not present", spec)
			}
			ran++
			for _, arm := range []struct {
				name string
				cfg  func(*gpu.Config)
			}{
				{"no cache", func(c *gpu.Config) { c.StreamExperts, c.SpacePages = true, -1 }},
				{"expert cache", func(c *gpu.Config) { c.StreamExperts, c.CardHits = true, -1 }},
			} {
				t.Run(arm.name, func(t *testing.T) {
					got, _ := run(t, arm.cfg)
					if got.fills != len(ids)*moe {
						t.Errorf("%d fills over %d tokens of %d mixture blocks, want %d", got.fills, len(ids), moe, len(ids)*moe)
					}
					if got.rows == 0 {
						t.Errorf("no row table's rows gathered")
					}
					for i := range ids {
						for j := range want.decode[i] {
							if got.decode[i][j] != want.decode[i][j] {
								t.Fatalf("token %d: logit %d is %v, resident %v", i, j, got.decode[i][j], want.decode[i][j])
							}
						}
					}
					for i := range want.prompt {
						if e, _ := nmse32(want.prompt[i], got.prompt[i]); !(e < 1e-5) {
							t.Errorf("prompt then decode, logits %d: NMSE %.3e against resident", i, e)
						}
					}
				})
			}
		})
	}
	if ran == 0 {
		t.Fatal("no device ran")
	}
}
