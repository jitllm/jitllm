package engine

import (
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestSplitSpreadDoesNotChangeTheAnswer decodes teacher-forced with every
// block and the head the composer's on one device, with the workgroup split as
// it ships and spread at 32, 64, 128 and 256 threads (gpu.WithSplitSpread);
// 32 is one Apple SIMD group or CUDA warp, narrow enough that stories260K's
// launches narrow on any card stating its units. A spread
// narrows the workgroups and keeps the segments, so the logits are the shipped
// tier's bit for bit at every step; Stats.ComposedSpread is the selection
// check, the shipped arm reaching none and a spread arm some. The violation,
// the spread arm with every split's last segment dropped, must move them.
func TestSplitSpreadDoesNotChangeTheAnswer(t *testing.T) {
	parts := device.ComposedBlock | device.ComposedHead
	narrowed, ran, unitless := 0, 0, 0
	files := []string{"stories260K.gguf", "Qwen3-0.6B-Q8_0.gguf", "Qwen3.5-0.8B-f16.gguf"}
	// JITLLM_SPREAD_MODEL names a converted container (a file name in the model
	// directory, or a path): Qwen4-35B-A3B, whose hyper-connection launches
	// are the ones the spread is for, is too large for the default list.
	if v := os.Getenv("JITLLM_SPREAD_MODEL"); v != "" {
		files = append(files, v)
	}
	for _, file := range files {
		t.Run(file, func(t *testing.T) {
			path := file
			if !strings.Contains(file, "/") {
				path = testmodels.Path(file)
			}
			if _, err := os.Stat(path); err != nil {
				testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS)", path)
			}
			if !strings.HasSuffix(path, jlm.Ext) {
				path = jlmOf(t, path)
			}
			m, err := model.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			ids := m.Vocab.Encode("The capital of France is", true)
			toks := make([]int32, 48)
			for i := range toks {
				toks[i] = int32((int(ids[i%len(ids)])*7 + i) % m.Vocab.Size())
			}
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					if !statesItsUnits(t, dev) {
						unitless++
						t.Skipf("LOUD SKIP -- NOT A PASS: %s states no multiprocessors (core Vulkan states none; "+
							"VK_NV_shader_sm_builtins or VK_AMD_shader_core_properties would), so a spread narrows "+
							"nothing on it and a split that sums wrong cannot be told from one that does not", dev)
					}
					want, st0, _ := composedDecode(t, m, nil, dev, ids, toks, parts, true, false)
					ran++
					if st0.ComposedSpread != 0 {
						t.Fatalf("the shipped arm narrowed %d launches", st0.ComposedSpread)
					}
					for _, n := range []int{32, 64, 128, 256} {
						got, st, _ := composedDecode(t, m, nil, dev, ids, toks, parts, true, false, gpu.WithSplitSpread(n))
						if nb, d := st.ServedPart(device.ComposedBlock); nb < len(toks)*m.Cfg.NLayer || d != 0 {
							t.Fatalf("spread %d: the composer served %d block steps and declined %d, want %d or more", n, nb, d, len(toks)*m.Cfg.NLayer)
						}
						narrowed += st.ComposedSpread
						for i := range want {
							if !slices.Equal(got[i], want[i]) {
								t.Fatalf("spread %d, step %d: the logits are not the shipped tier's (NMSE %.3g)", n, i, logitNMSE(got[i], want[i]))
							}
						}
						t.Logf("spread %d: %d launches narrowed, %d steps bit for bit", n, st.ComposedSpread, len(want))
					}
					cut, _, _ := composedDecode(t, m, nil, dev, ids, toks, parts, true, false, gpu.WithSplitSpread(32), gpu.WithSplitFault(true))
					moved := 0
					for i := range want {
						if !slices.Equal(cut[i], want[i]) {
							moved++
						}
					}
					if moved == 0 {
						t.Fatal("with every split's last segment dropped the logits are the shipped tier's at every step: the gate cannot see a split that sums wrong")
					}
				})
			}
		})
	}
	switch {
	case ran == 0 && unitless > 0:
		t.Skip("LOUD SKIP -- NOT A PASS: every device here states no multiprocessors, which a spread narrows nothing on")
	case ran == 0:
		nothingRan(t, "no model decoded on any device, so no arm was compared")
	case narrowed == 0:
		t.Fatal("no model narrowed a launch under spread: every arm compared the shipped tier with itself")
	}
}
