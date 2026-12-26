package engine

import (
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestInstancesOnATierKeepTheirGraphsAndTheirBytes is the heavy half of the
// instance-cycle gate, on the model JITLLM_CYCLE_MODEL names (a container file
// in JITLLM_MODELS; the 40-block mixture the V100 reproduction ran, whose pool
// grows at the first decoded token), at the depth JITLLM_CYCLE_DEPTH gives
// (8192, an exact multiple of the history's 256-position page). One instance
// after another on one tier, each placed, prefilled to that depth and decoded
// 32 tokens: every cycle must record and replay its steps, refuse its history
// no room, and hold the same bytes by category and the same page space as the
// first. Without the reclaim fix (dropCaches asking room(n-space)) the
// reproduction lost its graphs on one cycle in three; without the ledger
// holding to its figures the page space shrank 30 slots a cycle. The
// reproduction is the six-rep run on one card: jitllm speed -devices cuda -p 1
// -depth 8192 -depth-text <35 KB of prose> -n 32 -r 12 <model>, which prints
// each rep's token account and ledger. Unset, the probe does not run.
func TestInstancesOnATierKeepTheirGraphsAndTheirBytes(t *testing.T) {
	file := os.Getenv("JITLLM_CYCLE_MODEL")
	if file == "" {
		t.Skip("JITLLM_CYCLE_MODEL names no container: the heavy instance-cycle probe does not run")
	}
	depth := 8192
	if n, err := strconv.Atoi(os.Getenv("JITLLM_CYCLE_DEPTH")); err == nil && n > 0 {
		depth = n
	}
	path := testmodels.Path(file)
	if _, err := os.Stat(path); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS)", path)
	}
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	text, err := os.ReadFile("testdata/prompt-28k.txt")
	if err != nil {
		t.Fatal(err)
	}
	ids := m.Vocab.Encode(strings.Repeat(string(text), 1+depth*5/len(text)), true)
	if len(ids) < depth {
		t.Fatalf("%d tokens of text, the depth asks for %d", len(ids), depth)
	}
	ids = ids[:depth]
	toks, _ := trainedToks(t, m, ids, 32)
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
			if err != nil || g == nil {
				noDevice(t, dev, err)
			}
			defer g.Close()
			records := strings.HasPrefix(dev, "cuda") // a backend with no recording has no graph to lose
			var first gpu.VRAM
			for cycle := 1; cycle <= 6; cycle++ {
				s := testInstance(t, m, len(ids)+len(toks)+4)
				s.SetDeviceFallback(false)
				if err := s.SetDevice(g); err != nil {
					t.Fatal(err)
				}
				if _, err := s.Prefill(ids); err != nil {
					t.Fatal(err)
				}
				before := g.Stats()
				for _, tok := range toks {
					if _, err := s.Forward(tok); err != nil {
						t.Fatalf("cycle %d: decoding past the page boundary: %v (%s)", cycle, err, g.Err())
					}
				}
				st, v := g.Stats(), g.VRAM()[0]
				if records && st.Replays == before.Replays || st.GraphsOff != 0 {
					t.Errorf("cycle %d: no graph replayed in the decode (%d captures, graphs off %d: %q), last error %q",
						cycle, st.Captures, st.GraphsOff, st.GraphsOffWhy, st.LastErr)
				}
				if strings.Contains(st.LastErr, "no room for another page of attention history") {
					t.Errorf("cycle %d: a history growth was refused room: %s", cycle, st.LastErr)
				}
				if cycle == 1 {
					first = v
				} else {
					// The page space is sized to the room the card leaves
					// it, so a charge a close did not give back shows as
					// fewer slots, held below; more slots is room cycle 1's
					// placement did not have. Placement moves it by a few
					// slots either way (4798 to 4810 on Qwen4-35B-A3B over
					// twelve cycles), where a leak of 26.6 MiB an instance
					// took 12 or 13 a cycle.
					const slop = 4 << 20
					for i, l := range v.Charged {
						if l.Name == "expert page space" {
							continue
						}
						if l.Bytes > first.Charged[i].Bytes+slop {
							t.Errorf("cycle %d: %q holds %d bytes, cycle 1 held %d: a charge a close did not give back", cycle, l.Name, l.Bytes, first.Charged[i].Bytes)
						}
					}
					if v.ExpertSlots+8 < first.ExpertSlots {
						t.Errorf("cycle %d: the page space holds %d slots, cycle 1 had %d", cycle, v.ExpertSlots, first.ExpertSlots)
					}
				}
				t.Logf("cycle %d: charged %d MiB, page space %d slots, %d replays, %d shrinks", cycle, v.Used>>20, v.ExpertSlots, st.Replays-before.Replays, st.SpaceShrinks)
				s.Close()
			}
		})
	}
}
