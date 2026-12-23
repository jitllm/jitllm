package engine

import (
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
)

// hyperCodes forms every block of m's decode step on a card stated like a
// V100 under the shipped passes, or under them with the prologue reaching
// past the kernels between a producer and its readers and running a
// producer of threads whole in kernels that read a slice of it (reach), and
// returns each block's launches.
func hyperCodes(t *testing.T, name string, reach bool) [][]composer.Code {
	t.Helper()
	m, _, _ := openQ4E(t, name)
	defer m.Close()
	f := m.Composing()
	r := composer.Default()
	if reach {
		p := r.Profile(composer.DeviceGPU)
		for i, ps := range p.Passes {
			if pr, ok := ps.(composer.Prologue); ok {
				pr.Reach, pr.Redundant = 8, 16
				p.Passes[i] = pr
			}
		}
		r.SetProfile(composer.DeviceGPU, p)
	}
	dev := composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, ExactDiv: true, Regs: 32,
		Shared: 96 << 10, VectorLoads: true, Launch: 1_690_000, Group: 1024}
	var out [][]composer.Code
	for li := range m.Cfg.NLayer {
		g := f.BlockGraph(li)
		if g == nil {
			continue
		}
		formats := map[jlm.Role]jlm.Type{}
		for _, o := range g.Ops {
			for _, w := range o.Weight {
				formats[w.Role] = jlm.TypeF32
				if e, ok := f.Find(w.Role, int32(li), -1); ok && w.Rows > 0 && w.K > 4 {
					formats[w.Role] = e.Type
				}
			}
		}
		gr := *g
		gr.Block = 0
		_, codes, err := r.Form(composer.Request{Graph: &gr, Formats: formats,
			Step:   composer.Step{Rows: 1, Page: 64, Keys: 2048, ActWindow: 32},
			Device: dev})
		if err != nil {
			// A block with a history needs a request laying one out.
			continue
		}
		out = append(out, codes)
	}
	if len(out) == 0 {
		t.Fatalf("no block of %s formed", name)
	}
	return out
}

// TestHyperReadSideIsFewerLaunches holds the hyper-connections' read side to
// the launches the prologue's reach saves: the int8 form of the normed
// streams runs in the workgroups of the matvecs that read it, wherever they
// sit past a kernel that does not touch it, so a block forms in fewer
// launches than with the prologue confined to the kernels after its
// producer. No block forms in more. The reach ships off (Prologue.Reach 0):
// it saves a launch and measured 3% more device time a token on Qwen4.
func TestHyperReadSideIsFewerLaunches(t *testing.T) {
	for _, name := range []string{"synth-qwen4exp", "synth-qwen4exp-fused"} {
		t.Run(name, func(t *testing.T) {
			wide := hyperCodes(t, name, true)
			narrow := hyperCodes(t, name, false)
			saved := 0
			for i := range wide {
				t.Logf("block %d: %d launches, %d with the prologue confined", i, len(wide[i]), len(narrow[i]))
				if len(wide[i]) > len(narrow[i]) {
					t.Errorf("block %d forms in %d launches, more than %d", i, len(wide[i]), len(narrow[i]))
				}
				saved += len(narrow[i]) - len(wide[i])
			}
			if saved == 0 {
				t.Fatalf("no block formed in fewer launches: the prologue's reach was never taken")
			}
		})
	}
}
