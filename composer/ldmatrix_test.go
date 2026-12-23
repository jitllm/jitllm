package composer_test

import (
	"fmt"
	"os"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ptx"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

func adaDevice() composer.Device {
	return composer.Device{Kind: composer.DeviceGPU, Slots: 46 * 1536, Lanes: 32, Units: 46, Regs: 40, ThreadRegs: 255,
		Shared: 100 << 10, ExactDiv: true, HalfPairs: true, VectorLoads: true, Matrix: [3]int{16, 16, 16}}
}

func TestScratchDump(t *testing.T) {
	dir := os.Getenv("JITLLM_PTX_DUMP")
	if dir == "" {
		t.Skip("scratch")
	}
	for _, target := range []string{"sm_89", "sm_75", "sm_70"} {
		dev := adaDevice()
		off, err := backend.OpenOffline(backend.Target{API: "ptx", Arch: target, Units: 46}, backend.Opts{})
		if err != nil {
			t.Fatal(err)
		}
		dev.Fragment, dev.LdMatrix = backend.Fragment(off), backend.TileLdMatrix(off)
		b := graph.New()
		x := b.In("x", 4096)
		b.Out(b.MatVec(x, jlm.RoleFFNUp, 4096))
		_, codes, err := composer.Default().Form(composer.Request{Graph: b.G,
			Formats: map[jlm.Role]jlm.Type{jlm.RoleFFNUp: jlm.TypeQ4S},
			Step:    composer.Step{Rows: 512, Page: 64, Keys: 1, ActWindow: 32}, Device: dev})
		if err != nil {
			t.Fatal(err)
		}
		for i, c := range codes {
			if c.GPU == nil {
				continue
			}
			src, err := ptx.Lower(c.GPU, target)
			if err != nil {
				t.Fatalf("%s: %v", c.Name, err)
			}
			os.WriteFile(fmt.Sprintf("%s/%s-%d-%s.ptx", dir, target, i, c.Name), []byte(src), 0o644)
			t.Logf("%s %s passes %v group %v", target, c.Name, c.Passes, c.GPU.Group)
		}
	}
}
