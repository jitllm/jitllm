package engine

import (
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestSharedCompositionLetsGoAtLastClose: two models loaded on CPU devices
// of their own, sharing one composition that keeps nothing idle, and the
// first loaded again on a third, which finds every form it asks. Once every
// instance and model is closed, the composition holds no form (its ledger
// and the composer's cache) and no device holds a mapped code (each
// Target's live count), the devices still open.
func TestSharedCompositionLetsGoAtLastClose(t *testing.T) {
	srcs := []string{models()["stories260K"], testmodels.Path("SmolLM2-360M-Instruct-Q8_0.gguf"), models()["stories260K"]}
	comps := cpudev.NewComposers(0)
	type load struct {
		m  *model.Model
		cd *cpudev.CPU
		in *Instance
	}
	var loads []load
	for i, src := range srcs {
		path, ok := existingModel(src)
		if !ok {
			testmodels.Missing(t, "model not present: %s (nor its container)", src)
		}
		m, err := model.Open(jlmOf(t, path))
		if err != nil {
			t.Fatal(err)
		}
		cd, err := OpenCPU(WithComposers(comps))
		if err != nil {
			t.Fatal(err)
		}
		defer cd.Close()
		in := testInstance(t, m, 64, WithCPU(cd))
		formed := execOf(in).Composer().FormedHere()
		n, _ := comps.Kept()
		t.Logf("%s on a device of its own: formed %d forms, the composition holds %d, the device %d live codes",
			filepath.Base(src), formed, n, cd.Target.Live())
		if i == 0 && formed == 0 {
			t.Fatalf("the first model formed nothing: the gate measures no composition")
		}
		if i == 2 && formed != 0 {
			t.Fatalf("%s loaded again beside itself formed %d forms, want 0: the composition is not shared", filepath.Base(src), formed)
		}
		loads = append(loads, load{m, cd, in})
	}
	if n := comps.Cached(); n == 0 {
		t.Fatalf("three models loaded and the composer holds no form: the ledger reads nothing")
	}
	for _, l := range loads {
		if l.cd.Target.Live() == 0 {
			t.Fatalf("a loaded model's device holds no mapped code: the ledger reads nothing")
		}
		l.in.Close()
		l.m.Close()
	}
	if n, idle := comps.Kept(); n != 0 || idle != 0 {
		t.Errorf("every model closed and the composition holds %d forms (%d idle bytes), want none", n, idle)
	}
	if n := comps.Cached(); n != 0 {
		t.Errorf("every model closed and the composer's cache holds %d forms, want none", n)
	}
	for i, l := range loads {
		if n := l.cd.Target.Live(); n != 0 {
			t.Errorf("%s's device holds %d mapped codes with its model closed, want none", filepath.Base(srcs[i]), n)
		}
	}
}
