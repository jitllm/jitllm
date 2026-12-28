//go:build jitllmfault

package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestDecodeFollowsACardPromptDiscriminates runs TestDecodeFollowsACardPrompt's
// two arms with each prompt chunk writing its last row's key at the
// position halfway through it (gpu.Faults.SetPagedFault "promptpos"): the
// decode reads a history with one key in the wrong place and none in its
// own. The exact arm must leave the band and the matrix arm its bar of
// selection flips, or the gate cannot see a prompt that writes its history
// wrong.
func TestDecodeFollowsACardPromptDiscriminates(t *testing.T) {
	path := jlmOf(t, testmodels.Path("synth-hf-ergo"))
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) {
			m, err := model.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			for _, exact := range []bool{true, false} {
				var fs gpu.Faults
				rs := decodeAfterACardPrompt(t, m, spec, exact, func() { fs.SetPagedFault("promptpos") }, gpu.WithFaults(&fs))
				fs.SetPagedFault("")
				out := 0
				for _, r := range rs {
					if !r.agrees() {
						out++
					}
				}
				t.Logf("exact %v: %d positions outside the band with the prompt's last rows misplaced", exact, out)
				switch {
				case exact && out == 0:
					t.Fatal("a prompt writing a key at the wrong position left every decode position inside the band: the exact arm cannot see it")
				case !exact && coherentBesideFlips(t, rs) == nil:
					t.Fatal("a prompt writing a key at the wrong position passed the matrix arm's bar: its selection flips hide it")
				}
			}
		})
	}
}
