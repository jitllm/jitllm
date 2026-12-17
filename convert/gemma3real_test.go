package convert

import (
	"fmt"
	"os"
	"reflect"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestGemma3RealConfigMatchesItsGGUF holds the Gemma3ForCausalLM statement to a
// PUBLISHED release rather than a fixture: google/gemma-3-1b-it as its
// safetensors directory against its published GGUF.
//
// The fixture cannot see what this does. transformers 5 writes the rotary
// parameters as a `rope_parameters` object, and every Gemma 3 release on the
// hub carries the pre-5 spelling instead -- a top-level `rope_theta`,
// `rope_local_base_freq` and `rope_scaling`. A statement that reads only the
// object converts every fixture and REFUSES every release, by name, for the
// keys it never read; that is what this gate caught.
//
// The tensors are not compared: the published GGUF is Q4_K_M, so its weights
// are a quantisation of these. What two independent readings of one
// checkpoint's hyperparameters must agree on is every Config field, and the
// GGUF's writer read the same config.json.
func TestGemma3RealConfigMatchesItsGGUF(t *testing.T) {
	dir, gp := testmodels.Path("gemma-3-1b-it-hf"), testmodels.Path("gemma-3-1b-it-Q4_K_M.gguf")
	for _, p := range []string{dir, gp} {
		if _, err := os.Stat(p); err != nil {
			testmodels.Missing(t, "MODEL MISSING: %s (%v) -- this gate proved nothing. Fetch the "+
				"safetensors directory from huggingface.co/unsloth/gemma-3-1b-it", p, err)
		}
	}
	a, b := hfSource(t, dir).Config, ggufSource(t, gp).Config
	ca, cb := reflect.ValueOf(*a), reflect.ValueOf(*b)
	n := 0
	for i := 0; i < ca.NumField(); i++ {
		f := ca.Type().Field(i)
		// Blocks and Front are the stated programs, which the two sides build
		// from the same statement; Generation is the release's own file, which
		// a GGUF carries as keys and a directory as generation_config.json.
		if !f.IsExported() || f.Name == "Blocks" || f.Name == "Front" || f.Name == "Generation" {
			continue
		}
		if x, y := ca.Field(i).Interface(), cb.Field(i).Interface(); !reflect.DeepEqual(x, y) {
			t.Errorf("Config.%s: safetensors %v, gguf %v", f.Name, x, y)
			continue
		}
		n++
	}
	if n == 0 {
		t.Fatal("no field compared -- this gate proved nothing")
	}
	if !t.Failed() {
		t.Logf("%d Config fields agree; L=%d d=%d heads=%d/%d hd=%d window=%d period=%d base=%v/%v",
			n, a.NLayer, a.NEmbd, a.NHead, a.NKVHead, a.HeadDim, a.SWAWindow, a.SWAPeriod,
			fmt.Sprint(a.RopeBase), fmt.Sprint(a.RopeBaseSWA))
	}
}
