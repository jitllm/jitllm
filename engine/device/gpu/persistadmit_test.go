package gpu

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/backend"
)

// gridStater is a device that states a co-residency limit, as every backend
// does from a documented source: the CUDA occupancy calculator, a Vulkan
// vendor extension's compute-unit count, the IORegistry's core count on Metal.
type gridStater struct {
	*fakeDev
	limit int
}

func (d *gridStater) GridLimit(backend.Kernel) (int, error) { return d.limit, nil }

// TestPersistAdmitsWhatStatesACoResidencyLimit holds persistOK to the DEVICE's
// answer rather than to its API's name.
//
// A grid barrier runs only on a grid the device holds resident at once (RULE
// 13), and backend.GridLimit is where that is asked -- per kernel, refusing by
// name where a device cannot answer, which is the bound persistBuild composes
// against. persistOK sat in front of it testing `API() != "ptx"` and saying
// the device "states no co-residency guarantee (only a CUDA cooperative launch
// does)". Vulkan states one from VK_NV_shader_sm_builtins or
// VK_AMD_shader_core_properties and Metal from the IORegistry, so that
// widened a per-device refusal into a per-API one and declined cards for
// lacking exactly what they state (RULE 11e: an inherited limit rots, and the
// layer that copies it widens it).
//
// Both arms are needed. Admitting alone would pass with every device admitted,
// which is unsafe -- a grid barrier on a device that cannot bound its grid
// never returns. Declining alone would pass with the API test back, since a
// device that states nothing is declined either way. The arm that discriminates
// is a NON-CUDA device that states a limit: it is admitted now and was
// declined before, and no other figure tells the two apart.
func TestPersistAdmitsWhatStatesACoResidencyLimit(t *testing.T) {
	for _, tc := range []struct {
		name        string
		dev         backend.Device
		admit       bool
		statesLimit bool
	}{
		{"cuda states one", &gridStater{fakeDev: &fakeDev{api: "ptx"}, limit: 80}, true, true},
		{"vulkan states one", &gridStater{fakeDev: &fakeDev{api: "spirv"}, limit: 40}, true, true},
		{"metal states one", &gridStater{fakeDev: &fakeDev{api: "msl"}, limit: 10}, true, true},
		{"a device that states none", &fakeDev{api: "spirv"}, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// The arm is the one it says it is: a device meant to state a
			// limit must actually implement the interface that states it,
			// or the case below holds nothing (RULE 10).
			_, states := tc.dev.(backend.GridLimited)
			if states != tc.statesLimit {
				t.Fatalf("this arm is for a device that states a limit=%v and its device states=%v: "+
					"it would not be the case it names", tc.statesLimit, states)
			}
			g := newDevice(&devShared{Config: &Config{}})
			g.dev = tc.dev
			ok, why := g.persistOK()
			if ok != tc.admit {
				t.Errorf("a %s device that states a co-residency limit=%v is admitted=%v, want %v: %q",
					tc.dev.API(), tc.statesLimit, ok, tc.admit, why)
			}
			if ok {
				if why != "" {
					t.Errorf("admitted and still gave a reason: %q", why)
				}
				return
			}
			if why == "" {
				t.Errorf("declined with no reason: a decline names what the device lacks")
			}
			// The reason is the LIMIT's, not the API's: naming only the API
			// is how the refusal came to cover devices that state one.
			if !strings.Contains(why, "co-residency limit") {
				t.Errorf("declined with %q, which does not name the co-residency limit it is about", why)
			}
			if strings.Contains(strings.ToLower(why), "cooperative launch") {
				t.Errorf("declined with %q: that says only CUDA can state a limit, and Vulkan and Metal do", why)
			}
		})
	}
}
