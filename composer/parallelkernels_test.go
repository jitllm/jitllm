package composer_test

import (
	"reflect"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
)

// TestKernelsFormedSideBySideAreTheSerialKernels composes the fixture on a
// device whose passes walk their kernels side by side and on one whose
// passes walk them one at a time, and holds every code of one to the other:
// the same kernels, passes and bindings in the same order. The side by side
// registry must have walked a pass so, and the serial one none, or the
// comparison is of one arm with itself.
func TestKernelsFormedSideBySideAreTheSerialKernels(t *testing.T) {
	f := newSynth(t, jlm.TypeF32)
	for _, d := range []composer.Device{
		{Kind: composer.DeviceGPU, GroupShared: 48 << 10, Slots: 80 * 2048, Lanes: 32},
		{Kind: composer.DeviceCPU, Slots: 6, Lanes: 8, ExactDiv: true},
	} {
		par := composer.Default()
		ser := composer.Default().WithSerialKernels(d.Kind)
		for _, rows := range []int{1, 8, 64} {
			s := composer.Step{Rows: rows, Page: 64, Keys: 5}
			pp, err := par.Compose(f, s, func(composer.Part) composer.Device { return d })
			if err != nil {
				t.Fatal(err)
			}
			sp, err := ser.Compose(f, s, func(composer.Part) composer.Device { return d })
			if err != nil {
				t.Fatal(err)
			}
			if len(pp.Parts) != len(sp.Parts) {
				t.Fatalf("device %d at %d rows: %d parts side by side, %d serial", d.Kind, rows, len(pp.Parts), len(sp.Parts))
			}
			codes := 0
			for i := range pp.Parts {
				a, b := pp.Parts[i].Codes, sp.Parts[i].Codes
				if len(a) != len(b) {
					t.Fatalf("device %d at %d rows, part %d: %d codes side by side, %d serial", d.Kind, rows, i, len(a), len(b))
				}
				for j := range a {
					codes++
					if !reflect.DeepEqual(a[j], b[j]) {
						t.Errorf("device %d at %d rows, part %d code %d (%s): side by side and serial differ", d.Kind, rows, i, j, a[j].Name)
					}
				}
			}
			if codes == 0 {
				t.Fatalf("device %d at %d rows formed no code", d.Kind, rows)
			}
		}
		if n := par.ParallelPasses(); n == 0 {
			t.Errorf("device %d: no pass walked its kernels side by side, so nothing was compared", d.Kind)
		}
		if n := ser.ParallelPasses(); n != 0 {
			t.Errorf("device %d: a serial registry walked %d passes side by side", d.Kind, n)
		}
	}
}
