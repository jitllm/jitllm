package gpu

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
)

// TestCompileFailureIsDeclined places one block on the fake device twice:
// once where every kernel compiles, the control, and once where the driver
// rejects every kernel it is handed (fakeDev.failCompile). The second block
// is declined, not placed, and LastErr names the compile that failed, so a
// card that cannot build a block's code says so where placement reads it.
func TestCompileFailureIsDeclined(t *testing.T) {
	p := fakePlan()
	q4 := func(rows, k int) jlm.Weight {
		return jlm.Weight{T: quant.Q4_0, Data: make([]byte, rows*(k/32)*18), Rows: rows, K: k}
	}
	w := denseWeights(p, q4)
	run := func(fail bool) (bool, string, int) {
		d := &fakeDev{}
		g, err := New([]Slot{{Dev: d, Bytes: 1 << 40}}, WithDeviceTune(TuneOff))
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		defer g.Close()
		// Armed after New, so only the block's own kernels fail.
		d.failCompile = fail
		one := g.devs[0]
		ok := one.PrepLayer(0, p, w)
		return ok, one.LastErr, d.kerns
	}
	ok, why, kerns := run(false)
	if !ok || kerns == 0 {
		t.Fatalf("control: placed %v with %d kernels compiled (%q): the failing arm below proves nothing", ok, kerns, why)
	}
	ok, why, kerns = run(true)
	if ok {
		t.Fatal("a block none of whose kernels compiled was placed")
	}
	if kerns != 0 || !strings.Contains(why, "does not compile") {
		t.Fatalf("declined with %d kernels compiled and LastErr %q: the compile failure is not what it names", kerns, why)
	}
	t.Logf("declined: %s", why)
}
