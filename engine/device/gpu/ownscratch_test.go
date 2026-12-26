package gpu

import (
	"github.com/jitllm/jitllm/internal/testdevices"
	"testing"

	"github.com/jitllm/jitllm/backend"
)

// TestASiblingsScratchIsItsOwn: a sibling tier (ForModel) spends its
// parent's device, whose allocation count is both tiers': a buffer the parent
// makes while the sibling's scratch window is open is neither the sibling's
// scratch nor its rounding, one the sibling makes there is its scratch, and
// freed in a window it is refunded. The violation, a window reading the
// device's count, charges the sibling the parent's buffer: two models on one
// card each charged the walks the other formed as scratch, and their blocks
// found no room to come back (engine.TestASiblingTierKeepsItsParentsFloor).
func TestASiblingsScratchIsItsOwn(t *testing.T) {
	devs := realDevices(t)
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the card arm proved nothing")
	}
	const n = 64 << 20
	for _, dv := range devs {
		t.Run(dv.API(), func(t *testing.T) {
			g, err := New([]Slot{{Dev: dv, Bytes: 1 << 30}}, WithDeviceTune(TuneOff), WithoutKeepFreeWatch())
			if err != nil {
				t.Fatal(err)
			}
			defer g.Close()
			if g.ForModel(1) != g {
				t.Fatal("the first model was not given the tier")
			}
			g.HoldModel(1)
			defer g.ReleaseModel(1)
			sib, ok := g.ForModel(2).(*GPU)
			if !ok || sib == g {
				t.Fatalf("the second model was not given a sibling tier: %T", g.ForModel(2))
			}
			a, b := g.devs[0], sib.devs[0]
			// window runs f inside a scratch window of the sibling's and
			// returns what the window moved its scratch and rounding by.
			window := func(f func()) (scratch, rounding int64) {
				b.mu.Lock()
				defer b.mu.Unlock()
				s0, r0 := b.scratch, b.rounding
				m := b.scratchWin()
				f()
				m.close()
				return int64(b.scratch) - int64(s0), int64(b.rounding) - int64(r0)
			}
			alloc := func(d *devTier) backend.Buf {
				buf, err := d.alloc(n)
				if err != nil {
					t.Fatal(err)
				}
				return buf
			}
			var theirs, mine backend.Buf
			s, r := window(func() {
				a.mu.Lock()
				defer a.mu.Unlock()
				theirs = alloc(a)
			})
			defer theirs.Free()
			t.Logf("the parent's %d bytes in the sibling's window: scratch %+d, rounding %+d", n, s, r)
			if s != 0 || r != 0 {
				t.Errorf("the parent's %d-byte buffer moved the sibling's scratch by %+d and its rounding by %+d", n, s, r)
			}
			s, _ = window(func() { mine = alloc(b) })
			t.Logf("the sibling's own %d bytes: scratch %+d", n, s)
			if s != n {
				t.Errorf("the sibling's own %d-byte buffer moved its scratch by %+d", n, s)
			}
			s, _ = window(mine.Free)
			if s != -n {
				t.Errorf("the sibling's buffer freed in its window moved its scratch by %+d, want %d", s, -n)
			}
		})
	}
}
