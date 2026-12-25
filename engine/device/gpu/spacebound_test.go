package gpu

import "testing"

// boundedDev is a fake card that binds no buffer past max bytes, as Vulkan's
// maxStorageBufferRange does (backend.BufferLimited).
type boundedDev struct {
	fakeDev
	max uint64
}

func (d *boundedDev) MaxBuffer() uint64 { return d.max }

// TestASpaceHoldsNoMoreSlotsThanTheDeviceBinds: the expert page space is one
// buffer and each plane of each block a view across its slots, so a device
// that binds no buffer past some size (backend.BufferLimited) gets a space
// of no more slots than that size holds, and its forms are made at those
// sheets. A card with no such limit, given the same room, gets the whole
// space: the control, so the bound is shown to be what shrank it.
//
// VIOLATION SIGNATURE. A space sized by the card's budget alone holds the
// control's slots on the bounded device, a buffer wider than the device
// binds, which Vulkan binds short and reads pages that are not there.
func TestASpaceHoldsNoMoreSlotsThanTheDeviceBinds(t *testing.T) {
	const k, slots, bound = 2, 20, 5
	for _, c := range []struct {
		name  string
		limit bool
		want  int
	}{{"bounded", true, bound}, {"unbounded", false, slots}} {
		t.Run(c.name, func(t *testing.T) {
			d := &boundedDev{}
			gt, err := New([]Slot{{Dev: d, Bytes: 1 << 30}}, WithDeviceTune(TuneOff))
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(gt.Close)
			g := gt.devs[0]
			stride := spaceStreams(t, g, &d.fakeDev, 2, k, 16, 1000)
			if c.limit {
				d.max = uint64(bound*stride) + uint64(stride)/2
			}
			g.mu.Lock()
			defer g.mu.Unlock()
			g.limit = g.used + uint64(slots*stride) + 100
			g.makeSpace(g.spaceRoom())
			sp := g.space
			if sp == nil {
				t.Fatal("placement made no space")
			}
			if sp.slots() != c.want || sp.cls[0].formed != c.want {
				t.Fatalf("space holds %d slots formed at %d, want %d (device binds %d bytes of a %d-byte slot)",
					sp.slots(), sp.cls[0].formed, c.want, d.max, stride)
			}
			bounded := 0
			if c.limit {
				bounded = 1
			}
			if g.SpaceBounded != bounded || g.SpaceBound != d.max {
				t.Fatalf("the bound cut %d space(s) at %d bytes, want %d at %d: the configuration under test was not selected",
					g.SpaceBounded, g.SpaceBound, bounded, d.max)
			}
			if c.limit && sp.bytes() > d.max {
				t.Fatalf("space is %d bytes, past the %d the device binds", sp.bytes(), d.max)
			}
		})
	}
}
