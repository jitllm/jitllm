package gpu

import (
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
)

// fakeView is n bytes of a fakeBuf from off: its Free leaves the memory to
// the buffer, as a backend's view does.
type fakeView struct {
	b      *fakeBuf
	off, n int
}

func (v *fakeView) Write(p []byte) error            { return nil }
func (v *fakeView) WriteAt(off int, p []byte) error { return nil }
func (v *fakeView) Read(p []byte) error             { return nil }
func (v *fakeView) Free()                           {}

// View is backend.Viewer: the fake binds at an offset.
func (b *fakeBuf) View(off, n int) (backend.Buf, error) {
	return &fakeView{b: b, off: off, n: n}, nil
}

// spaceStreams puts blocks streamed blocks on g, each holding its plain bank
// of k sheets (a selection of k) out of experts experts, every plane of
// each matrix plane bytes an expert: one slot of the space is
// spaceLayout's stride. Each block is taken out of its space and its plain
// bank freed when the test ends, before the tier closes.
func spaceStreams(t *testing.T, g *devTier, d *fakeDev, blocks, k, experts, plane int) int {
	t.Helper()
	return streamsFrom(t, g, d, 0, blocks, k, experts, plane)
}

// streamsFrom is spaceStreams for blocks from, from+1, ...
func streamsFrom(t *testing.T, g *devTier, d *fakeDev, from, blocks, k, experts, plane int) int {
	t.Helper()
	var sh [3][3]int
	for m := range sh {
		sh[m][0] = plane
	}
	_, stride := spaceLayout(sh)
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.layers == nil {
		g.layers = map[int]*layer{}
	}
	for li := from; li < from+blocks; li++ {
		l := &layer{stream: &streamBank{sh: sh, sel: make([]uint32, k), nExpert: experts, li: li}}
		for _, role := range []jlm.Role{jlm.RoleExpGateBank, jlm.RoleExpUpBank, jlm.RoleExpDownBank} {
			var bufs [3]backend.Buf
			for p := range bufs {
				b, err := d.Alloc(plane * k)
				if err != nil {
					t.Fatal(err)
				}
				bufs[p] = b
			}
			r := &resident{qs: bufs[0], d: bufs[1], sc: bufs[2], nrows: 4 * k, k: plane, t: layout.Q4_0, ok: true}
			l.mats = append(l.mats, roleRes{role: role, r: r})
		}
		g.layers[li] = l
	}
	t.Cleanup(func() {
		g.mu.Lock()
		defer g.mu.Unlock()
		for _, l := range g.spaceLayers() {
			g.unjoin(l)
		}
		for li := from; li < from+blocks; li++ {
			for _, b := range g.layers[li].banks() {
				if b != nil && *b != nil {
					g.freeResident(*b)
				}
			}
			delete(g.layers, li)
		}
	})
	return stride
}

// spaceTier is a card of one fake device whose budget leaves room for slots
// slots of two streamed blocks' space and spare bytes, and the space's
// stride.
func spaceTier(t *testing.T, k, slots int, spare uint64) (*GPU, *devTier, *fakeDev, int) {
	t.Helper()
	d := &fakeDev{}
	gt, err := New([]Slot{{Dev: d, Bytes: 1 << 30}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(gt.Close)
	g := gt.devs[0]
	stride := spaceStreams(t, g, d, 2, k, 16, 1000)
	g.mu.Lock()
	g.limit = g.used + uint64(slots*stride) + spare
	g.mu.Unlock()
	return gt, g, d, stride
}

// sheetsRead is the sheets each bank of every block of g reads, and the
// rows of its bank's buffers. Callers hold g.mu.
func sheetsRead(g *devTier) (sheets, rows []int) {
	for _, l := range g.layers {
		for m := range 3 {
			r := l.bank(m)
			sheets = append(sheets, l.sheets(r, 4))
			rows = append(rows, r.nrows)
		}
	}
	return sheets, rows
}

// TestAChargeTakesOnlyTheSlotsItNeeds: a charge after placement that does
// not fit beside the card's expert page space takes back the slots it needs
// (shrinkSpace), and no more: the blocks stay in a space of the slots what
// is left holds, their buffers that space's and their forms' sheets those
// the space was formed at (expSpace.formed), so a step composes nothing;
// the old space's memory comes back. A charge that leaves no more than a
// call's selection gives the space back whole, the blocks on their plain
// banks.
//
// VIOLATION SIGNATURE. dropCaches giving the space back whole for any
// charge leaves no space after the first charge; a smaller space whose
// blocks read its own slots asks for forms placement never made (sheets
// below formed).
func TestAChargeTakesOnlyTheSlotsItNeeds(t *testing.T) {
	const k, slots, spare = 2, 20, 100
	_, g, d, stride := spaceTier(t, k, slots, spare)
	g.mu.Lock()
	defer g.mu.Unlock()
	banks := d.Allocated()
	g.makeSpace(g.spaceRoom())
	if onlySpace(g) == nil || onlySpace(g).slots() != slots {
		t.Fatalf("placement made no space of %d slots: %+v", slots, onlySpace(g))
	}
	// Three slots and the spare beside them hold it; two do not.
	need := uint64(3*stride) - spare + 1
	if !g.dropCaches(need) {
		t.Fatalf("a %d-byte charge did not fit once the space gave room back", need)
	}
	g.charge(need)
	sp := onlySpace(g)
	t.Logf("%d bytes charged beside a %d-slot space of %d-byte slots: %d slots left (formed at %d), %d shrink(s), %d block(s) dropped",
		need, slots, stride, slotsOf(sp), formedOf(sp), g.SpaceShrinks, g.CachesDropped)
	switch {
	case sp == nil || g.CachesDropped != 0:
		t.Fatalf("the space was given back whole (%d blocks dropped) for a charge of %d bytes, three slots' worth", g.CachesDropped, need)
	case sp.slots() != slots-3 || g.SpaceShrinks != 1:
		t.Fatalf("a space of %d slots after %d shrink(s), want %d: a charge of three slots took %d", sp.slots(), g.SpaceShrinks, slots-3, slots-sp.slots())
	case len(g.spaceLayers()) != 2:
		t.Fatalf("%d of 2 blocks in the space after it shrank", len(g.spaceLayers()))
	case d.Allocated() != banks+sp.bytes():
		t.Fatalf("the card holds %d bytes, the banks %d and the space %d: the old space did not come back", d.Allocated(), banks, sp.bytes())
	}
	sheets, rows := sheetsRead(g)
	for i := range sheets {
		if sheets[i] != slots || rows[i] != 4*(slots-3) {
			t.Fatalf("bank %d reads %d sheets over %d rows, want the %d it was formed at over the %d the space holds", i, sheets[i], rows[i], slots, 4*(slots-3))
		}
	}
	// Past the selection: the space goes, the blocks run on their plain banks.
	need = g.limit - g.used + uint64((sp.slots()-k)*stride) + 1
	if !g.dropCaches(need) {
		t.Fatalf("a %d-byte charge did not fit with the space gone", need)
	}
	if len(g.spaces) != 0 || g.CachesDropped != 2 || len(g.spaceLayers()) != 0 {
		t.Fatalf("a charge leaving %d slots or fewer for a selection of %d: %d space(s), %d blocks dropped", k, k, len(g.spaces), g.CachesDropped)
	}
	if d.Allocated() != banks {
		t.Fatalf("the card holds %d bytes with the space gone, the banks %d", d.Allocated(), banks)
	}
	sheets, _ = sheetsRead(g)
	for i, n := range sheets {
		if n != k {
			t.Fatalf("bank %d reads %d sheets on its plain bank, want %d", i, n, k)
		}
	}
}

// TestTheSpaceHoldsNoUnwrittenContext: the expert page space is sized
// beside the history the card holds, not the history the context may reach
// (GPU.planHist): that history is paged and takes the space's slots only as
// sequences write it (shrinkSpace).
//
// VIOLATION SIGNATURE. Keeping each card's share of the plan's whole
// history out of the space leaves a card whose room is less than that
// history with no space at all.
func TestTheSpaceHoldsNoUnwrittenContext(t *testing.T) {
	const slots = 20
	gt, g, _, _ := spaceTier(t, 2, slots, 0)
	gt.mu.Lock()
	gt.planHist = 1 << 40
	gt.mu.Unlock()
	gt.makeSpace()
	g.mu.Lock()
	defer g.mu.Unlock()
	if onlySpace(g) == nil || onlySpace(g).slots() != slots || len(g.spaceLayers()) != 2 {
		t.Fatalf("a plan of %d bytes of history left the space %d slots of %d, %d blocks in it", gt.planHist, slotsOf(onlySpace(g)), slots, len(g.spaceLayers()))
	}
}

// onlySpace is g's one page space, nil where it holds none or several.
// Callers hold g.mu.
func onlySpace(g *devTier) *expSpace {
	if len(g.spaces) != 1 {
		return nil
	}
	return g.spaces[0]
}

func slotsOf(sp *expSpace) int {
	if sp == nil {
		return 0
	}
	return sp.slots()
}

func formedOf(sp *expSpace) int {
	if sp == nil {
		return 0
	}
	return sp.formed
}
