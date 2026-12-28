package gpu

import (
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/nn"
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
	planes := make([]int, blocks)
	for i := range planes {
		planes[i] = plane
	}
	return spaceStreamsOf(t, g, d, planes, k, experts)[0]
}

// spaceStreamsOf is spaceStreams with block i's planes planes[i] bytes an
// expert, and each block's stride.
func spaceStreamsOf(t *testing.T, g *devTier, d *fakeDev, planes []int, k, experts int) []int {
	t.Helper()
	blocks := len(planes)
	strides := make([]int, blocks)
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.layers == nil {
		g.layers = map[int]*layer{}
	}
	for li, plane := range planes {
		var sh [3][3]int
		for m := range sh {
			sh[m][0] = plane
		}
		_, strides[li] = spaceLayout(sh)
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
		for _, l := range g.layers {
			for _, b := range l.banks() {
				if b != nil && *b != nil {
					g.freeResident(*b)
				}
			}
		}
		for li := range blocks {
			delete(g.layers, li)
		}
	})
	return strides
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
// the space was formed at (spaceClass.formed), so a step composes nothing;
// the old space's memory comes back. A charge that would leave no more
// than a call's selection keeps a space of a slot past it, the least its
// blocks' forms run in, and is refused: the blocks stay in it.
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
	if g.space == nil || g.space.slots() != slots {
		t.Fatalf("placement made no space of %d slots: %+v", slots, g.space)
	}
	// Three slots and the spare beside them hold it; two do not.
	need := uint64(3*stride) - spare + 1
	if !g.dropCaches(need) {
		t.Fatalf("a %d-byte charge did not fit once the space gave room back", need)
	}
	g.charge(need)
	sp := g.space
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
	if formedOf(sp) < slots {
		t.Fatalf("a space formed at %d sheets, below the %d it was made at", formedOf(sp), slots)
	}
	sheets, rows := sheetsRead(g)
	for i := range sheets {
		if sheets[i] != formedOf(sp) || rows[i] != 4*(slots-3) {
			t.Fatalf("bank %d reads %d sheets over %d rows, want the %d it was formed at over the %d the space holds", i, sheets[i], rows[i], formedOf(sp), 4*(slots-3))
		}
	}
	// Past the selection: a space of a slot past it stays, its blocks in it,
	// and the charge does not fit.
	need = g.limit - g.used + uint64((sp.slots()-k)*stride) + 1
	if g.dropCaches(need) {
		t.Fatalf("a %d-byte charge fit beside a space of %d slots", need, slotsOf(g.space))
	}
	if sp = g.space; sp == nil || sp.slots() != k+1 || g.CachesDropped != 0 || len(g.spaceLayers()) != 2 {
		t.Fatalf("a charge leaving %d slots or fewer for a selection of %d: space %+v, %d blocks dropped, %d in the space", k, k, sp, g.CachesDropped, len(g.spaceLayers()))
	}
	if d.Allocated() != banks+sp.bytes() {
		t.Fatalf("the card holds %d bytes, the banks %d and the space %d", d.Allocated(), banks, sp.bytes())
	}
	sheets, _ = sheetsRead(g)
	for i, n := range sheets {
		if n != formedOf(sp) {
			t.Fatalf("bank %d reads %d sheets in the least space, want the %d it was formed at", i, n, formedOf(sp))
		}
	}
}

// TestTheLeastSpaceIsNeverGivenBackWhole: on a card a block's weights took
// past its budget at the block's offer, the page space of a slot past a
// call's selection, the least its blocks' forms run in, is asked for the
// room of the block's forms. Made again it would not fit, so it stays as it
// is, its blocks in it, and the forms do not fit: the block that does not
// fit is the one declined.
//
// VIOLATION SIGNATURE. shrinkSpace freeing the space before it knows the
// least one fits: none is made again, its blocks go back to plain banks
// no placement formed (CachesDropped 2, no space), and the next prompt asks
// a form at a step ("not formed at placement") and loses the card.
func TestTheLeastSpaceIsNeverGivenBackWhole(t *testing.T) {
	const k = 2
	_, g, d, stride := spaceTier(t, k, k+1, 0)
	g.mu.Lock()
	defer g.mu.Unlock()
	g.makeSpace(g.spaceRoom())
	if slotsOf(g.space) != k+1 {
		t.Fatalf("placement made a space of %d slots, want %d", slotsOf(g.space), k+1)
	}
	held := d.Allocated()
	over := g.limit - g.used + 1
	g.charge(over)
	defer g.refund(over)
	if g.dropCaches(uint64(stride)) {
		t.Fatalf("a card a byte past its budget made room for a %d-byte slot: %d block(s) dropped, a space of %d slots",
			stride, g.CachesDropped, slotsOf(g.space))
	}
	if sp := g.space; sp == nil || sp.slots() != k+1 || g.CachesDropped != 0 || len(g.spaceLayers()) != 2 || d.Allocated() != held {
		t.Fatalf("the least space asked for room past the budget: space of %d slots, %d block(s) dropped, %d of 2 in it, %d bytes on the card (%d before)",
			slotsOf(sp), g.CachesDropped, len(g.spaceLayers()), d.Allocated(), held)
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
	g.mu.Lock()
	defer g.mu.Unlock()
	g.makeSpace(g.spaceRoom())
	if g.space == nil || g.space.slots() != slots || len(g.spaceLayers()) != 2 {
		t.Fatalf("a plan of %d bytes of history left the space %d slots of %d, %d blocks in it", gt.planHist, slotsOf(g.space), slots, len(g.spaceLayers()))
	}
}

// TestTheHeadTakesItsRoomBeforeTheSpace: a placement whose head is still to
// come leaves the card's expert page space for after it (endPlacement). The
// head takes its room first and the space is made once, from what the head
// leaves (respace), every streamed block in it, so its blocks' prompt forms
// are composed once.
//
// VIOLATION SIGNATURE. Making the space as the placement closes, before the
// head, leaves the head only the room the space leaves (spaceRoom): the head
// takes its room from the space (SpaceYields 1) and the space is made a
// second time (SpacesMade 2), its blocks' forms composed again.
func TestTheHeadTakesItsRoomBeforeTheSpace(t *testing.T) {
	const k, plane, nvocab = 2, 4096, 16384
	p := fakePlan()
	q4 := func(rows, k int) nn.Weight {
		return nn.Weight{T: quant.Q4_0, Data: make([]byte, rows*(k/32)*18), Rows: rows, K: k}
	}
	head := func() *nn.Head {
		return headGraphs(&nn.Head{Vectors: []nn.RoleVector{{Role: jlm.RoleOutputNorm, V: make([]float32, p.NEmbd)}},
			W: q4(nvocab, p.NEmbd), Logits: make([]float32, nvocab)}, p, jlm.RoleOutput)
	}
	used := func(g *devTier) uint64 {
		g.mu.Lock()
		defer g.mu.Unlock()
		return g.used
	}
	// What the head charges a card holding the block.
	sz, err := New([]Slot{{Dev: &fakeDev{}, Bytes: 1 << 40}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatal(err)
	}
	if !sz.PrepLayer(2, p, denseWeights(p, q4)) {
		t.Fatalf("sizing run: the block was refused: %s", sz.Err())
	}
	before := used(sz.devs[0])
	if !sz.PrepHead(head()) {
		t.Fatalf("sizing run: the head was refused: %s", sz.Err())
	}
	hc := used(sz.devs[0]) - before
	sz.Close()

	d := &fakeDev{}
	gt, err := New([]Slot{{Dev: d, Bytes: 1 << 40}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(gt.Close)
	if !gt.PrepLayer(2, p, denseWeights(p, q4)) {
		t.Fatalf("the block was refused: %s", gt.Err())
	}
	g := gt.devs[0]
	var sh [3][3]int
	for m := range sh {
		sh[m][0] = plane
	}
	_, stride := spaceLayout(sh)
	g.mu.Lock()
	room := g.spaceRoom()
	g.mu.Unlock()
	if hc <= room+uint64(stride) {
		t.Fatalf("the head's %d bytes fit the %d the space leaves: the order cannot show", hc, room)
	}
	// The card holds the head and a space of more than a selection beside
	// the room it leaves; a space made first would take the head's room too.
	slots := int(room/uint64(stride)) + 2*k + 4
	spaceStreams(t, g, d, 2, k, slots+int(hc/uint64(stride))+2, plane)
	g.mu.Lock()
	g.limit = g.used + uint64(slots*stride) + hc
	g.mu.Unlock()

	gt.PlanBlocks(3, 0, hc)
	gt.endPlacement()
	if !gt.PrepHead(head()) {
		t.Fatalf("the head was refused a card with its room: %s", gt.Err())
	}
	gt.SizeSpaces()
	g.mu.Lock()
	defer g.mu.Unlock()
	made, yields, in := g.SpacesMade, g.SpaceYields, len(g.spaceLayers())
	t.Logf("head %d bytes, room %d, %d-byte slots: %d space(s) made, %d head(s) from the space, %d slots, %d of 2 blocks in it",
		hc, room, stride, made, yields, slotsOf(g.space), in)
	switch {
	case !g.headPlaced(g.bs):
		t.Fatal("the head is not on the card")
	case yields != 0 || made != 1:
		t.Fatalf("the space was made %d times and the head took its room from it %d times: want once and none", made, yields)
	case in != 2 || slotsOf(g.space) <= k:
		t.Fatalf("a space of %d slots holding %d of 2 blocks, want more than a selection of %d holding both", slotsOf(g.space), in, k)
	}
}

// TestAStepTakesItsRoomFromTheSpace: a step whose scratch and promised
// history do not fit beside the card's expert page space takes the slots
// it needs from the space (stepFits), as every charge after placement does,
// rather than report no room and send blocks off the card.
//
// VIOLATION SIGNATURE. Asking the history pools alone (kvCompact) finds no
// room on a card the space fills: the step reports none and the engine
// relocates blocks to the CPU, the space going with them. On a card charged
// past its budget, asking dropCaches whether nothing fits with the space
// gone (room(n - space)) says no, and nothing goes.
func TestAStepTakesItsRoomFromTheSpace(t *testing.T) {
	const k, slots = 2, 20
	_, g, _, stride := spaceTier(t, k, slots, 0)
	g.mu.Lock()
	defer g.mu.Unlock()
	g.makeSpace(g.spaceRoom())
	if slotsOf(g.space) != slots {
		t.Fatalf("placement made a space of %d slots, want %d", slotsOf(g.space), slots)
	}
	need := uint64(3 * stride)
	if !g.stepFits(need) {
		t.Fatalf("a step of %d bytes found no room on a card whose space holds %d slots", need, slots)
	}
	if g.SpaceShrinks != 1 || g.CachesDropped != 0 || slotsOf(g.space) != slots-3 || len(g.spaceLayers()) != 2 {
		t.Fatalf("after the step: %d shrink(s), %d block(s) dropped, %d slots holding %d of 2 blocks; want one shrink to %d slots",
			g.SpaceShrinks, g.CachesDropped, slotsOf(g.space), len(g.spaceLayers()), slots-3)
	}
	// A card charged past its budget: the step asks for nothing more, and
	// the space gives back the excess.
	over := g.limit - g.used + 1
	g.charge(over)
	defer g.refund(over)
	if !g.stepFits(0) || g.SpaceShrinks != 2 || slotsOf(g.space) != slots-4 {
		t.Fatalf("a card %d bytes past its budget: %d shrink(s), %d slots; want a second shrink to %d slots", g.used-g.limit, g.SpaceShrinks, slotsOf(g.space), slots-4)
	}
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
	return sp.cls[0].formed
}
