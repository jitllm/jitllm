//go:build linux

package gpu

import (
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/graph"
	"testing"
)

// TestNonCausalBlocksOfTwoGeometriesRunOnOneCard places a tower whose blocks
// attend at two geometries -- 4 heads of 64 and 2 heads of 128 over one
// residual -- on one card. Each block runs in its geometry's set, a picture's
// rows are reserved in both, a call over every block is cut where the set
// changes and runs, and the card holds nothing once it closes. Declined by
// name, as the second geometry's blocks were, they would run on the CPU.
func TestNonCausalBlocksOfTwoGeometriesRunOnOneCard(t *testing.T) {
	a := visionPlan()
	a.MaxSeq = 4096
	b := visionPlan()
	b.MaxSeq = 4096
	b.NHead, b.NKVHead, b.HeadDim = 2, 2, 128
	b.Graph = visionBlockGraph(b)
	plans := []*device.LayerPlan{a, a, b, b}
	ws := append(visionBlocks(a, 2), visionBlocks(b, 2)...)
	d := &fakeDev{}
	g, err := New([]Slot{{Dev: d, Bytes: 1 << 30}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	dt := g.devs[0]
	for li, p := range plans {
		if !g.PrepLayer(li, p, ws[li]) {
			t.Fatalf("tower block %d (%d heads of %d) declined: %s", li, p.NHead, p.HeadDim, g.Err())
		}
	}
	ka, kb := dt.layers[0].geo, dt.layers[2].geo
	if ka == kb || dt.layers[1].geo != ka || dt.layers[3].geo != kb {
		t.Fatalf("blocks of two geometries run in sets %v %v %v %v", ka, dt.layers[1].geo, kb, dt.layers[3].geo)
	}
	g.prewarmPromptWidths()
	const n = 3000
	if !g.ReserveRows(0, n) {
		t.Fatalf("a picture of %d rows refused: %s", n, g.Err())
	}
	for _, k := range []geoKey{ka, kb} {
		if c := dt.rowSetOf(k).cap; c < n {
			t.Fatalf("set %v holds %d rows for a picture of %d", k, c, n)
		}
	}
	g.mu.Lock()
	rs, ok := g.runs(0, len(plans))
	g.mu.Unlock()
	if !ok || len(rs) != 2 {
		t.Fatalf("a call over both geometries is %d runs (%v), want 2", len(rs), ok)
	}
	cs := make([]float32, a.NEmbd)
	if !g.Layers(0, len(plans), 0, n, make([]float32, n*a.NEmbd), graph.RopeTables{cs}, nil) {
		t.Fatalf("a picture of %d rows did not run: %s", n, g.Err())
	}
	g.Close()
	if live := d.allocBytes - d.freedBytes; live != 0 {
		t.Fatalf("%d bytes left on the card after Close", live)
	}
}

// TestTwoRunsOfOneGeometryHoldTheirOwnSets places the blocks of two
// stated segments -- the same attention geometry, different segments
// (device.LayerPlan.Run) -- on one card. Each segment's call is one whole
// run and sizes its own scratch set: a picture reserved in one does not
// resize the other, and each runs. Keyed by the kind of input a segment
// reads instead, the two carried one flag between them, shared one set, and
// sized it to whichever call came last.
//
// The violation is in the test: one segment, whose blocks do share a set.
func TestTwoRunsOfOneGeometryHoldTheirOwnSets(t *testing.T) {
	a := visionPlan()
	a.MaxSeq, a.Run = 4096, 24
	b := visionPlan()
	b.MaxSeq, b.Run = 4096, 48
	if geoOf(a) == geoOf(b) || sameRun(geoOf(a), geoOf(b)) {
		t.Fatalf("two segments at one geometry key one call's set %v", geoOf(a))
	}
	one := *b
	one.Run = a.Run
	if geoOf(a) != geoOf(&one) || !sameRun(geoOf(a), geoOf(&one)) {
		t.Fatalf("one segment's blocks at one geometry key two sets, %v and %v", geoOf(a), geoOf(&one))
	}
	plans := []*device.LayerPlan{a, a, b, b}
	ws := append(visionBlocks(a, 2), visionBlocks(b, 2)...)
	d := &fakeDev{}
	g, err := New([]Slot{{Dev: d, Bytes: 1 << 30}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	dt := g.devs[0]
	for li, p := range plans {
		if !g.PrepLayer(li, p, ws[li]) {
			t.Fatalf("segment %d's block %d declined: %s", p.Run, li, g.Err())
		}
	}
	ka, kb := dt.layers[0].geo, dt.layers[2].geo
	if ka == kb || dt.layers[1].geo != ka || dt.layers[3].geo != kb {
		t.Fatalf("two segments' blocks run in sets %v %v %v %v", ka, dt.layers[1].geo, kb, dt.layers[3].geo)
	}
	g.prewarmPromptWidths()
	const n = 3000
	if !g.ReserveRows(0, n) {
		t.Fatalf("a picture of %d rows refused: %s", n, g.Err())
	}
	if c := dt.rowSetOf(ka).cap; c < n {
		t.Fatalf("the first segment's set holds %d rows for a call of %d", c, n)
	}
	if c := dt.rowSetOf(kb).cap; c >= n {
		t.Fatalf("the second segment's set grew to %d rows with the first's", c)
	}
	if !g.ReserveRows(2, n) {
		t.Fatalf("the second segment's %d rows refused: %s", n, g.Err())
	}
	if c := dt.rowSetOf(kb).cap; c < n {
		t.Fatalf("the second segment's set holds %d rows for a call of %d", c, n)
	}
	cs := make([]float32, a.NEmbd)
	for _, r := range [][2]int{{0, 2}, {2, 4}} {
		if !g.Layers(r[0], r[1], 0, n, make([]float32, n*a.NEmbd), graph.RopeTables{cs}, nil) {
			t.Fatalf("blocks %d..%d did not run: %s", r[0], r[1], g.Err())
		}
	}
	g.Close()
	if live := d.allocBytes - d.freedBytes; live != 0 {
		t.Fatalf("%d bytes left on the card after Close", live)
	}
}
