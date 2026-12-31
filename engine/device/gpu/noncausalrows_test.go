//go:build linux

package gpu

import (
	"testing"

	"github.com/jitllm/jitllm/nn"
)

// TestAPictureInputIsBuiltForItsPicture places a picture input whose largest grid is 65536
// rows -- HunyuanOCR's -- on a 256 MB card and encodes pictures of three sizes
// on it. Its set must be built for the picture, not the grid: placed at
// setStartRows rows, grown for a larger picture, refused with nothing allocated
// for a picture the card cannot hold, shrunk for a small one, and returned
// whole when the blocks leave. A first block the budget refuses leaves nothing
// behind either. Built for the grid, as it was, the set is the card several
// times over and no block is placed.
func TestAPictureInputIsBuiltForItsPicture(t *testing.T) {
	p := visionPlan()
	p.MaxSeq = 65536
	const budget = 256 << 20
	const blocks = 4
	ws := visionBlocks(p, blocks)
	// open is a card of card bytes with a budget of bytes.
	open := func(bytes, card int) (*GPU, *fakeDev) {
		d := &fakeDev{capBytes: card}
		g, err := New([]Slot{{Dev: d, Bytes: uint64(bytes)}}, WithDeviceTune(TuneOff))
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		return g, d
	}
	g, d := open(budget, budget)
	defer g.Close()
	dt := g.devs[0]
	live := func() int { return d.allocBytes - d.freedBytes }
	for li := range blocks {
		if !g.PrepLayer(li, p, ws[li]) {
			t.Fatalf("block a picture runs through %d declined on a %d MB card: %s", li, budget>>20, g.Err())
		}
	}
	// The placement ends as a model's does (EndPlacement): every width a
	// picture's set takes is formed, the row-chunked set where a whole one
	// does not fit, and a picture's call composes nothing.
	g.prewarmPromptWidths()
	placed := g.Stats().ScratchBytes
	if dt.runRowSet().cap != setStartRows || placed == 0 {
		t.Fatalf("placement built the set for %d rows and charged %d bytes, want %d rows and a charge",
			dt.runRowSet().cap, placed, setStartRows)
	}
	cs := make([]float32, p.NEmbd)
	run := func(n int) {
		t.Helper()
		if !g.ReserveRows(0, n) {
			t.Fatalf("a picture of %d rows refused: %s", n, g.Err())
		}
		if !g.Layers(0, blocks, 0, n, make([]float32, n*p.NEmbd), nn.RopeTables{cs}, nil) {
			t.Fatalf("a picture of %d rows did not run: %s", n, g.Err())
		}
	}
	run(3000)
	grown := g.Stats().ScratchBytes
	if dt.runRowSet().cap != dt.runRowSet().widthFor(3000) || grown <= placed {
		t.Fatalf("a 3000-row picture: the set is %d rows and %d bytes (placed at %d)", dt.runRowSet().cap, grown, placed)
	}
	// The grid itself: asked of the budget, not of the card. Whole, it does
	// not fit; with the row-chunked set refused (NoNonCausalChunks), so is the
	// picture, and nothing is allocated for it.
	bufs, held := d.bufs, live()
	dt.NoNonCausalChunks = true
	if g.ReserveRows(0, p.MaxSeq) {
		t.Fatalf("a %d-row set fit a %d MB card", p.MaxSeq, budget>>20)
	}
	dt.NoNonCausalChunks = false
	if d.bufs != bufs || live() != held || dt.runRowSet().cap != dt.runRowSet().widthFor(3000) {
		t.Fatalf("the refused picture allocated %d buffers (%d -> %d bytes live) and left the set at %d rows",
			d.bufs-bufs, held, live(), dt.runRowSet().cap)
	}
	// Row-chunked (chunkRun) it fits: k/v for every key, the rest for a
	// chunk of rows narrower than the picture.
	if !g.ReserveRows(0, p.MaxSeq) {
		t.Fatalf("a %d-row picture refused row-chunked on a %d MB card: %s", p.MaxSeq, budget>>20, g.Err())
	}
	if c := g.RowsChunk(); c <= 0 || c >= p.MaxSeq || g.Stats().ChunkedSets == 0 {
		t.Fatalf("a %d-row picture took a set of %d-row chunks (%d chunked sets)", p.MaxSeq, c, g.Stats().ChunkedSets)
	}
	t.Logf("a %d-row picture: a row-chunked set of %d-row chunks", p.MaxSeq, g.RowsChunk())
	run(3000)
	if g.RowsChunk() != 0 {
		t.Fatalf("a 3000-row picture after the chunked one kept %d-row chunks: a whole set fits it", g.RowsChunk())
	}
	// Sizes that alternate keep the set: the shrink waits for setShrinkCalls
	// calls in a row that need half of it or less.
	bufs = d.bufs
	for range setShrinkCalls - 1 {
		run(3000)
		run(500)
	}
	if d.bufs != bufs || dt.runRowSet().cap != dt.runRowSet().widthFor(3000) {
		t.Fatalf("pictures of 3000 and 500 rows in turn rebuilt the set: %d buffers allocated, %d rows",
			d.bufs-bufs, dt.runRowSet().cap)
	}
	run(3000)
	for range setShrinkCalls - 1 {
		run(500)
	}
	if dt.runRowSet().cap != dt.runRowSet().widthFor(3000) {
		t.Fatalf("%d pictures of 500 rows in a row shrank the set to %d rows", setShrinkCalls-1, dt.runRowSet().cap)
	}
	run(500)
	small := g.Stats().ScratchBytes
	// The set goes back to its first width, the least a picture takes
	// (pictureInputWidthFor), smaller than the 3000-row picture's.
	if dt.runRowSet().cap != dt.runRowSet().widthFor(500) || small >= grown {
		t.Fatalf("a 500-row picture after a 3000-row one: the set is %d rows and %d bytes", dt.runRowSet().cap, small)
	}
	t.Logf("a %d-row grid on a %d MB card: set %d bytes at %d rows placed, %d at %d (3000 rows), %d at %d (500 rows); "+
		"the grid refused with nothing allocated", p.MaxSeq, budget>>20, placed, setStartRows, grown, dt.runRowSet().widthFor(3000),
		small, dt.runRowSet().widthFor(500))
	g.ReleaseLayers(0, blocks)
	if dt.scratch != 0 || dt.runRowSet().cap != 0 || live() > 4096 {
		t.Fatalf("every block a picture runs through released: scratch %d bytes, set at %d rows, %d bytes live",
			dt.scratch, dt.runRowSet().cap, live())
	}

	// A first block the budget refuses: its set was built, and the card
	// held it, before the budget said no to the block's weights -- and the
	// set goes with the block.
	one, od := open(budget, budget)
	if !one.PrepLayer(0, p, ws[0]) {
		t.Fatalf("one block a picture runs through: %s", one.Err())
	}
	need := int(one.Stats().BudgetUsed)
	one.Close()
	w := ws[0]
	half := 0
	for _, m := range w.Mats {
		half += len(m.W.Data)
	}
	half /= 2
	g2, d2 := open(need-half, budget)
	defer g2.Close()
	if g2.PrepLayer(0, p, ws[0]) {
		t.Fatalf("a block of %d bytes placed on a budget of %d", need, need-half)
	}
	if left := d2.allocBytes - d2.freedBytes; left > 4096 || g2.devs[0].scratch != 0 || g2.devs[0].runRowSet().cap != 0 {
		t.Fatalf("a refused block a picture runs through left %d bytes live (%d charged, set at %d rows) of the %d its set took",
			left, g2.devs[0].scratch, g2.devs[0].runRowSet().cap, od.allocBytes)
	}
}
