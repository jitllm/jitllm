package gpu

import (
	"testing"

	"github.com/jitllm/jitllm/format/layout"
)

// TestStreamingForRoomReachesACardsHighBlocks: a card holding blocks 4 to 7,
// and none below them, streams its highest resident blocks to make room
// (streamForRoom). The blocks are keyed by their index, so a scan from the
// count of blocks held down to 0 (3 to 0 here) finds none of them and the
// room is refused.
func TestStreamingForRoomReachesACardsHighBlocks(t *testing.T) {
	const rows, k = 256, 256
	fd := &fakeDev{}
	g := newDevice(&devShared{Config: &Config{}, layers: map[int]*layer{}})
	g.cnt = fd
	var block uint64
	for li := 4; li < 8; li++ {
		qs, d, _, err := layout.PackedWords(layout.Q8_0, rows, k)
		if err != nil {
			t.Fatal(err)
		}
		bq, err := fd.Alloc(qs * 4)
		if err != nil {
			t.Fatal(err)
		}
		bd, err := fd.Alloc(max(d, 1) * 4)
		if err != nil {
			t.Fatal(err)
		}
		r := &resident{qs: bq, d: bd, t: layout.Q8_0, nrows: rows, k: k, ok: true}
		block = r.planes()
		g.layers[li] = &layer{ok: true, pg: &page{bytes: block, in: true}, mats: []roleRes{{r: r}}}
		g.used += block
		g.pagesIn++
	}
	g.limit = g.used + block/2
	if g.room(block) {
		t.Fatal("a block fits beside the four: the gate proves nothing")
	}
	g.mu.Lock()
	ok := g.streamForRoom(block)
	g.mu.Unlock()
	if !ok {
		t.Fatalf("no room made for a %d-byte block on a card holding blocks 4 to 7 (%d streamed)", block, len(g.stream))
	}
	if !g.stream[7] || !g.stream[6] {
		t.Fatalf("streamed %v, want the highest blocks first, 7 and 6", g.stream)
	}
	if !g.room(block) {
		t.Fatal("streamForRoom reported room that is not there")
	}
}
