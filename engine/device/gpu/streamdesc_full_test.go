package gpu

import (
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/engine/device"
)

// streamedOnFullPool is a device of a pool of one card, alone in it or beside
// another device of it as a second model on the card is, with a scratch of
// rows built as placement builds it, then a history of six pages whose oldest
// three went home, and then the pool held at what its devices hold: no byte
// left. stream forces the pages one pass uploads (Config.KVStreamPages).
func streamedOnFullPool(t *testing.T, shared bool, rows, stream int) (*Pool, *devTier, *fakeDev, *blockScratch, seqID) {
	t.Helper()
	pool := NewPool("one card", 1<<30)
	fd := &fakeDev{name: "a"}
	slots := []Slot{{Dev: fd, Name: "a", Bytes: 1 << 30, Pool: pool}}
	if shared {
		slots = append(slots, Slot{Dev: &fakeDev{name: "b"}, Name: "b", Bytes: 1 << 30, Pool: pool})
	}
	g, err := New(slots, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(g.Close)
	d := g.devs[0]
	kp, l := historyOn(t, d)
	d.mu.Lock()
	t.Cleanup(d.mu.Unlock)
	d.kvp = kp
	d.KVStreamPages = stream
	// The session holds the block's history, so the passes are bound by the
	// ids it has free (heldLayers).
	d.histCopies = map[int]map[uint64]bool{0: {1: true}}
	bs := &blockScratch{rows: rows, p: *fakePlan()}
	if err := d.initPagedScratch(bs); err != nil {
		t.Fatal(err)
	}
	// Every row reads the whole history, so each pass clips it to its own.
	bs.pkv.desc = make([]uint32, rows*composer.RowWords)
	for o := 0; o < len(bs.pkv.desc); o += composer.RowWords {
		bs.pkv.desc[o+composer.RowEnd] = uint32(6 * kp.p)
	}
	s := seqID{1, 0}
	if err := d.allocPages(s.sid, kp, l, s, 6); err != nil {
		t.Fatal(err)
	}
	kp.written = map[seqID]int{s: 6 * kp.p}
	for range 3 {
		if err := d.evictPage(kp, l, s); err != nil {
			t.Fatal(err)
		}
	}
	pool.SetLimit(pool.Used())
	return pool, d, fd, bs, s
}

// TestAStreamedCallOnAFullSharedPool readies a call over a history whose
// oldest pages are in host memory, on a pool with no byte left: alone in the
// pool, and beside another device of it, as a second model on the card is.
// The call makes no buffer: its passes' descriptors were made with the
// scratch, before any page went home. Made at the call, they were refused
// on the shared pool for 16 and 8192 bytes, the window's slack asked beside
// them, and alone in the pool charged it past its limit.
func TestAStreamedCallOnAFullSharedPool(t *testing.T) {
	for _, shared := range []bool{false, true} {
		for _, rows := range []int{1, 512} {
			t.Run(fmt.Sprintf("shared=%v/rows=%d", shared, rows), func(t *testing.T) {
				pool, d, fd, bs, s := streamedOnFullPool(t, shared, rows, 0)
				kp := d.kvPages()
				made := fd.bufs
				err := d.pagedStreamPrep(s.sid, bs, []pagedRow{{s: s, pos: 6*kp.p - 1}})
				t.Logf("%d page(s) at home, pool %d of %d: err=%v", kp.evicted[s], pool.Used(), pool.Limit(), err)
				if err != nil {
					d.noteRoom(err)
					t.Fatalf("a streamed call was refused: paged attention: %v (recorded as room: %v)", err, d.ErrCause() == device.FailRoom)
				}
				if bs.pkv.st == nil || bs.pkv.st.evicted == 0 {
					t.Fatal("the call did not stream: it measured a resident call")
				}
				if n := fd.bufs - made; n != 0 {
					t.Errorf("the call made %d buffer(s)", n)
				}
				if pool.Used() > pool.Limit() {
					t.Errorf("the pool holds %d of %d bytes: the call charged it past its limit", pool.Used(), pool.Limit())
				}
			})
		}
	}
}

// TestStreamedPassesShareTheirBuffers runs a call with more passes than its
// scratch has descriptor buffers -- one evicted page a pass -- through two
// blocks of passes on a session whose host writes race the launches not yet
// waited for, as a card's do: every pass reads its own descriptors, and no
// buffer is written while a launch in flight reads it. The resident passes
// keep buffers of their own; where a form narrower than the scratch was
// built for leaves them none spare, every pass takes the buffers in turn.
func TestStreamedPassesShareTheirBuffers(t *testing.T) {
	for _, narrow := range []bool{false, true} {
		for _, rows := range []int{1, 512} {
			t.Run(fmt.Sprintf("narrow=%v/rows=%d", narrow, rows), func(t *testing.T) {
				passesShareTheirBuffers(t, rows, narrow)
			})
		}
	}
}

func passesShareTheirBuffers(t *testing.T, rows int, narrow bool) {
	_, d, _, bs, s := streamedOnFullPool(t, true, rows, 1)
	kp := d.kvPages()
	if narrow {
		d.StagedPassKeys = kp.p
	}
	if err := d.pagedStreamPrep(s.sid, bs, []pagedRow{{s: s, pos: 6*kp.p - 1}}); err != nil {
		t.Fatal(err)
	}
	st := bs.pkv.st
	if st == nil || st.passes <= len(st.holds) {
		t.Fatalf("the call has no more passes than buffers: it would not share them (%d passes)", st.passes)
	}
	if resident := st.passes - st.evPasses; narrow != (resident >= len(st.holds)) {
		t.Fatalf("%d resident passes and %d buffers: not the arm's case", resident, len(st.holds))
	}
	rs := &raceSession{words: map[backend.Buf][]uint32{}, read: map[backend.Buf]bool{}}
	st.writes(func(b backend.Buf, p []byte) { rs.words[b] = u32of(p) })
	n := len(st.words[0]) / st.passes
	for blk := range 2 {
		for j := range st.passes {
			// As streamRun: a pass that uploads waits for the one before.
			synced := st.up[j].k >= 0 && j > 0
			if synced {
				rs.Sync()
			}
			if err := st.point(rs, j, synced); err != nil {
				t.Fatalf("block %d pass %d: %v", blk, j, err)
			}
			b := st.desc[0][st.slot(j)]
			if !slices.Equal(rs.words[b], st.words[0][j*n:(j+1)*n]) {
				t.Fatalf("block %d pass %d read another pass's descriptors", blk, j)
			}
			rs.read[b] = true
		}
	}
	t.Logf("%d passes through %d buffer(s): %d written again, %d waits", st.passes, len(st.holds), d.KVStreamDescWrites, rs.syncs)
	if d.KVStreamDescWrites == 0 {
		t.Fatal("no pass's descriptors were written again: the buffers were not shared")
	}
}

// raceSession holds each buffer's words as a session's host writes leave
// them, and refuses a write into a buffer a launch read since the last Sync.
type raceSession struct {
	words map[backend.Buf][]uint32
	read  map[backend.Buf]bool
	syncs int
}

func (s *raceSession) Write(b backend.Buf, p []byte) error { return s.WriteAt(b, 0, p) }

func (s *raceSession) WriteAt(b backend.Buf, off int, p []byte) error {
	if s.read[b] {
		return errors.New("a host write into a buffer a launch in flight reads")
	}
	s.words[b] = u32of(p)
	return nil
}

func (s *raceSession) Read(b backend.Buf, p []byte) error { return nil }

func (s *raceSession) Launch(k backend.Kernel, groups, width int, bufs ...backend.Buf) error {
	return nil
}

func (s *raceSession) Sync() error {
	clear(s.read)
	s.syncs++
	return nil
}

func u32of(p []byte) []uint32 {
	w := make([]uint32, len(p)/4)
	for i := range w {
		w[i] = binary.LittleEndian.Uint32(p[i*4:])
	}
	return w
}
