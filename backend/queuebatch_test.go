package backend_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer/ir"
)

// TestQueuedWritesArriveAsOneCopy: a queued session's writes reach what reads
// them, in order, while a batch carries them in one driver call. A decode
// token's pattern -- three small writes, a replayed recording that reads
// them, a read -- answers each round's sum and takes one copy a round; 64
// writes to one word leave the last in one copy, each replacing the one
// before; writes that each partly meet the one before (the copies within a
// batch run in no order) leave the last and send the batch before each; 200
// writes to distinct words take four copies of 64; and a write a session ends
// on lands before a read outside the queue. Against no send before a replay
// the sums are stale, against no check for overlap the partial writes take
// one copy, and against no send at a session's end the outside read finds
// the old bytes.
func TestQueuedWritesArriveAsOneCopy(t *testing.T) {
	gpuLock(t)
	ran := 0
	for _, d := range backend.OpenForTest() {
		defer d.Close()
		qd, ok := d.(backend.Queued)
		batched, cuda := backend.CUDABatches(d)
		if !ok || !cuda {
			continue
		}
		if !batched {
			t.Logf("%s: the driver has no batched copy; its queues copy one write at a time", d.Name())
			continue
		}
		ran++
		t.Run(d.Name(), func(t *testing.T) { queuedBatches(t, d, qd) })
	}
	if ran == 0 {
		t.Skip("no CUDA device here sends batched copies")
	}
}

func f32s(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	return b
}

func queuedBatches(t *testing.T, d backend.Device, qd backend.Queued) {
	b := ir.New("sum3", [3]int{32, 1, 1})
	pa := b.Param("pa", ir.F32)
	pb := b.Param("pb", ir.F32)
	pw := b.Param("pw", ir.F32)
	po := b.Param("po", ir.F32)
	i := b.Min(ir.U32, b.TID(), b.Const(ir.U32, 31))
	s := b.Add(ir.F32, b.Load(ir.F32, pa, i, 0), b.Load(ir.F32, pb, i, 0))
	b.Store(po, i, b.Add(ir.F32, s, b.Load(ir.F32, pw, b.Const(ir.U32, 0), 0)), 0)
	kern, err := d.Compile(mustBuild(t, b))
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	defer kern.Close()
	alloc := func(n int) backend.Buf {
		buf, err := d.Alloc(n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(buf.Free)
		return buf
	}
	ba, bb, bw, bo := alloc(32*4), alloc(32*4), alloc(4), alloc(32*4)
	word, pair, wide := alloc(4), alloc(8), alloc(200*4)
	q, err := qd.NewQueue()
	if err != nil {
		t.Fatal(err)
	}
	defer q.Close()
	ctr := backend.CountersOf(d)
	in := func(f func(s backend.Session) error) {
		t.Helper()
		var err error
		qd.SessionOn(q, func(s backend.Session) { err = f(s) })
		if err != nil {
			t.Fatal(err)
		}
	}

	var rec backend.Recording
	in(func(s backend.Session) error {
		r, ok := s.(backend.Recorder)
		if !ok {
			t.Skip("the session records nothing")
		}
		var lerr error
		rec, err = backend.Record(r, func() { lerr = s.Launch(kern, 1, 32, ba, bb, bw, bo) })
		if lerr != nil {
			return lerr
		}
		return err
	})
	defer rec.Free()

	const rounds = 8
	c0 := ctr.DriverCalls()
	out := make([]byte, 32*4)
	for r := range rounds {
		a, bv := make([]float32, 32), make([]float32, 32)
		for j := range a {
			a[j], bv[j] = float32(100*r+j), float32(-3*j)
		}
		w := float32(7 * (r + 1))
		in(func(s backend.Session) error {
			for _, x := range []struct {
				buf backend.Buf
				p   []byte
			}{{ba, f32s(a)}, {bb, f32s(bv)}, {bw, f32s([]float32{w})}} {
				if err := s.Write(x.buf, x.p); err != nil {
					return err
				}
			}
			if err := s.(backend.Recorder).Replay(rec); err != nil {
				return err
			}
			return s.Read(bo, out)
		})
		for j := range 32 {
			got := math.Float32frombits(binary.LittleEndian.Uint32(out[4*j:]))
			if want := a[j] + bv[j] + w; got != want {
				t.Fatalf("round %d lane %d: %v, want %v: the replay read the writes before they landed", r, j, got, want)
			}
		}
	}
	c1 := ctr.DriverCalls()
	if w, c := c1.Writes-c0.Writes, c1.Copies-c0.Copies; w != 3*rounds || c != rounds {
		t.Errorf("%d rounds of three writes: %d writes in %d copies, want %d in %d", rounds, w, c, 3*rounds, rounds)
	}

	c0 = ctr.DriverCalls()
	got := make([]byte, 4)
	in(func(s backend.Session) error {
		for k := range 64 {
			if err := s.Write(word, f32s([]float32{float32(k)})); err != nil {
				return err
			}
		}
		return s.Read(word, got)
	})
	if v := math.Float32frombits(binary.LittleEndian.Uint32(got)); v != 63 {
		t.Errorf("64 writes to one word left %v, want 63: they ran out of order", v)
	}
	if c := ctr.DriverCalls().Copies - c0.Copies; c != 1 {
		t.Errorf("64 writes to one word took %d copies, want 1: each replaces the one before", c)
	}

	c0 = ctr.DriverCalls()
	got8 := make([]byte, 8)
	in(func(s backend.Session) error {
		for k := range 32 {
			if err := s.Write(pair, f32s([]float32{float32(k), float32(k)})); err != nil {
				return err
			}
			if err := s.WriteAt(pair, 4, f32s([]float32{float32(k) + 0.5})); err != nil {
				return err
			}
		}
		return s.Read(pair, got8)
	})
	lo := math.Float32frombits(binary.LittleEndian.Uint32(got8))
	hi := math.Float32frombits(binary.LittleEndian.Uint32(got8[4:]))
	if lo != 31 || hi != 31.5 {
		t.Errorf("64 partly overlapping writes left %v, %v, want 31, 31.5: they ran out of order", lo, hi)
	}
	if c := ctr.DriverCalls().Copies - c0.Copies; c != 64 {
		t.Errorf("64 partly overlapping writes took %d copies, want 64: a batch held two copies meeting in part", c)
	}

	c0 = ctr.DriverCalls()
	all := make([]float32, 200)
	in(func(s backend.Session) error {
		for k := range all {
			all[k] = float32(k*k) + 0.5
			if err := s.WriteAt(wide, 4*k, f32s(all[k:k+1])); err != nil {
				return err
			}
		}
		return nil
	})
	if c := ctr.DriverCalls().Copies - c0.Copies; c != 4 {
		t.Errorf("200 writes to distinct words took %d copies, want 4 batches of 64", c)
	}
	back := make([]byte, 200*4)
	if err := wide.Read(back); err != nil {
		t.Fatal(err)
	}
	for k, want := range all {
		if v := math.Float32frombits(binary.LittleEndian.Uint32(back[4*k:])); v != want {
			t.Fatalf("word %d read outside the queue: %v, want %v: the session ended with its writes held", k, v, want)
		}
	}
}
