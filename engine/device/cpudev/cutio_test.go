package cpudev

import (
	"testing"
	"unsafe"

	"github.com/jitllm/jitllm/graph"
)

// cutRestOf is the second half of a block of three residual streams and a
// side input, cut: its inputs the cut row, streams 1 and 2 and the side row,
// its outputs the three streams. Its one op reads the stream named by
// reads (0 for none) and the side row.
func cutRestOf(reads graph.ValueID) *graph.Graph {
	g := &graph.Graph{}
	for _, n := range []string{"cut", "s1", "s2", "ple", "y", "o0", "o1", "o2"} {
		g.Values = append(g.Values, graph.Value{Name: n, Width: 4})
	}
	g.In = []graph.ValueID{0, 1, 2, 3}
	g.Out = []graph.ValueID{5, 6, 7}
	in := []graph.ValueID{0, 3}
	if reads != 0 {
		in = append(in, reads)
	}
	g.Ops = []graph.Op{{Kind: graph.OpAdd, In: in, Out: []graph.ValueID{4}}}
	return g
}

// TestCutIOBindsEveryStream holds cutIO to the second half of a block of
// several streams cut in two: the cut row, the side row, and each stream
// written where the rows hold it, and a stream the half reads as its own
// input read from a copy -- its output is the same plane, and the form's
// buffers are apart -- while one it does not read is left where it is.
func TestCutIOBindsEveryStream(t *testing.T) {
	const n, w, stride = 2, 4, 16
	for _, tc := range []struct {
		name  string
		reads graph.ValueID
		bits  uint64
	}{{"none", 0, 0}, {"stream 1", 1, 1 << 1}, {"stream 2", 2, 1 << 2}} {
		t.Run(tc.name, func(t *testing.T) {
			g := cutRestOf(tc.reads)
			if got := cutReads(g); got != tc.bits {
				t.Fatalf("cutReads = %b, want %b", got, tc.bits)
			}
			x := make([]float32, 3*stride)
			for i := range x {
				x[i] = float32(i + 1)
			}
			cut, side := make([]float32, n*w), make([]float32, n*w)
			b := &Bound{N: n, Stride: stride, IO: make([]unsafe.Pointer, 7)}
			var bl Blocks
			bl.cutIO(b, g, tc.bits, cut, side, x)
			at := func(k int) unsafe.Pointer { return unsafe.Pointer(&x[k*stride]) }
			if b.IO[0] != unsafe.Pointer(&cut[0]) || b.IO[3] != unsafe.Pointer(&side[0]) {
				t.Error("the cut row or the side row is not bound")
			}
			for k := range 3 {
				if b.IO[4+k] != at(k) {
					t.Errorf("stream %d is written elsewhere than its plane", k)
				}
			}
			for k := 1; k < 3; k++ {
				copied := tc.bits&(1<<k) != 0
				if (b.IO[k] != at(k)) != copied {
					t.Errorf("stream %d: read from a copy is %v, want %v", k, b.IO[k] != at(k), copied)
				}
				if copied {
					for i := range n * w {
						if got := *(*float32)(unsafe.Add(b.IO[k], 4*i)); got != x[k*stride+i] {
							t.Fatalf("the copy of stream %d holds %v at %d, the plane %v", k, got, i, x[k*stride+i])
						}
					}
				}
			}
		})
	}
}
