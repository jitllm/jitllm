package composer

import "testing"

// TestWorkersDealsAWeightlessKernel holds the cut Workers makes of a map or
// reduction reading no weight: one giving each worker Least or more is cut
// into calls along its outermost axis holding a worker's share, a ragged or
// prime extent into calls that divide it, a map's lane axis never, and a
// reduction's last axis only in whole units of Rows. A kernel short of
// Least, or one reading a weight, keeps one call. The violation: a Least of
// zero turns the dealing off, and every case that cut must then keep one
// call.
func TestWorkersDealsAWeightlessKernel(t *testing.T) {
	const slots, least = 12, 64
	dev := Device{Kind: DeviceCPU, Slots: slots, Lanes: 8, ExactDiv: true}
	loop := []Loop{{Trip: 128}}
	weight := []Buf{{Operand: Operand{Kind: OperandWeight}}}
	for _, tc := range []struct {
		name  string
		k     Kernel
		cut   int
		calls int
		unit  int
	}{
		{name: "map over heads", k: Kernel{Kind: PrimMap, Space: []int{64, 128}}, cut: 0},
		{name: "prime heads", k: Kernel{Kind: PrimMap, Space: []int{13, 128}}, cut: 0, calls: 13},
		{name: "outer axis of one", k: Kernel{Kind: PrimMap, Space: []int{1, 7, 128}}, cut: 1, calls: 7},
		{name: "reduction rows", k: Kernel{Kind: PrimReduce, Space: []int{96}, Loops: loop}, cut: 0, unit: 16},
		{name: "reduction over heads", k: Kernel{Kind: PrimReduce, Space: []int{32, 128}, Loops: loop}, cut: 0},
		{name: "short of least", k: Kernel{Kind: PrimMap, Space: []int{12, 63}}, cut: -1},
		{name: "reads a weight", k: Kernel{Kind: PrimMap, Space: []int{64, 128}, Bufs: weight}, cut: -1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, on := range []bool{true, false} {
				p := Workers{Rows: 16, Tile: 64}
				if on {
					p.Least = least
				}
				k := tc.k
				k.Space = append([]int(nil), tc.k.Space...)
				out, err := p.Apply([]*Kernel{&k}, dev)
				if err != nil {
					t.Fatal(err)
				}
				if len(out) != 1 {
					t.Fatalf("Least %d: %d kernels, want 1", p.Least, len(out))
				}
				got := out[0]
				if !on || tc.cut < 0 {
					if got.Calls != 0 || len(got.Space) != len(tc.k.Space) {
						t.Fatalf("Least %d: cut into calls %v (Calls %d), want the kernel whole", p.Least, got.Space, got.Calls)
					}
					continue
				}
				if got.Calls != 1 || len(got.Space) != len(tc.k.Space)+1 {
					t.Fatalf("not cut: space %v, Calls %d", got.Space, got.Calls)
				}
				calls, chunk := got.Space[0], got.Space[tc.cut+1]
				if calls < 2 || calls*chunk != tc.k.Space[tc.cut] {
					t.Fatalf("axis %d of %d cut into %d calls of %d", tc.cut, tc.k.Space[tc.cut], calls, chunk)
				}
				if tc.calls > 0 && calls != tc.calls {
					t.Fatalf("%d calls, want %d", calls, tc.calls)
				}
				if tc.unit > 0 && chunk%tc.unit != 0 {
					t.Fatalf("a call holds %d of the reduction's rows, not whole units of %d", chunk, tc.unit)
				}
				if calls > callsAWorker*slots {
					t.Fatalf("%d calls for %d workers", calls, slots)
				}
				for a, s := range tc.k.Space {
					if a != tc.cut && got.Space[a+1] != s {
						t.Fatalf("axis %d changed: %v from %v", a, got.Space, tc.k.Space)
					}
				}
				if tc.k.Kind == PrimMap && len(tc.k.Loops) == 0 && tc.cut == len(tc.k.Space)-1 {
					t.Fatal("a map's lane axis was cut")
				}
			}
		})
	}
}
