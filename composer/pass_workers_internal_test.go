package composer

import (
	"fmt"
	"testing"

	"github.com/jitllm/jitllm/composer/ir"
)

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

// TestWorkersCutsRowsOwnSheetsByTheirCost holds the tiles Workers cuts a
// kernel held to a call's rows into. Where a weight's address follows the
// step's row (each row reads a sheet picked for it), every row is a call of
// every tile, and the tiles are the cut, from Tile's up, whose busiest
// worker costs the fewest words at the launch the device measured
// (sheetParts); where the address does not follow the row, or the device
// measured no launch, the tiles stay at most Tile rows. Each weight height
// is swept, ragged ones among them, at a step of one row, of eight and of
// sixty-four, and at a launch of a few words and of many. Every cut divides
// the height in whole units and costs no more than any other admissible
// one. A step of sixty-four rows already gives each of fourteen workers its
// calls, and keeps Tile's tiles at either launch; a step of one row of 512
// on a few words' launch is cut into 32, where Tile's 8 leave six workers
// idle. The violation: the cut sized for the workers
// whatever the rows (workerParts), which cuts the sixty-four-row step.
func TestWorkersCutsRowsOwnSheetsByTheirCost(t *testing.T) {
	const slots = 14
	p := Workers{Rows: 16, Tile: 64}
	for _, launch := range []int{0, 64, 1 << 16} {
		dev := Device{Kind: DeviceCPU, Slots: slots, Lanes: 8, ExactDiv: true, Launch: launch}
		for _, steps := range []int{1, 8, 64} {
			for _, rows := range []int{16, 48, 64, 128, 208, 512, 768, 1024, 2048} {
				for _, picked := range []bool{false, true} {
					axis := 1
					if picked {
						axis = 0
					}
					k := Kernel{Kind: PrimReduce, Space: []int{steps, rows}, Calls: 1, RowsHeld: true, Loops: []Loop{{Trip: 64, Parent: -1}},
						Bufs:  []Buf{{Operand: Operand{Kind: OperandWeight}}},
						Nodes: []Node{{Op: OpCoord, A: axis, Type: ir.U32}, {Op: OpLoad, Buf: 0, A: 0, Type: ir.U32}}}
					if got := k.sheetPerRow(); got != picked {
						t.Fatalf("%d rows: sheetPerRow %v for a weight addressed by axis %d", rows, got, axis)
					}
					words := k.weightWords() * float64(k.Elements())
					out, err := p.Apply([]*Kernel{&k}, dev)
					if err != nil {
						t.Fatal(err)
					}
					tiles := 1
					if m := out[0]; m.Calls == 2 {
						tiles = m.Space[1]
						if !m.TileMajor || tiles*m.Space[2] != rows || m.Space[2]%p.Rows != 0 {
							t.Fatalf("launch %d, %d steps, %d rows, picked %v: cut %v", launch, steps, rows, picked, m.Space)
						}
					}
					at := tileParts(rows, p.Rows, p.Tile)
					name := func() string {
						return fmt.Sprintf("launch %d, a step of %d rows, %d weight rows, picked %v", launch, steps, rows, picked)
					}
					if !picked || launch == 0 {
						if tiles != at {
							t.Fatalf("%s: %d tiles, want Tile's %d", name(), tiles, at)
						}
						continue
					}
					cost := func(n int) float64 {
						calls := steps * n
						return float64((calls+slots-1)/slots) * (float64(launch)/slots + words/float64(calls))
					}
					if tiles < at {
						t.Fatalf("%s: %d tiles, fewer than Tile's %d", name(), tiles, at)
					}
					for n := at; n*p.Rows <= rows; n++ {
						if rows%n == 0 && (rows/n)%p.Rows == 0 && cost(n) < cost(tiles) {
							t.Fatalf("%s: %d tiles cost %.0f words, %d cost %.0f", name(), tiles, cost(tiles), n, cost(n))
						}
					}
					if steps == 64 && tiles != at {
						t.Fatalf("%s: %d tiles; the step's rows give every worker its calls, want Tile's %d", name(), tiles, at)
					}
					if steps == 1 && launch == 64 && rows == 512 && tiles != 32 {
						t.Fatalf("%s: %d tiles, want 32: Tile's 8 leave six of %d workers idle", name(), tiles, slots)
					}
				}
			}
		}
	}
}
