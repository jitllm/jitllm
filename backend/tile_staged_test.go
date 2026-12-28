package backend_test

import (
	"encoding/binary"
	"fmt"
	"github.com/jitllm/jitllm/internal/testdevices"
	"math"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/composer/ptx"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/internal/oracle"
)

// stagedGuard is the words past the product the kernel must not write: the
// output buffer holds them, poisoned, and they are read back with the result.
const stagedGuard = 16

// stagedTile is one product of binary16 tiles read from a shared array: A is
// m x k and B k x n, each laid out row-major or column-major at an offset of
// eight components and a stride of its own, every component outside the
// matrices NaN.
type stagedTile struct {
	m, n, k      int
	aCol, bCol   bool
	collective   bool
	aOff, bOff   int
	aStr, bStr   int
	aLen, bLen   int
	sharedWords  int
	aMajor, bMaj int
}

func newStagedTile(m, n, k int, aCol, bCol, collective bool) stagedTile {
	round := func(x int) int { return (x + 7) &^ 7 }
	s := stagedTile{m: m, n: n, k: k, aCol: aCol, bCol: bCol, collective: collective, aMajor: m, bMaj: k}
	s.aStr = round(k) + 8
	if aCol {
		s.aMajor, s.aStr = k, round(m)+8
	}
	s.bStr = round(n) + 8
	if bCol {
		s.bMaj, s.bStr = n, round(k)+8
	}
	s.aOff = 8
	s.aLen = s.aMajor * s.aStr
	s.bOff = round(s.aOff + s.aLen + 8)
	s.bLen = s.bMaj * s.bStr
	s.sharedWords = (s.bOff + s.bLen + 8) / 2
	return s
}

func (s stagedTile) types() (a, b, acc ir.TileType) {
	return ir.TileType{Rows: s.m, Cols: s.k, Elem: ir.TileF16, Use: ir.TileA},
		ir.TileType{Rows: s.k, Cols: s.n, Elem: ir.TileF16, Use: ir.TileB},
		ir.TileType{Rows: s.m, Cols: s.n, Elem: ir.TileF32, Use: ir.TileAcc}
}

// kernel copies the halves of a global array into a shared one, loads A and
// B from it by the views above and stores their product.
func (s stagedTile) kernel() (*ir.Kernel, error) {
	aT, bT, cT := s.types()
	b := ir.New("stagedtile", [3]int{32, 1, 1})
	in := b.Param("in", ir.U32)
	out := b.ParamTile("out", ir.TileF32)
	st := b.Shared("st", ir.U32, s.sharedWords)
	tid := b.TID()
	last := b.Const(ir.U32, int64(s.sharedWords-1))
	for j := 0; 32*j < s.sharedWords; j++ {
		idx := b.Min(ir.U32, b.Add(ir.U32, tid, b.Const(ir.U32, int64(32*j))), last)
		b.Store(st, idx, b.Load(ir.U32, in, idx, 0), 0)
	}
	b.Barrier()
	load := b.TileLoadAligned8
	if s.collective {
		load = b.TileLoadCollective
	}
	a := load(aT, st, b.Const(ir.U32, int64(s.aOff)), b.Const(ir.U32, int64(s.aStr)), s.aCol)
	bv := load(bT, st, b.Const(ir.U32, int64(s.bOff)), b.Const(ir.U32, int64(s.bStr)), s.bCol)
	c := b.TileMMA(a, bv, b.TileSplat(cT, b.ConstF32(0)))
	b.TileStore(out, b.Const(ir.U32, 0), b.Const(ir.U32, int64(s.n)), c, false)
	return b.Done()
}

// ldmatrixLoads is how many ldmatrix instructions, and of them .trans, the
// kernel's PTX holds where the target has the instruction: one an x4, x2 or
// x1 run of each operand tile whose rows are sixteens.
func (s stagedTile) ldmatrixLoads() (total, trans int) {
	aT, bT, _ := s.types()
	for _, x := range []struct {
		t   ir.TileType
		col bool
	}{{aT, s.aCol}, {bT, s.bCol}} {
		if x.t.Rows%16 != 0 {
			continue
		}
		atoms := x.t.Rows / 8 * x.t.Cols / 8
		runs := atoms/4 + atoms%4/2 + atoms%2
		total += runs
		if x.col == (x.t.Use == ir.TileA) {
			trans += runs
		}
	}
	return total, trans
}

// TestStagedTileLoadsMatchReference reads A and B from a shared array in each
// of the four layouts, at an offset and a stride that are eights, through the
// collective load (ldmatrix where the card has it) and through word loads,
// and holds both to the oracle's product of the same matrices. Every component
// outside the matrices is NaN, the output starts as NaN with a poisoned guard
// past the tile, and the PTX is counted for the instruction the arm asks for,
// so a layout read wrong, a padding read, a store past the tile, or the wrong
// path taken is a failure and not a pass.
func TestStagedTileLoadsMatchReference(t *testing.T) {
	gpuLock(t)
	devs := backend.OpenForTest()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host")
	}
	shapes := [][3]int{{16, 8, 16}, {16, 16, 16}, {32, 16, 32}, {16, 24, 16}, {48, 8, 16}, {16, 16, 8}, {16, 8, 8}, {32, 32, 16}, {64, 16, 64}}
	ran, ldm := 0, 0
	for _, d := range devs {
		defer d.Close()
		if ok, _ := backend.LowersTile(d, backend.TileShape{M: 16, N: 16, K: 16, Elem: ir.TileF16, Acc: ir.TileF32}); !ok {
			continue
		}
		arch := ""
		if a, ok := d.(backend.Architected); ok && d.API() == "ptx" {
			arch = a.Arch()
		}
		for _, sh := range shapes {
			for _, aCol := range []bool{false, true} {
				for _, bCol := range []bool{false, true} {
					for _, collective := range []bool{false, true} {
						s := newStagedTile(sh[0], sh[1], sh[2], aCol, bCol, collective)
						name := fmt.Sprintf("%s/%dx%dx%d/aCol=%v/bCol=%v/collective=%v", d.API(), sh[0], sh[1], sh[2], aCol, bCol, collective)
						t.Run(name, func(t *testing.T) {
							k, err := s.kernel()
							if err != nil {
								t.Fatal(err)
							}
							if err := k.Validate(); err != nil {
								t.Fatal(err)
							}
							if arch != "" {
								src, err := ptx.Lower(k, arch)
								if err != nil {
									t.Fatal(err)
								}
								want, wantTrans := 0, 0
								if ptx.LdMatrixTiles(arch) && collective {
									want, wantTrans = s.ldmatrixLoads()
								}
								if got, trans := strings.Count(src, "ldmatrix.sync"), strings.Count(src, ".trans.shared"); got != want || trans != wantTrans {
									t.Fatalf("%d ldmatrix, %d of them .trans, want %d and %d", got, trans, want, wantTrans)
								}
								ldm += want
							}
							kern, err := d.Compile(k)
							if err != nil {
								t.Fatalf("compile: %v", err)
							}
							defer kern.Close()
							s.run(t, d, kern)
						})
						ran++
					}
				}
			}
		}
	}
	if ran == 0 {
		t.Skip("no device here multiplies binary16 tiles")
	}
	t.Logf("%d layouts ran, %d ldmatrix instructions counted in their PTX", ran, ldm)
}

func (s stagedTile) run(t *testing.T, d backend.Device, kern backend.Kernel) {
	t.Helper()
	val := func(i int) float64 { return float64((i*7)%11 - 5) }
	h := make([]uint16, 2*s.sharedWords)
	for i := range h {
		h[i] = 0x7E00
	}
	for r := 0; r < s.m; r++ {
		for c := 0; c < s.k; c++ {
			at := s.aOff + r*s.aStr + c
			if s.aCol {
				at = s.aOff + c*s.aStr + r
			}
			h[at] = f16bits(float32(val(r*s.k + c)))
		}
	}
	for r := 0; r < s.k; r++ {
		for c := 0; c < s.n; c++ {
			at := s.bOff + r*s.bStr + c
			if s.bCol {
				at = s.bOff + c*s.bStr + r
			}
			h[at] = f16bits(float32(val(r*s.n + c + 3)))
		}
	}
	inBytes := make([]byte, 4*s.sharedWords)
	for i, x := range h {
		binary.LittleEndian.PutUint16(inBytes[2*i:], x)
	}
	outBytes := make([]byte, 4*(s.m*s.n+stagedGuard))
	for i := 0; i < s.m*s.n; i++ {
		binary.LittleEndian.PutUint32(outBytes[4*i:], 0x7FC00000)
	}
	for i := s.m * s.n; i < s.m*s.n+stagedGuard; i++ {
		binary.LittleEndian.PutUint32(outBytes[4*i:], 0xDEADBEEF)
	}
	var bufs []backend.Buf
	for _, p := range [][]byte{inBytes, outBytes} {
		b, err := d.Alloc(len(p))
		if err != nil {
			t.Fatal(err)
		}
		defer b.Free()
		if err := b.Write(p); err != nil {
			t.Fatal(err)
		}
		bufs = append(bufs, b)
	}
	if err := kern.Launch(1, 32, bufs[0], bufs[1]); err != nil {
		t.Fatalf("launch: %v", err)
	}
	if err := bufs[1].Read(outBytes); err != nil {
		t.Fatal(err)
	}
	// The reference is the oracle's compensated f32 dot of the same matrices,
	// A's rows as the activation rows and B's columns as the weight rows, so
	// the kernel is held to an independent METHOD and not to this test's own
	// arithmetic (RULE 8b).
	x := make([]float32, s.m*s.k)
	for r := 0; r < s.m; r++ {
		for i := 0; i < s.k; i++ {
			x[r*s.k+i] = float32(val(r*s.k + i))
		}
	}
	w := make([]byte, 2*s.n*s.k)
	for c := 0; c < s.n; c++ {
		for i := 0; i < s.k; i++ {
			binary.LittleEndian.PutUint16(w[2*(c*s.k+i):], f16bits(float32(val(i*s.n+c+3))))
		}
	}
	want := make([]float32, s.m*s.n)
	if err := oracle.MatMul(want, quant.F16, w, x, s.m, s.n, s.k); err != nil {
		t.Fatal(err)
	}
	for r := 0; r < s.m; r++ {
		for c := 0; c < s.n; c++ {
			ref := float64(want[r*s.n+c])
			if math.IsNaN(ref) {
				t.Fatalf("element (%d,%d): the reference is NaN", r, c)
			}
			got := float64(math.Float32frombits(binary.LittleEndian.Uint32(outBytes[4*(r*s.n+c):])))
			if math.IsNaN(got) || math.Abs(got-ref) > 1e-3 {
				t.Fatalf("element (%d,%d) is %v, want %v", r, c, got, ref)
			}
		}
	}
	for i := s.m * s.n; i < s.m*s.n+stagedGuard; i++ {
		if g := binary.LittleEndian.Uint32(outBytes[4*i:]); g != 0xDEADBEEF {
			t.Fatalf("word %d past the %dx%d product is %#x: the store wrote past its tile",
				i-s.m*s.n, s.m, s.n, g)
		}
	}
}
