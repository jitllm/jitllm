package composer_test

import (
	"encoding/binary"
	"fmt"
	"github.com/jitllm/jitllm/internal/testdevices"
	"math"
	"math/rand"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/oracle"
	"github.com/jitllm/jitllm/internal/testlock"
)

// tiledFormats are the weight formats the row-tile gates form a projection
// over: a float matrix and the packed types of the served models.
func tiledFormats() []quant.Type {
	return []quant.Type{quant.F32, quant.Q8_0, quant.Q3_K, quant.Q4_K, quant.Q5_K, quant.Q6_K, quant.IQ4_XS, quant.Q2_K, quant.IQ2_XXS, quant.IQ2_XS, quant.IQ2_S, quant.IQ3_XXS, quant.IQ3_S, quant.IQ1_S, quant.IQ1_M}
}

// ffnBlock is a Llama-shaped block's MLP at the model's widths: a norm, gate
// and up, SiLU, down and the residual add.
func ffnBlock(embd, ffn int) *graph.Graph {
	b := graph.New()
	b.G.Block = 0
	x := b.In("x", embd)
	n := b.Norm(x, jlm.RoleFFNNorm, 1e-5)
	gate := b.MatVec(n, jlm.RoleFFNGate, ffn)
	up := b.MatVec(n, jlm.RoleFFNUp, ffn)
	b.Out(b.Add(x, b.MatVec(siluMul(b, gate, up, ffn), jlm.RoleFFNDown, embd)))
	return b.G
}

// TestRowTilesHoldTheOps forms a Llama-3.2-1B-shaped MLP over Q4_K, Q6_K and
// Q8_0 weights at a prompt chunk's rows -- ragged counts among them, whose
// last tile is guarded -- with int8 and with float activations, on a device
// of CUDA's statement and one of Vulkan's: from 128 rows on the largest
// kernel's op count stays within 1% at capacities the tiles divide (an
// address constant's form, a tail's guard; at one they do not, its rows
// keep their clamps),
// from two rows on every projection is tiled (in each band of rows formed
// beside the capacity's), and no kernel passes
// 1,000 ops. At one row nothing is tiled. No projection has a second
// kernel for few rows (a width tier): a call of any rows runs the one form,
// held to its rows. With the pass off every row loads the weight itself, at
// eight times the weight loads a row or more: the gate sees it.
func TestRowTilesHoldTheOps(t *testing.T) {
	cuda := composer.Device{Kind: composer.DeviceGPU, GroupShared: 48 << 10, Slots: 80 * 2048, Lanes: 32, Units: 80, ExactDiv: true}
	formats := func(typ jlm.Type) map[jlm.Role]jlm.Type {
		return map[jlm.Role]jlm.Type{jlm.RoleFFNGate: typ, jlm.RoleFFNUp: typ, jlm.RoleFFNDown: typ, jlm.RoleFFNNorm: jlm.TypeF32}
	}
	for _, typ := range []jlm.Type{jlm.TypeQ4S, jlm.TypeQ6S, jlm.TypeQ8} {
		for _, d := range []composer.Device{cuda, {Kind: composer.DeviceGPU, GroupShared: 48 << 10, Lanes: 32}} {
			for _, float := range []bool{false, true} {
				// Siblings off: a launch of several projections holds the ops
				// of each (TestCapacitySiblingsLaunchAsOneRow).
				reg := without("siblings")
				if float {
					reg = reg.WithoutInt8(composer.DeviceGPU)
				}
				name := fmt.Sprintf("%v/units %d/float %v", typ, d.Units, float)
				var held []int
				for _, R := range []int{1, 3, 7, 31, 33, 100, 128, 256, 511, 512} {
					_, codes, err := reg.Form(composer.Request{Graph: ffnBlock(2048, 8192), Formats: formats(typ),
						Step: composer.Step{Rows: R, Page: 64, Keys: 1, ActWindow: 32}, Device: d})
					if err != nil {
						t.Fatalf("%s at %d rows: %v", name, R, err)
					}
					largest, few, roles := 0, 0, map[jlm.Role]bool{}
					for _, c := range codes {
						largest = max(largest, len(c.GPU.Ops))
						if strings.Contains(c.Name, ".few") {
							few++
						}
						if slices.Contains(c.Passes, "rowtiles") {
							for _, b := range c.Binds {
								if b.Operand.Kind == composer.OperandWeight && b.Operand.Role != jlm.RoleFFNNorm {
									roles[b.Operand.Role] = true
								}
							}
						}
					}
					tiled := len(roles)
					switch {
					case R == 1 && tiled != 0:
						t.Fatalf("%s: %d kernels tiled at one row", name, tiled)
					case R > 1 && tiled != 3:
						t.Fatalf("%s at %d rows: %d of 3 projections tiled", name, R, tiled)
					case few != 0:
						t.Fatalf("%s at %d rows: %d kernels formed for few rows beside their projection's: a width tier", name, R, few)
					case largest > 1000:
						t.Fatalf("%s at %d rows: a kernel of %d ops", name, R, largest)
					}
					if R >= 128 && R&(R-1) == 0 {
						held = append(held, largest)
					}
					t.Logf("%s at %d rows: %d kernels, the largest %d ops, %d tiled", name, R, len(codes), largest, tiled)
				}
				if 100*slices.Max(held) > 101*slices.Min(held) {
					t.Fatalf("%s: the largest kernel runs from %d to %d ops past 128 rows", name, slices.Min(held), slices.Max(held))
				}
			}
		}
	}
	// What the pass saves is the weight's loads: a tile's rows read each
	// word once. With it off every row loads the weight itself, and the
	// projections' loads a row grow by the tile's rows: eight times or more.
	// Siblings off: WeightLoads counts a launch's every thread at each
	// share's loads.
	for _, d := range []composer.Device{cuda, {Kind: composer.DeviceGPU, GroupShared: 48 << 10, Lanes: 32}} {
		for _, float := range []bool{false, true} {
			loads := func(off bool) int {
				reg := without("siblings")
				if float {
					reg = reg.WithoutInt8(composer.DeviceGPU)
				}
				if off {
					p := reg.Profile(composer.DeviceGPU)
					p.Off = map[string]bool{"rowtiles": true, "siblings": true}
					reg.SetProfile(composer.DeviceGPU, p)
				}
				n, err := composer.WeightLoads(reg, composer.Request{Graph: ffnBlock(2048, 8192), Formats: formats(jlm.TypeQ4S),
					Step: composer.Step{Rows: 32, Page: 64, Keys: 1, ActWindow: 32}, Device: d})
				if err != nil {
					t.Fatal(err)
				}
				return n / 32
			}
			on, off := loads(false), loads(true)
			if on == 0 || off < 8*on {
				t.Fatalf("units %d/float %v: the weight loads a row at 32 rows are %d with the pass and %d without: the gate cannot see it",
					d.Units, float, on, off)
			}
			t.Logf("units %d/float %v: the weight loads a row at 32 rows, %d with the pass and %d without", d.Units, float, on, off)
		}
	}
	// The device's registers size the tile: a V100's 32 a thread hold the
	// sixteen rows a device stating none takes, and four hold two.
	sized := map[int]int{}
	for _, regs := range []int{0, 32, 4} {
		d := cuda
		d.Regs = regs
		_, codes, err := composer.Default().Form(composer.Request{Graph: ffnBlock(2048, 8192), Formats: formats(jlm.TypeQ4S),
			Step: composer.Step{Rows: 512, Page: 64, Keys: 1, ActWindow: 32}, Device: d})
		if err != nil {
			t.Fatal(err)
		}
		for _, c := range codes {
			if slices.Contains(c.Passes, "rowtiles") {
				sized[regs] = max(sized[regs], len(c.GPU.Ops))
			}
		}
	}
	if sized[0] == 0 || sized[32] != sized[0] || sized[4] >= sized[32] {
		t.Fatalf("the largest tiled kernel at 512 rows: %d ops with no registers stated, %d at 32 a thread, %d at 4",
			sized[0], sized[32], sized[4])
	}
	t.Logf("the largest tiled kernel at 512 rows: %d ops with no registers stated or 32 a thread, %d at 4", sized[32], sized[4])
}

// TestComposedGPUWideRowsAreTheirOwn forms a projection whose rows are wide
// enough to fill a device unsplit -- 65536 outputs of 64 floats, a head's
// shape -- at a capacity of 16 rows on every device present, and runs it at
// calls of 1 to 5 and 16 rows: each call's rows are bit for bit those of
// the call of the most rows its band runs (bandTop), and within NMSE 1e-9
// of the capacity's call's. The input's rows moved by one must part a call
// from the capacity's: the comparison sees a row that is not its own.
// FloatTiles is removed: it takes a float32 projection over rows first.
func TestComposedGPUWideRowsAreTheirOwn(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the gate runs on one")
	}
	const guard, n, k, R = 64, 65536, 64, 16
	for _, d := range devs {
		defer d.Close()
		t.Run(d.API(), func(t *testing.T) {
			dev := gpuDevice(d)
			rng := rand.New(rand.NewSource(47))
			w := tiledWeights(quant.F32, layout.Float32, n, k, rng)
			qs, dw, sc, err := layout.PackWeights(layout.Float32, w, n, k)
			if err != nil {
				t.Fatal(err)
			}
			planes := [3][]uint32{qs, dw, sc}
			b := graph.New()
			in := b.In("x", k)
			out := b.MatVec(in, jlm.RoleOutput, n)
			b.Out(out)
			_, formed, err := withoutFloatTiles(composer.Default()).Form(composer.Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleOutput: jlm.TypeF32},
				Step: composer.Step{Rows: R, Page: 64, Keys: 1, ActWindow: 32}, Device: dev})
			if err != nil {
				t.Fatal(err)
			}
			op, err := compileLone(d, formed)
			if err != nil {
				t.Fatal(err)
			}
			defer op.close()
			x := make([]float32, R*k)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
			}
			run := func(L int, x []float32) []float32 {
				xs := make([]float32, R*k)
				copy(xs, x[:L*k])
				for i := L * k; i < len(xs); i++ {
					xs[i] = math.Float32frombits(guardWord)
				}
				res, _, err := runGraphRows(d, formed, op.kerns, in, out, xs, R*n, guard, planes, L)
				if err != nil {
					t.Fatal(err)
				}
				return res[:L*n]
			}
			full := run(R, x)
			calls := []int{1, 2, 3, 4, 5, R}
			for _, L := range calls {
				got := run(L, x)
				top, ref := bandTop(formed, calls, L), full
				if top != R {
					ref = run(top, x)
				}
				for i, v := range got {
					if math.Float32bits(v) != math.Float32bits(ref[i]) {
						t.Fatalf("a call of %d rows writes row %d's element %d as %08x, a call of %d as %08x",
							L, i/n, i%n, math.Float32bits(v), top, math.Float32bits(ref[i]))
					}
				}
				for row := range L {
					if e := gpuNMSE(got[row*n:(row+1)*n], full[row*n:(row+1)*n]); math.IsNaN(e) || !(e < 1e-9) {
						t.Fatalf("a call of %d rows: row %d reads NMSE %.3e against the capacity's call", L, row, e)
					}
				}
			}
			rot := append(slices.Clone(x[k:3*k]), x[:k]...)
			if got := run(3, rot); slices.Equal(got[:n], full[:n]) {
				t.Fatal("a call with the input's rows moved by one wrote row 0 as the capacity's call did: the gate cannot see it")
			}
			t.Logf("%s: calls of 1 to 5 and 16 rows bit for bit within their bands", d.API())
		})
	}
}

// bandTop is the most rows among calls that launch the codes a call of L
// rows launches. A band of few rows is a form of its own (its sums cut for
// its rows), so a call is held bit for bit to its band's, and to other
// bands' calls by its error.
func bandTop(codes []composer.Code, calls []int, L int) int {
	top := L
	for _, M := range calls {
		if M > top && !slices.ContainsFunc(codes, func(c composer.Code) bool { return c.RunsAtSome(L) != c.RunsAtSome(M) }) {
			top = M
		}
	}
	return top
}

func withoutFloatTiles(r *composer.Registry) *composer.Registry {
	p := r.Profile(composer.DeviceGPU)
	p.Passes = slices.DeleteFunc(slices.Clone(p.Passes), func(x composer.Pass) bool {
		_, ok := x.(composer.FloatTiles)
		return ok
	})
	r.SetProfile(composer.DeviceGPU, p)
	return r
}

// tiledWeights is rows of k of t, random, with finite scales near one.
func tiledWeights(t quant.Type, q layout.Quant, rows, k int, rng *rand.Rand) []byte {
	if t == quant.F32 {
		b := make([]byte, 4*rows*k)
		for i := range rows * k {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(float32(rng.NormFloat64())))
		}
		return b
	}
	f16At := map[layout.Quant][]int{layout.Q8_0: {0}, layout.Q4_K: {0, 2}, layout.Q5_K: {0, 2}, layout.Q3_K: {108}, layout.Q6_K: {208}, layout.IQ4XS: {0}, layout.Q2K: {80, 82}, layout.IQ2XXS: {0}, layout.IQ2XS: {0}, layout.IQ2S: {0}, layout.IQ3XXS: {0}, layout.IQ3S: {0}, layout.IQ1S: {0}}
	nblk, bb := k/q.Elems(), q.BlockBytes()
	raw := make([]byte, rows*nblk*bb)
	rng.Read(raw)
	for i := range rows * nblk {
		for _, off := range f16At[q] {
			binary.LittleEndian.PutUint16(raw[i*bb+off:], uint16(0x2000|rng.Intn(0x0C00)))
		}
		if q == layout.IQ1M {
			// IQ1_M's d: the top nibbles of its last four half-words.
			h := uint16(0x2000 | rng.Intn(0x0C00))
			for j := range 4 {
				o := (i+1)*bb - 7 + 2*j
				raw[o] = raw[o]&0x0F | byte(h>>(4*j)&0xF)<<4
			}
		}
	}
	return raw
}

// TestComposedGPURowTiles forms a projection of 2048 rows of 256 at a
// capacity of 512 rows, at one of 100 (its tiles' last starting a tile
// before its end) and at decode's one row, on every device
// present, over a float matrix and every packed format of the served
// models, with int8 and with float activations, and runs the one form at
// every count of rows a call may state -- 1, 3, 7, 31, 33, 100, 511 and 512,
// the rows past them poisoned -- each row held to the oracle and bit for bit
// to its value in the call of the most rows its band runs (bandTop),
// and every word past the call's rows, to the capacity and the guard after
// it, untouched.
// The decode form runs its one row the same way. Three violations must
// fail: the weight's words moved by one, the input's rows moved by one, and
// a call stating one row more than its input holds (the threads past the
// call's rows not held).
// FloatTiles is removed: it takes a float32 projection over rows first.
func TestComposedGPURowTiles(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the gate runs on one")
	}
	const guard, capacity = 64, 512
	calls := []int{1, 3, 7, 31, 33, 100, 511, 512}
	// Every format at 2048 rows of 256, a router's shape: 128 rows of
	// 2048 floats, a sum long enough that a pass would block it, and a
	// hyper-connection's: four rows of 2048 floats, fewer outputs than a
	// subgroup, each sum cut over a workgroup.
	type shape struct {
		typ  quant.Type
		n, k int
	}
	var shapes []shape
	for _, typ := range tiledFormats() {
		shapes = append(shapes, shape{typ, 2048, 256})
	}
	shapes = append(shapes, shape{quant.F32, 128, 2048}, shape{quant.F32, 4, 2048})
	for _, d := range devs {
		defer d.Close()
		t.Run(d.API(), func(t *testing.T) {
			dev := gpuDevice(d)
			rng := rand.New(rand.NewSource(43))
			ran, tiledRan := 0, 0
			for _, sh := range shapes {
				typ, n, k := sh.typ, sh.n, sh.k
				jt, ok := jlm.TypeOf(typ)
				q, qok := layout.QuantOf(typ)
				if typ == quant.F32 {
					jt, q, ok, qok = jlm.TypeF32, layout.Float32, true, true
				}
				if !ok || !qok {
					t.Fatalf("%v has no container type or kernel format", typ)
				}
				w := tiledWeights(typ, q, n, k, rng)
				qs, dw, sc, err := layout.PackWeights(q, w, n, k)
				if err != nil {
					t.Fatal(err)
				}
				planes := [3][]uint32{qs, dw, sc}
				moved := [3][]uint32{append(qs[1:len(qs):len(qs)], qs[0]), dw, sc}
				x := make([]float32, capacity*k)
				for i := range x {
					x[i] = float32(rng.NormFloat64() * math.Exp2(float64(rng.Intn(9)-4)))
				}
				for _, float := range []bool{false, true} {
					r := withoutFloatTiles(composer.Default())
					if float {
						r = r.WithoutInt8(composer.DeviceGPU)
					}
					want := make([]float32, capacity*n)
					if float || typ == quant.F32 {
						if err := oracle.MatMul(want, typ, w, x, capacity, n, k); err != nil {
							t.Fatal(err)
						}
					} else {
						want = int8Projection(t, typ, w, x, n, k, 32, false)
					}
					for _, R := range []int{1, 100, capacity} {
						name := fmt.Sprintf("%v %dx%d/float %v/%d rows", typ, n, k, float, R)
						b := graph.New()
						in := b.In("x", k)
						out := b.MatVec(in, jlm.RoleAttnQ, n)
						b.Out(out)
						_, formed, err := r.Form(composer.Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleAttnQ: jt},
							Step: composer.Step{Rows: R, Page: 64, Keys: 1, ActWindow: 32}, Device: dev})
						if err != nil {
							t.Fatalf("%s: forming: %v", name, err)
						}
						tiled := false
						for _, c := range formed {
							tiled = tiled || slices.Contains(c.Passes, "rowtiles")
						}
						if tiled != (R > 1) {
							t.Fatalf("%s: tiled %v", name, tiled)
						}
						op, err := compileLone(d, formed)
						if err != nil {
							t.Fatalf("%s: %v", name, err)
						}
						// The call's rows, the rest of the capacity poisoned.
						input := func(L int, x []float32) []float32 {
							in := make([]float32, R*k)
							copy(in, x[:L*k])
							for i := L * k; i < len(in); i++ {
								in[i] = math.Float32frombits(guardWord)
							}
							return in
						}
						run := func(L, stated int, x []float32, pl [3][]uint32) ([]float32, bool) {
							rows := stated
							if R == 1 {
								rows = 0
							}
							res, tail, err := runGraphRows(d, formed, op.kerns, in, out, input(L, x), R*n, guard, pl, rows)
							if err != nil {
								t.Fatalf("%s: %v", name, err)
							}
							clean := true
							for _, v := range res[L*n:] {
								clean = clean && math.Float32bits(v) == guardWord
							}
							for _, v := range tail {
								clean = clean && v == guardWord
							}
							return res[:L*n], clean
						}
						full, _ := run(R, R, x, planes)
						within := append(slices.DeleteFunc(slices.Clone(calls), func(L int) bool { return L > R }), R)
						for _, L := range within {
							got, clean := run(L, L, x, planes)
							top, ref := bandTop(formed, within, L), full
							if top != R {
								ref, _ = run(top, top, x, planes)
							}
							for i, v := range got {
								if math.Float32bits(v) != math.Float32bits(ref[i]) {
									t.Fatalf("%s: a call of %d rows writes row %d's element %d as %08x, a call of %d rows as %08x",
										name, L, i/n, i%n, math.Float32bits(v), top, math.Float32bits(ref[i]))
								}
							}
							if !clean {
								t.Fatalf("%s: a call of %d rows wrote past them", name, L)
							}
							for row := range L {
								if e := gpuNMSE(got[row*n:(row+1)*n], want[row*n:(row+1)*n]); math.IsNaN(e) || !(e < 1e-9) {
									t.Fatalf("%s: a call of %d rows: row %d reads NMSE %.3e against the oracle", name, L, row, e)
								}
							}
							ran++
							if tiled {
								tiledRan++
							}
						}
						L := min(R, 33)
						if got, _ := run(L, L, x, moved); !(gpuNMSE(got, want[:L*n]) > 1e-6) {
							t.Fatalf("%s: with the weight's words moved by one the NMSE is %.3e", name, gpuNMSE(got, want[:L*n]))
						}
						if R > 1 {
							rot := append(slices.Clone(x[k:L*k]), x[:k]...)
							if got, _ := run(L, L, rot, planes); !(gpuNMSE(got, want[:L*n]) > 1e-6) {
								t.Fatalf("%s: with the input's rows moved by one the NMSE is %.3e", name, gpuNMSE(got, want[:L*n]))
							}
							if _, clean := run(L, L+1, x, planes); clean {
								t.Fatalf("%s: a call stating %d rows over %d wrote nothing past them: the gate cannot see a thread not held",
									name, L+1, L)
							}
						}
						op.close()
					}
				}
			}
			t.Logf("%s: %d calls right against the oracle and bit for bit against the capacity's call, %d of them tiled, every violation seen", d.API(), ran, tiledRan)
		})
	}
}

// TestTiledRowsShareTheirAddresses forms a Llama-3.1-8B-shaped MLP at
// calls of 4, 8 and 16 rows on a V100's statement: every tile of rows
// whose sums a workgroup splits (".tiled.group") reads each row past its
// first at the second's address and a constant past it, so its loads are
// more than two to an index -- a row held to the call's last row with a
// clamp of its own is an index of its own, and the form clamping every row
// reads fewer than two to one. A tile running its activation's producer
// (Prologue) reads that producer's elements one an index beside its rows,
// so it is not counted here. TestComposedGPURowTiles holds what the rows past a
// call's write: nothing.
func TestTiledRowsShareTheirAddresses(t *testing.T) {
	d := composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, Regs: 32, Shared: 96 << 10, GroupShared: 96 << 10,
		ExactDiv: true, Matrix: [3]int{16, 16, 16}, HalfPairs: true, VectorLoads: true}
	formats := map[jlm.Role]jlm.Type{jlm.RoleFFNGate: jlm.TypeQ4S, jlm.RoleFFNUp: jlm.TypeQ4S, jlm.RoleFFNDown: jlm.TypeQ6S, jlm.RoleFFNNorm: jlm.TypeF32}
	for _, R := range []int{4, 8, 16} {
		_, codes, err := composer.Default().Form(composer.Request{Graph: ffnBlock(4096, 14336), Formats: formats,
			Step: composer.Step{Rows: R, Page: 64, Keys: 1, ActWindow: 32}, Device: d})
		if err != nil {
			t.Fatalf("%d rows: %v", R, err)
		}
		tiled := 0
		for _, c := range codes {
			if c.GPU == nil || !strings.Contains(c.Name, ".tiled.group") || slices.Contains(c.Passes, "prologue") {
				continue
			}
			tiled++
			type at struct{ buf, ix ir.Value }
			loads, ixs := 0, map[at]bool{}
			for _, op := range c.GPU.Ops {
				if op.Kind == ir.OpLoad || op.Kind == ir.OpLoadV {
					loads++
					ixs[at{op.Args[0], op.Args[1]}] = true
				}
			}
			if loads <= 2*len(ixs) {
				t.Fatalf("%d rows: %s reads %d loads at %d indices: its tile's rows are not one address", R, c.Name, loads, len(ixs))
			}
			t.Logf("%d rows: %s reads %d loads at %d indices", R, c.Name, loads, len(ixs))
		}
		if tiled == 0 {
			t.Fatalf("%d rows: no tile of rows split in a workgroup was formed: the gate checked nothing", R)
		}
	}
}
