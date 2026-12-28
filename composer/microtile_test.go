package composer_test

import (
	"fmt"
	"github.com/jitllm/jitllm/internal/testdevices"
	"math"
	"math/rand"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testlock"
)

// v100 is a V100's statement as the engine makes it: its units, threads,
// registers a thread at full occupancy, workgroup memory and matrix unit.
func v100() composer.Device {
	return composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, Regs: 32, Shared: 96 << 10, GroupShared: 96 << 10, Matrix: [3]int{16, 16, 16}}
}

func projection(n, k int, typ jlm.Type, d composer.Device) composer.Request {
	b := graph.New()
	in := b.In("x", k)
	b.Out(b.MatVec(in, jlm.RoleAttnQ, n))
	return composer.Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleAttnQ: typ},
		Step: composer.Step{Rows: 512, Page: 64, Keys: 1, ActWindow: 32}, Device: d}
}

// pickAt is the band a call of rows rows runs in, false past the last.
func pickAt(bands []composer.VectorBand, rows int) (composer.VectorBand, bool) {
	for _, b := range bands {
		if rows <= b.Upto {
			return b, true
		}
	}
	return composer.VectorBand{}, false
}

func describe(b composer.VectorBand, ok bool) string {
	switch {
	case !ok:
		return "capacity form"
	case b.Rows > 0:
		return fmt.Sprintf("vector %dx%d", b.Rows, b.Outs)
	}
	return fmt.Sprintf("matrix %dx%d", b.Tile.Rows, b.Tile.Cols)
}

// TestVectorMicrotilesFollowTheModel forms Llama-3.1-8B's projections --
// 4096x4096, 14336x4096 and 4096x14336 over Q4S and a 128256x4096 head over
// Q6S -- at a 512-row capacity on a V100's statement and logs the form the
// device's model picks at calls of 1, 2, 3, 4, 8 and 16 rows. At 2 rows of
// the 4096x4096 projection the pick is the vector form with one output a
// thread, which a V100 times fastest there; at 8 rows it is the vector form
// with two or more outputs a thread, and its emitted code loads each
// activation word
// as many times fewer per output as it holds outputs, counted over a launch
// at the capacity against the one-output tile of the same rows.
func TestVectorMicrotilesFollowTheModel(t *testing.T) {
	d := v100()
	shapes := []struct {
		n, k int
		typ  jlm.Type
	}{{4096, 4096, jlm.TypeQ4S}, {14336, 4096, jlm.TypeQ4S}, {4096, 14336, jlm.TypeQ4S}, {128256, 4096, jlm.TypeQ6S}}
	for i, sh := range shapes {
		bands, err := composer.Bands(composer.Default(), projection(sh.n, sh.k, sh.typ, d))
		if err != nil {
			t.Fatal(err)
		}
		line := fmt.Sprintf("%dx%d %v:", sh.n, sh.k, sh.typ)
		for _, rows := range []int{1, 2, 3, 4, 8, 16} {
			b, ok := pickAt(bands, rows)
			line += fmt.Sprintf(" %d rows %s;", rows, describe(b, ok))
		}
		t.Log(line)
		if i > 0 {
			continue
		}
		if b, ok := pickAt(bands, 2); !ok || b.Rows == 0 || b.Outs != 1 {
			t.Fatalf("%s at 2 rows: the model picks %s, want the vector form at one output a thread", line, describe(b, ok))
		}
		for _, rows := range []int{8} {
			b, ok := pickAt(bands, rows)
			if !ok || b.Rows == 0 || b.Outs < 2 {
				t.Fatalf("%s at %d rows: the model picks %s, want the vector form at two or more outputs a thread", line, rows, describe(b, ok))
			}
			loads := func(u int) (act, weight int) {
				f := d
				f.Matrix, f.RowTile, f.OutTile = [3]int{}, b.Rows, u
				req := projection(sh.n, sh.k, sh.typ, f)
				a, err := composer.ActivationLoads(composer.Default(), req)
				if err != nil {
					t.Fatal(err)
				}
				w, err := composer.WeightLoads(composer.Default(), req)
				if err != nil {
					t.Fatal(err)
				}
				return a, w
			}
			a1, w1 := loads(1)
			a2, w2 := loads(b.Outs)
			outputs := 512 * sh.n
			t.Logf("%d rows: the %dx1 tile loads %d activation words and %d weight words an output, the %dx%d tile %d and %d",
				rows, b.Rows, a1/outputs, w1/outputs, b.Rows, b.Outs, a2/outputs, w2/outputs)
			if a1 == 0 || a2*b.Outs != a1 {
				t.Fatalf("%d rows: the %dx%d tile loads %d activation words at the capacity, the %dx1 tile %d: want %d times fewer",
					rows, b.Rows, b.Outs, a2, b.Rows, a1, b.Outs)
			}
		}
	}
}

// tileCap is a tile of rows by outputs a gate forms at a capacity.
type tileCap struct {
	tile     [2]int
	capacity int
}

// tileCaps is each tile at a 512-row capacity, and at a 130-row one where
// 130 is no multiple of its rows: a call of few rows launches the row tiles
// its rows fall in, the last one short.
func tileCaps(tiles [][2]int) []tileCap {
	var out []tileCap
	for _, capacity := range []int{512, 130} {
		for _, t := range tiles {
			if capacity == 512 || capacity%t[0] != 0 {
				out = append(out, tileCap{t, capacity})
			}
		}
	}
	return out
}

// TestCallOfFewRowsLaunchesItsRowTiles forms a projection on a V100's
// statement at a 130-row capacity, no multiple of the tile's rows, in the
// vector form at 4 and 8 rows a thread and in the matrix unit's 16-row
// tile: a call of r rows launches the ceil(r/t) row tiles its rows fall in,
// the last one short, and the capacity's at 130 rows.
func TestCallOfFewRowsLaunchesItsRowTiles(t *testing.T) {
	const capacity = 130
	cases := []struct {
		rows int
		dev  composer.Device
	}{
		{4, v100()}, {8, v100()}, {16, v100()},
	}
	cases[0].dev.RowTile, cases[0].dev.OutTile = 4, 1
	cases[1].dev.RowTile, cases[1].dev.OutTile = 8, 1
	cases[2].dev.Tile = composer.MatrixTile{Rows: 16, Cols: 128, Depth: 32, Warps: [2]int{1, 4}, Resident: 4}
	for _, c := range cases {
		req := projection(4096, 4096, jlm.TypeQ4S, c.dev)
		req.Step.Rows = capacity
		_, formed, err := composer.Default().Form(req)
		if err != nil {
			t.Fatal(err)
		}
		tiles := (capacity + c.rows - 1) / c.rows
		seen := 0
		for _, code := range formed {
			if code.Live != capacity || code.LiveUnits != tiles {
				continue
			}
			seen++
			for r := 1; r <= capacity; r++ {
				want := (r + c.rows - 1) / c.rows
				if got := code.LiveUnitsOf(r); got != want {
					t.Fatalf("%s, %d-row tiles: a call of %d rows launches %d row tiles of %d, want %d", code.Name, c.rows, r, got, tiles, want)
				}
			}
		}
		if seen == 0 {
			t.Fatalf("%d-row tiles: no code holds %d row tiles of a %d-row capacity", c.rows, tiles, capacity)
		}
	}
}

// TestALeadingAxisReachesEveryRowsCoordinate holds the coordinates a call
// of few rows launches of a leading axis to the ones its rows reach: a row
// tile a pass states (tile) launches the tiles its rows fall in; an axis no
// pass states a tile for launches its share of the rows, ceil(rows * units /
// live), which is the most any way of holding the rows reaches. Guessing a
// tile there (live/units rows a coordinate) launches fewer where the axis
// holds its rows by share: 7 rows of 8 over 5 coordinates reach 5, not 4.
func TestALeadingAxisReachesEveryRowsCoordinate(t *testing.T) {
	for live := 2; live <= 160; live++ {
		for units := 1; units <= live; units++ {
			for rows := 1; rows <= live; rows++ {
				share := (rows*units + live - 1) / live
				if got := composer.LiveUnits(rows, units, live, 0); got != share {
					t.Fatalf("%d units of a %d-row capacity, no tile stated: a call of %d rows launches %d, want its share %d", units, live, rows, got, share)
				}
			}
		}
		for tile := 2; tile < live; tile++ {
			units := (live + tile - 1) / tile
			for rows := 1; rows <= live; rows++ {
				if got, want := composer.LiveUnits(rows, units, live, tile), (rows+tile-1)/tile; got != want {
					t.Fatalf("%d-row tiles of a %d-row capacity: a call of %d rows launches %d, want %d", tile, live, rows, got, want)
				}
			}
		}
	}
}

// TestComposedGPUMicrotiles forms a projection of 4136 outputs -- no
// multiple of a tile's outputs -- over 2048 at a 512-row capacity and a
// 130-row one, no multiple of a tile's rows (tileCaps), at every
// tile of rows by outputs the model weighs and the ones it picks on a
// V100's statement, over Q4_K and Q6_K with int8 activations, on every
// device present, and runs each at calls of 1 to 9 rows, the rows past
// them poisoned: every row held to the oracle, bit for bit to its value in
// the call of the most of those rows its band runs (bandTop), and nothing
// written past the call's rows. Every tile of
// two or more outputs formed with each output copy reading the first
// output's weight (RowTiles.Alias) must fail the oracle.
func TestComposedGPUMicrotiles(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the gate runs on one")
	}
	const n, k, guard, calls = 4136, 2048, 64, 9
	tiles := [][2]int{{2, 1}, {2, 2}, {2, 4}, {2, 8}, {4, 2}, {4, 4}, {8, 1}, {8, 2}, {16, 1}}
	bands, err := composer.Bands(composer.Default(), projection(4096, 4096, jlm.TypeQ4S, v100()))
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range bands {
		if b.Rows > 0 && !slices.Contains(tiles, [2]int{b.Rows, b.Outs}) {
			tiles = append(tiles, [2]int{b.Rows, b.Outs})
		}
	}
	aliased := composer.Default()
	p := aliased.Profile(composer.DeviceGPU)
	p.Passes = slices.Clone(p.Passes)
	for i, x := range p.Passes {
		if rt, ok := x.(composer.RowTiles); ok {
			rt.Alias = true
			p.Passes[i] = rt
		}
	}
	aliased.SetProfile(composer.DeviceGPU, p)
	for _, d := range devs {
		defer d.Close()
		t.Run(d.API(), func(t *testing.T) {
			dev := gpuDevice(d)
			rng := rand.New(rand.NewSource(47))
			ran, seen := 0, 0
			for _, typ := range []quant.Type{quant.Q4_K, quant.Q6_K} {
				jt, ok := jlm.TypeOf(typ)
				q, qok := layout.QuantOf(typ)
				if !ok || !qok {
					t.Fatalf("%v has no container type or kernel format", typ)
				}
				w := tiledWeights(typ, q, n, k, rng)
				qs, dw, sc, err := layout.PackWeights(q, w, n, k)
				if err != nil {
					t.Fatal(err)
				}
				planes := [3][]uint32{qs, dw, sc}
				x := make([]float32, calls*k)
				for i := range x {
					x[i] = float32(rng.NormFloat64() * math.Exp2(float64(rng.Intn(9)-4)))
				}
				want := int8Projection(t, typ, w, x, n, k, 32, false)
				for _, tc := range tileCaps(tiles) {
					tile, capacity := tc.tile, tc.capacity
					for _, alias := range []bool{false, true} {
						if alias && tile[1] < 2 {
							continue
						}
						r := composer.Default()
						if alias {
							r = aliased
						}
						f := dev
						f.RowTile, f.OutTile = tile[0], tile[1]
						name := fmt.Sprintf("%v %dx%d tile %dx%d at %d rows alias %v", typ, n, k, tile[0], tile[1], capacity, alias)
						b := graph.New()
						in := b.In("x", k)
						out := b.MatVec(in, jlm.RoleAttnQ, n)
						b.Out(out)
						_, formed, err := r.Form(composer.Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleAttnQ: jt},
							Step: composer.Step{Rows: capacity, Page: 64, Keys: 1, ActWindow: 32}, Device: f})
						if err != nil {
							t.Fatalf("%s: forming: %v", name, err)
						}
						tiled := false
						for _, c := range formed {
							tiled = tiled || slices.Contains(c.Passes, "rowtiles")
						}
						if !tiled {
							t.Fatalf("%s: no code is tiled", name)
						}
						op, err := compileLone(d, formed)
						if err != nil {
							t.Fatalf("%s: %v", name, err)
						}
						run := func(L int) ([]float32, bool) {
							xs := make([]float32, capacity*k)
							copy(xs, x[:L*k])
							for i := L * k; i < len(xs); i++ {
								xs[i] = math.Float32frombits(guardWord)
							}
							res, tail, err := runGraphRows(d, formed, op.kerns, in, out, xs, capacity*n, guard, planes, L)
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
						if alias {
							L := min(tile[0], calls)
							got, _ := run(L)
							e := gpuNMSE(got, want[:L*n])
							if !(e > 1e-6) {
								t.Fatalf("%s: every output reading the first's weight reads NMSE %.3e against the oracle: the gate cannot see it", name, e)
							}
							seen++
							op.close()
							continue
						}
						rows := make([]int, calls)
						for i := range rows {
							rows[i] = i + 1
						}
						for _, L := range rows {
							got, clean := run(L)
							if !clean {
								t.Fatalf("%s: a call of %d rows wrote past them", name, L)
							}
							top := bandTop(formed, rows, L)
							ref, _ := run(top)
							for i, v := range got {
								if math.Float32bits(v) != math.Float32bits(ref[i]) {
									t.Fatalf("%s: a call of %d rows writes row %d's output %d as %08x, a call of %d rows as %08x",
										name, L, i/n, i%n, math.Float32bits(v), top, math.Float32bits(ref[i]))
								}
							}
							for row := range L {
								if e := gpuNMSE(got[row*n:(row+1)*n], want[row*n:(row+1)*n]); math.IsNaN(e) || !(e < 1e-9) {
									t.Fatalf("%s: a call of %d rows: row %d reads NMSE %.3e against the oracle", name, L, row, e)
								}
							}
							ran++
						}
						op.close()
					}
				}
			}
			t.Logf("%s: %d calls of %d tiles right against the oracle and bit for bit against a call of %d rows, %d aliased tiles seen",
				d.API(), ran, len(tiles), calls, seen)
		})
	}
}

// TestVectorBandsBesideAnUntiledProjection forms a block of a projection
// RowTiles takes beside a mixture's down projection it does not (64
// experts of 2048 outputs over 1024, eight picks a row) on a V100's
// statement: a call of 4 rows runs the vector form, the experts priced by
// their read.
func TestVectorBandsBesideAnUntiledProjection(t *testing.T) {
	const K, P, N, E = 1024, 8, 2048, 64
	b := graph.New()
	x := b.In("x", N)
	b.Out(b.MatVec(x, jlm.RoleAttnQ, N))
	h := b.In("h", P*K)
	sel := b.In("sel", P)
	b.G.Values[sel].Elem = graph.ElemU32
	y := b.Emit(graph.OpExpertMatVec, []graph.ValueID{h, sel}, []graph.Result{{Name: "y", Width: P * N}},
		[]graph.Binding{{Role: jlm.RoleExpDownBank, K: K, Rows: N, Sheets: E}}, graph.Attrs{}, nil, nil)
	b.Out(y[0])
	req := composer.Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleAttnQ: jlm.TypeQ4S, jlm.RoleExpDownBank: jlm.TypeQ6S},
		Step: composer.Step{Rows: 512, Page: 64, Keys: 1, ActWindow: 32}, Device: v100()}
	bands, err := composer.Bands(composer.Default(), req)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("bands %+v", bands)
	if bd, ok := pickAt(bands, 4); !ok || bd.Rows == 0 {
		t.Fatalf("at 4 rows the model picks %s, want the vector form", describe(bd, ok))
	}
}

// TestVectorCountsRefuseARepeatedRole forms a request of two projections
// reading one role over sums of different trips on a V100's statement: the
// model holds no vector counts for the role, where one projection alone has
// them, so neither is priced with the other's counts.
func TestVectorCountsRefuseARepeatedRole(t *testing.T) {
	const N = 4096
	one := projection(N, 4096, jlm.TypeQ4S, v100())
	if !composer.VectorCounted(composer.Default(), one, jlm.RoleAttnQ) {
		t.Fatal("one projection: the model holds no vector counts for its role")
	}
	b := graph.New()
	b.Out(b.MatVec(b.In("x", 4096), jlm.RoleAttnQ, N))
	b.Out(b.MatVec(b.In("y", 1024), jlm.RoleAttnQ, N))
	two := one
	two.Graph = b.G
	if composer.VectorCounted(composer.Default(), two, jlm.RoleAttnQ) {
		t.Fatal("two projections of one role over 4096 and 1024: the model holds one's vector counts for both")
	}
}

// TestUnformedVectorCountsFailTheForm forms a projection on a V100's
// statement whose vector form fails to form where its counts are taken:
// the form fails, naming the counts, rather than dropping the vector bands.
func TestUnformedVectorCountsFailTheForm(t *testing.T) {
	req := projection(4096, 4096, jlm.TypeQ4S, v100())
	if _, _, err := composer.Default().Form(req); err != nil {
		t.Fatal(err)
	}
	_, _, err := composer.WithUnformedVectorCounts(composer.Default(), composer.DeviceGPU).Form(req)
	if err == nil || !strings.Contains(err.Error(), "the vector form's counts") {
		t.Fatalf("a vector form that does not form where its counts are taken: the form's error is %v", err)
	}
}
