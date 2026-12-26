package composer_test

import (
	"cmp"
	"encoding/binary"
	"fmt"
	"github.com/jitllm/jitllm/internal/testdevices"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/convert/gguf"
	"github.com/jitllm/jitllm/convert/meta"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/oracle"
	"github.com/jitllm/jitllm/internal/testlock"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// replayRows is what scripts/replayrows writes: each block's input rows, a
// real prompt's positions in order.
type replayRows struct {
	blocks, positions, width int
	rows                     [][]float32
}

func readReplayRows(path string) (*replayRows, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(b) < 16 || string(b[:4]) != "JRPL" {
		return nil, fmt.Errorf("%s is not a replayrows file", path)
	}
	r := &replayRows{
		blocks:    int(binary.LittleEndian.Uint32(b[4:])),
		positions: int(binary.LittleEndian.Uint32(b[8:])),
		width:     int(binary.LittleEndian.Uint32(b[12:])),
	}
	per := r.positions * r.width
	if r.blocks <= 0 || per <= 0 || len(b) != 16+4*r.blocks*per {
		return nil, fmt.Errorf("%s holds %d bytes for %d blocks of %d positions of %d", path, len(b), r.blocks, r.positions, r.width)
	}
	for i := range r.blocks {
		row := make([]float32, per)
		for j := range row {
			row[j] = math.Float32frombits(binary.LittleEndian.Uint32(b[16+4*(i*per+j):]))
		}
		r.rows = append(r.rows, row)
	}
	return r, nil
}

// replayArm is one way the gate forms a projection: the registry and the
// device statement it is formed with, and whether every call runs the
// vector form.
type replayArm struct {
	name   string
	reg    *composer.Registry
	dev    composer.Device
	vector bool
}

// replayArms is every form the composer weighs for a projection on dev: its
// own pick, the vector form at each tile of rows by outputs (the matrix unit
// off), and the matrix unit at each of its tiles (the row tiles off).
func replayArms(dev composer.Device, picks []composer.VectorBand) []replayArm {
	arms := []replayArm{{name: "own", reg: composer.Default(), dev: dev}}
	tiles := [][2]int{{2, 1}, {2, 2}, {2, 4}, {2, 8}, {4, 1}, {4, 2}, {4, 4}, {8, 1}, {8, 2}, {16, 1}}
	for _, b := range picks {
		if b.Rows > 0 && !slices.Contains(tiles, [2]int{b.Rows, b.Outs}) {
			tiles = append(tiles, [2]int{b.Rows, b.Outs})
		}
	}
	for _, tl := range tiles {
		v := dev
		v.Matrix, v.Tile = [3]int{}, composer.MatrixTile{}
		v.RowTile, v.OutTile = tl[0], tl[1]
		arms = append(arms, replayArm{name: fmt.Sprintf("vec%dx%d", tl[0], tl[1]), reg: composer.Default(), dev: v, vector: true})
	}
	if dev.Matrix[0] == 0 {
		return arms
	}
	for _, p := range composer.Default().Profile(composer.DeviceGPU).Passes {
		m, ok := p.(composer.Matrix)
		if !ok {
			continue
		}
		for _, tl := range m.Forms(dev) {
			v := dev
			v.Tile = tl
			arms = append(arms, replayArm{name: fmt.Sprintf("mat%dx%dx%d/w%v/r%d/s%d", tl.Rows, tl.Cols, tl.Depth, tl.Warps, tl.Resident, tl.Split),
				reg: withoutRowTiles(composer.Default()), dev: v})
		}
	}
	return arms
}

func withoutRowTiles(r *composer.Registry) *composer.Registry {
	p := r.Profile(composer.DeviceGPU)
	p.Passes = slices.DeleteFunc(slices.Clone(p.Passes), func(x composer.Pass) bool {
		_, ok := x.(composer.RowTiles)
		return ok
	})
	r.SetProfile(composer.DeviceGPU, p)
	return r
}

// replayNormed is rows of width, each scaled to unit mean square and by
// the norm weight w.
func replayNormed(rows []float32, width int, w []float32, eps float64) []float32 {
	out := make([]float32, len(rows))
	for r := 0; r < len(rows)/width; r++ {
		x := rows[r*width : (r+1)*width]
		var s float64
		for _, v := range x {
			s += float64(v) * float64(v)
		}
		f := 1 / math.Sqrt(s/float64(width)+eps)
		for i, v := range x {
			out[r*width+i] = float32(float64(v)*f) * w[i]
		}
	}
	return out
}

// replayMatrix is rows of x projected by w as the matrix unit takes them,
// and each row's cancellation, sum(|w x|)^2 over (sum w x)^2: each row
// scaled by the power of two that brings its largest magnitude below 2^15
// and rounded to binary16, each weight decoded and rounded to binary16, the
// products summed in float64 and the row's scale undone. Where packed, each
// weight is decoded as packed binary16 arithmetic does it
// (composer.HalfPairs): its sub-block's scale rounded to binary16 times its
// code plus its bias, the bias rounded to binary16 where it is no whole
// multiple of the scale and folded into the code where it is, in one
// multiply-add rounded once; that is written for Q4_K and Q6_K, and reports
// false for another format. Otherwise the weight is decoded exactly and
// rounded once.
func replayMatrix(t *testing.T, typ quant.Type, w []byte, x []float32, rows, n, k int, packed bool) ([]float32, []float64, bool) {
	t.Helper()
	half := func(v float64) float64 { return quant.DecodeHalf(quant.EncodeHalf(float32(v))) }
	h16 := func(b []byte) float64 { return quant.DecodeHalf(binary.LittleEndian.Uint16(b)) }
	bb, be := int(typ.BlockBytes()), int(typ.BlockElems())
	var decode func(blk []byte, out []float64)
	switch {
	case !packed:
		dec := make([]float32, be)
		decode = func(blk []byte, out []float64) {
			if err := quant.Dequant32(typ, blk[:bb], dec); err != nil {
				t.Fatal(err)
			}
			for i, v := range dec {
				out[i] = half(float64(v))
			}
		}
	case typ == quant.Q4_K:
		decode = func(blk []byte, out []float64) {
			d, dmin, sc12, qs := h16(blk), h16(blk[2:]), blk[4:16], blk[16:144]
			for j := range 8 {
				sc, m := sc12[j]&63, sc12[j+4]&63
				if j >= 4 {
					sc = sc12[j+4]&0xF | (sc12[j-4]>>6)<<4
					m = sc12[j+4]>>4 | (sc12[j]>>6)<<4
				}
				s, b := half(d*float64(sc)), half(-dmin*float64(m))
				for i := range 32 {
					q := qs[32*(j/2)+i]
					if j%2 == 1 {
						q >>= 4
					}
					out[32*j+i] = half(float64(q&0xF)*s + b)
				}
			}
		}
	case typ == quant.Q6_K:
		decode = func(blk []byte, out []float64) {
			ql, qh, sc, d := blk[:128], blk[128:192], blk[192:208], h16(blk[208:])
			for h := range 2 {
				for l := range 32 {
					qs := [4]int{
						int(ql[64*h+l]&0xF | (qh[32*h+l]>>0&3)<<4),
						int(ql[64*h+l+32]&0xF | (qh[32*h+l]>>2&3)<<4),
						int(ql[64*h+l]>>4 | (qh[32*h+l]>>4&3)<<4),
						int(ql[64*h+l+32]>>4 | (qh[32*h+l]>>6&3)<<4),
					}
					for j, q := range qs {
						s := half(d * float64(int8(sc[8*h+l/16+2*j])))
						out[128*h+32*j+l] = half(float64(q-32) * s)
					}
				}
			}
		}
	default:
		return nil, nil, false
	}
	xs := make([]float64, rows*k)
	unscale := make([]float64, rows)
	for r := range rows {
		top := float32(0)
		for _, v := range x[r*k : (r+1)*k] {
			top = max(top, float32(math.Abs(float64(v))))
		}
		e := max(int(math.Float32bits(top)>>23&0xff), 127+14)
		f := math.Ldexp(1, 127+14-e)
		unscale[r] = 1 / f
		for i, v := range x[r*k : (r+1)*k] {
			xs[r*k+i] = half(float64(v) * f)
		}
	}
	out := make([]float32, rows*n)
	mag, ref2 := make([]float64, rows), make([]float64, rows)
	row := make([]float64, k)
	for o := range n {
		for b := range k / be {
			decode(w[(o*k/be+b)*bb:], row[b*be:(b+1)*be])
		}
		for r := range rows {
			var sum, abs float64
			for i, v := range row {
				sum += v * xs[r*k+i]
				abs += math.Abs(v * xs[r*k+i])
			}
			out[r*n+o] = float32(sum * unscale[r])
			mag[r] += abs * abs
			ref2[r] += sum * sum
		}
	}
	for r := range mag {
		mag[r] /= ref2[r]
	}
	return out, mag, true
}

// TestComposedGPUFormsHoldRealRows replays a real model's rows through every
// form the composer weighs for its projections, on every device present.
// The rows are what scripts/replayrows captured from a prompt of prose and
// code run on the CPU: the first, middle and last blocks' inputs at their
// first 16 positions, the first token's large activations among them. The
// weights are the model's own (JITLLM_REPLAY_MODEL, a GGUF in the model
// directory, its rows in the same name with .rows added). Each block's q, k
// and v project its input under the attention norm, gate and up under the
// feed-forward norm, and down the SiLU-gated product of the two (its large
// values are a real down projection's). Every arm -- the composer's own
// pick, the vector form at each tile of rows by outputs, the matrix unit
// at each of its tiles -- runs calls of 1 to 16 rows: each row held to the
// oracle, bit for bit to its value in a call launching the same kernels at
// the same cut, and nothing written past the call's rows. Where the vector
// form runs the oracle is the int8-activation reference, at 1e-9. Where the
// matrix unit runs it is replayMatrix: the weight decoded as the kernel
// decodes it (packed binary16 arithmetic where the halfpairs pass formed
// it, decoded exactly and rounded once where not), within one binary16
// rounding's squared error (2^-22) times the row's cancellation,
// sum(|w x|)^2 over (sum w x)^2. Over Llama-3.1-8B's, Gemma-3-4B's and
// Mistral-7B's rows the card reads up to a fifth of it, on packed Q4_K
// tiles: an element error near 2^-12.5 the emulation does not place,
// amplified where a row cancels. A wrong weight or row reads near 1. A
// two-output tile whose second output reads the first's weight
// (RowTiles.Alias) must fail on the same rows.
func TestComposedGPUFormsHoldRealRows(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the gate runs on one")
	}
	name := cmp.Or(os.Getenv("JITLLM_REPLAY_MODEL"), "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf")
	path := name
	if !strings.Contains(path, "/") {
		path = filepath.Join(testmodels.Dir(), name)
	}
	if _, err := os.Stat(path); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %s (JITLLM_REPLAY_MODEL names a GGUF in the model directory) -- this gate proved nothing", path)
	}
	rec, err := readReplayRows(path + ".rows")
	if err != nil {
		testmodels.Missing(t, "%v: capture the rows from the model's container with go run ./scripts/replayrows -model M.jlm -out %s.rows -- this gate proved nothing", err, path)
	}
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	eps := f.FloatKey("attention.layer_norm_rms_epsilon", 1e-5)
	const capacity, guard = 16, 64
	if rec.positions < capacity {
		t.Fatalf("%s.rows holds %d positions, fewer than %d", path, rec.positions, capacity)
	}
	tensor := func(b int, role string) (*meta.Tensor, bool) { return f.Layer(b, role+".weight") }
	floats := func(b int, role string) []float32 {
		tn, ok := tensor(b, role)
		if !ok || tn.Type != quant.F32 {
			t.Fatalf("block %d has no float %s", b, role)
		}
		raw := f.Bytes(tn)
		out := make([]float32, len(raw)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		}
		return out
	}
	project := func(tn *meta.Tensor, x []float32) []float32 {
		n, k := int(tn.Dims[1]), int(tn.Dims[0])
		y := make([]float32, capacity*n)
		if err := oracle.MatMul(y, tn.Type, f.Bytes(tn), x, capacity, n, k); err != nil {
			t.Fatal(err)
		}
		return y
	}
	type job struct {
		what string
		tn   *meta.Tensor
		x    []float32
	}
	var jobs []job
	for _, b := range slices.Compact([]int{0, rec.blocks / 2, rec.blocks - 1}) {
		in := rec.rows[b][:capacity*rec.width]
		xa := replayNormed(in, rec.width, floats(b, "attn_norm"), eps)
		xf := replayNormed(in, rec.width, floats(b, "ffn_norm"), eps)
		for _, role := range []string{"attn_q", "attn_k", "attn_v", "attn_qkv"} {
			if tn, ok := tensor(b, role); ok {
				jobs = append(jobs, job{fmt.Sprintf("block %d %s", b, role), tn, xa})
			}
		}
		gate, gok := tensor(b, "ffn_gate")
		up, uok := tensor(b, "ffn_up")
		down, dok := tensor(b, "ffn_down")
		if !gok || !uok || !dok {
			t.Fatalf("block %d has no gated feed-forward", b)
		}
		jobs = append(jobs, job{fmt.Sprintf("block %d ffn_gate", b), gate, xf}, job{fmt.Sprintf("block %d ffn_up", b), up, xf})
		g, u := project(gate, xf), project(up, xf)
		h := make([]float32, len(g))
		for i := range g {
			h[i] = float32(float64(g[i])/(1+math.Exp(-float64(g[i])))) * u[i]
		}
		jobs = append(jobs, job{fmt.Sprintf("block %d ffn_down", b), down, h})
	}
	aliased := composer.Default()
	ap := aliased.Profile(composer.DeviceGPU)
	ap.Passes = slices.Clone(ap.Passes)
	for i, x := range ap.Passes {
		if rt, ok := x.(composer.RowTiles); ok {
			rt.Alias = true
			ap.Passes[i] = rt
		}
	}
	aliased.SetProfile(composer.DeviceGPU, ap)

	for _, d := range devs {
		defer d.Close()
		t.Run(d.API(), func(t *testing.T) {
			dev := gpuDevice(d)
			if ok, why := backend.LowersTile(d, matrixTile()); ok {
				dev.Matrix = [3]int{matrixTile().M, matrixTile().N, matrixTile().K}
			} else {
				t.Logf("%s: no matrix unit: %s", d.API(), why)
			}
			ran, unformed, seen := 0, 0, 0
			worst, worstAt := map[string]float64{}, map[string]string{}
			for _, jb := range jobs {
				n, k := int(jb.tn.Dims[1]), int(jb.tn.Dims[0])
				jt, ok := jlm.TypeOf(jb.tn.Type)
				q, qok := layout.QuantOf(jb.tn.Type)
				if !ok || !qok {
					t.Fatalf("%s: %v has no container type or kernel format", jb.what, jb.tn.Type)
				}
				w := f.Bytes(jb.tn)
				qs, dw, sc, err := layout.PackWeights(q, w, n, k)
				if err != nil {
					t.Fatal(err)
				}
				planes := [3][]uint32{qs, dw, sc}
				want := make([]float32, capacity*n)
				if err := oracle.MatMul(want, jb.tn.Type, w, jb.x, capacity, n, k); err != nil {
					t.Fatal(err)
				}
				want8 := int8Projection(t, jb.tn.Type, w, jb.x, n, k, 32, false)
				var once, halfPairs []float32
				var cancel []float64
				packedOK := false
				if dev.Matrix[0] > 0 {
					once, cancel, _ = replayMatrix(t, jb.tn.Type, w, jb.x, capacity, n, k, false)
					halfPairs, _, packedOK = replayMatrix(t, jb.tn.Type, w, jb.x, capacity, n, k, true)
				}

				b := graph.New()
				in := b.In("x", k)
				out := b.MatVec(in, jlm.RoleAttnQ, n)
				b.Out(out)
				req := composer.Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleAttnQ: jt},
					Step: composer.Step{Rows: capacity, Page: 64, Keys: 1, ActWindow: 32}, Device: dev}
				var picks []composer.VectorBand
				if dev.Matrix[0] > 0 {
					if picks, err = composer.Bands(composer.Default(), req); err != nil {
						t.Fatalf("%s: %v", jb.what, err)
					}
				}
				run := func(name string, codes []composer.Code, op *loneOp, L int) ([]float32, bool) {
					xs := make([]float32, capacity*k)
					copy(xs, jb.x[:L*k])
					for i := L * k; i < len(xs); i++ {
						xs[i] = math.Float32frombits(guardWord)
					}
					res, tail, err := runGraphRows(d, codes, op.kerns, in, out, xs, capacity*n, guard, planes, L)
					if err != nil {
						t.Fatalf("%s %s: %v", jb.what, name, err)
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
				for _, arm := range replayArms(dev, picks) {
					r := req
					r.Device = arm.dev
					_, codes, err := arm.reg.Form(r)
					if err != nil {
						if arm.name == "own" {
							t.Fatalf("%s: the composer's own form: %v", jb.what, err)
						}
						unformed++
						t.Logf("%s %s: not formed: %v", jb.what, arm.name, err)
						continue
					}
					op, err := compileLone(d, codes)
					if err != nil {
						t.Fatalf("%s %s: %v", jb.what, arm.name, err)
					}
					// What a call of L rows launches: each code it runs and the
					// segments its k is cut in. Calls launching alike sum alike.
					launches := func(L int) string {
						s := ""
						for i, c := range codes {
							if c.Runs(L, 0) {
								s += fmt.Sprintf("%d/%d ", i, c.Cut.Of(L))
							}
						}
						return s
					}
					// Whether a call of L rows runs the matrix unit, and whether
					// its weight is decoded in packed binary16 arithmetic.
					matrixAt := func(L int) (on, packed bool) {
						for _, c := range codes {
							if c.Runs(L, 0) && slices.Contains(c.Passes, "matrix") {
								on, packed = true, packed || slices.Contains(c.Passes, "halfpairs")
							}
						}
						return on, packed
					}
					widest := map[string]int{}
					for L := 1; L <= capacity; L++ {
						widest[launches(L)] = L
					}
					alike := map[int][]float32{}
					for _, L := range widest {
						alike[L], _ = run(arm.name, codes, op, L)
					}
					for L := 1; L <= capacity; L++ {
						got, clean := run(arm.name, codes, op, L)
						if !clean {
							t.Fatalf("%s %s: a call of %d rows wrote past them", jb.what, arm.name, L)
						}
						W := widest[launches(L)]
						for i, v := range got {
							if math.Float32bits(v) != math.Float32bits(alike[W][i]) {
								t.Fatalf("%s %s: a call of %d rows writes row %d's output %d as %g, a call of %d rows launching alike as %g",
									jb.what, arm.name, L, i/n, i%n, v, W, alike[W][i])
							}
						}
						ref, key := want8, "vector"
						if on, packed := matrixAt(L); on {
							ref, key = once, "matrix"
							if packed && packedOK {
								ref = halfPairs
							}
						}
						for row := range L {
							bound := 1e-9
							if key == "matrix" {
								bound = math.Ldexp(cancel[row], -22)
							}
							e := gpuNMSE(got[row*n:(row+1)*n], ref[row*n:(row+1)*n])
							if math.IsNaN(e) || !(e < bound) {
								t.Fatalf("%s %s: a call of %d rows: row %d reads NMSE %.3e against the oracle (bound %.2e)",
									jb.what, arm.name, L, row, e, bound)
							}
							if e > worst[key] {
								worst[key], worstAt[key] = e, fmt.Sprintf("%s %s, row %d of %d", jb.what, arm.name, row, L)
							}
							if key == "matrix" && cancel != nil {
								if q := e / cancel[row]; q > worst["per"] {
									worst["per"], worstAt["per"] = q, fmt.Sprintf("%s %s, row %d of %d, NMSE %.3e, cancellation %.3e", jb.what, arm.name, row, L, e, cancel[row])
								}
								if cancel[row] > worst["cancel"] {
									worst["cancel"], worstAt["cancel"] = cancel[row], fmt.Sprintf("%s row %d, NMSE %.3e", jb.what, row, e)
								}
							}
						}
						ran++
					}
					op.close()
				}
				a := dev
				a.Matrix, a.Tile = [3]int{}, composer.MatrixTile{}
				a.RowTile, a.OutTile = 2, 2
				r := req
				r.Device = a
				if _, codes, err := aliased.Form(r); err == nil {
					op, err := compileLone(d, codes)
					if err != nil {
						t.Fatalf("%s aliased: %v", jb.what, err)
					}
					got, _ := run("aliased", codes, op, 2)
					op.close()
					if e := gpuNMSE(got, want8[:2*n]); !(e > 1e-6) {
						t.Fatalf("%s: a 2x2 tile whose second output reads the first's weight reads NMSE %.3e: the gate cannot see it", jb.what, e)
					}
					seen++
				}
			}
			if seen == 0 {
				t.Fatal("no aliased tile formed: the violation never ran")
			}
			t.Logf("%s: %d projections, %d calls held, %d forced forms not formed, %d aliased tiles seen; worst NMSE vector %.3e (%s), matrix %.3e (%s)",
				d.API(), len(jobs), ran, unformed, seen, worst["vector"], worstAt["vector"], worst["matrix"], worstAt["matrix"])
			if worst["per"] > 0 {
				t.Logf("%s: matrix NMSE per cancellation worst %.3e (%s); most cancelled row %.3e (%s)", d.API(), worst["per"], worstAt["per"], worst["cancel"], worstAt["cancel"])
			}
		})
	}
}
