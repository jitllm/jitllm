package composer_test

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ptx"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testlock"
)

// BenchmarkComposedFlash times the composer's prompt attention on the matrix
// unit (the flash pass) at Llama's geometries, a 512-row chunk at the end of a
// 2048-position prompt in the served models' pool layout, its values binary16
// and float32 (the card's default history), on every CUDA
// device: each code's median microseconds over its own rounds, and the flash
// kernel's registers, spills and workgroup memory. JITLLM_FLASH_SHAPES, a
// comma list of ROWS:KEYS:SHARED, times those flash forms in place of the
// profile's. JITLLM_FLASH_AT puts the chunk at that position in place of
// 1536, and JITLLM_FLASH_ROWS makes the chunk that many rows in place of 512.
// JITLLM_FLASH_KV=half holds the keys as binary16 rows by position
// beside the values, as a card's binary16 history does. It runs its own rounds:
//
//	go test ./composer -run '^$' -bench ComposedFlash -benchtime 1x
func BenchmarkComposedFlash(t *testing.B) {
	testlock.GPU(t)
	p0 := 1536
	if v, err := strconv.Atoi(os.Getenv("JITLLM_FLASH_AT")); err == nil && v >= 0 {
		p0 = v
	}
	for _, d := range openDevices() {
		defer d.Close()
		if d.API() != "ptx" {
			continue
		}
		for _, c := range []attendRowsCase{{32, 8, 64, 0, false, false}, {32, 8, 128, 0, false, false}, {32, 8, 64, 0, false, true}, {32, 8, 128, 0, false, true}, {16, 8, 256, 0, false, false}, {32, 32, 96, 0, false, false}} {
			for _, fl := range flashConfigs(t) {
				dev := gpuDevice(d)
				dev.Matrix = [3]int{16, 16, 16}
				arms := []bool{dev.ScaleAdd}
				if dev.ScaleAdd && !dev.ScaleRows {
					arms = []bool{false, true}
				}
				for _, add := range arms {
					dev.ScaleAdd = add
					flashRun(t, d, flashRegistry(fl), dev, c, p0, 16)
				}
			}
		}
	}
}

// BenchmarkComposedFlashArms times the profile's flash form, its picks the
// composer's own, against the same form with one pick forced, interleaved in
// one process: each round runs every arm once, the order rotated a round,
// and each arm's per-round ratio to the composer's pick is reported as a
// median with its IQR, beside each arm's flash kernels' registers and
// spills. JITLLM_FLASH_ARMS=split forces the split (1 to 4, which prices
// the merge's Launch and Plane), slices the warps a warp's rows are sliced
// over (1, 2, 4 and 8, which tests flashRegs), aa the pick against an
// identical copy of itself (the self-control); JITLLM_FLASH_AT is a comma
// list of chunk positions, JITLLM_FLASH_ROUNDS the rounds (24). Llama's,
// Phi-3's and Gemma 3's geometries, 160- and 192-wide heads (a warp's
// tiles past flashRegs unsliced), and DeepSeek-V2-Lite's latent one:
//
//	JITLLM_FLASH_ARMS=split go test ./composer -run '^$' -bench ComposedFlashArms -benchtime 1x
func BenchmarkComposedFlashArms(t *testing.B) {
	testlock.GPU(t)
	rounds := 24
	if v, err := strconv.Atoi(os.Getenv("JITLLM_FLASH_ROUNDS")); err == nil && v > 0 {
		rounds = v
	}
	at := []int{1536}
	if env := os.Getenv("JITLLM_FLASH_AT"); env != "" {
		at = nil
		for _, f := range strings.Split(env, ",") {
			v, err := strconv.Atoi(f)
			if err != nil || v < 0 {
				t.Fatalf("JITLLM_FLASH_AT %q", env)
			}
			at = append(at, v)
		}
	}
	var pf composer.Flash
	for _, ps := range composer.Default().Profiles[composer.DeviceGPU].Passes {
		if fl, ok := ps.(composer.Flash); ok {
			pf = fl
		}
	}
	arms := []composer.Flash{pf}
	switch os.Getenv("JITLLM_FLASH_ARMS") {
	case "aa":
		arms = append(arms, pf)
	case "split":
		for n := 1; n <= 4; n++ {
			a := pf
			a.Split = n
			arms = append(arms, a)
		}
	case "slices":
		for n := 1; n <= 8; n *= 2 {
			a := pf
			a.Slices = n
			arms = append(arms, a)
		}
	default:
		t.Fatalf("JITLLM_FLASH_ARMS %q: want aa, split or slices", os.Getenv("JITLLM_FLASH_ARMS"))
	}
	cases := flashArmCases()
	for _, d := range openDevices() {
		defer d.Close()
		if d.API() != "ptx" {
			continue
		}
		dev := gpuDevice(d)
		dev.Matrix = [3]int{16, 16, 16}
		for _, c := range cases {
			for _, p0 := range at {
				calls := make([]*flashCall, len(arms))
				for i, a := range arms {
					calls[i] = newFlashCall(t, d, flashRegistry(a), dev, c.attendRowsCase, p0, c.latent, nil)
				}
				run := make([][]int, len(arms))
				for i, fc := range calls {
					for ci, cd := range fc.codes {
						if cd.Keys.Runs(p0 + fc.R) {
							run[i] = append(run[i], ci)
						}
					}
					for _, ci := range run[i] {
						fc.one(ci)
					}
				}
				var live []int
				for i, a := range arms {
					if slices.ContainsFunc(run[i], func(ci int) bool { return slices.Contains(calls[i].codes[ci].Passes, "flash") }) {
						live = append(live, i)
						continue
					}
					t.Logf("%s %dq%dkv%dd latent %v f32 values %v at %d, split %d slices %d: forms no flash, not timed", d.Name(), c.heads, c.kvh, c.dim,
						c.latent, c.f32v, p0, a.Split, a.Slices)
				}
				if len(live) == 0 || live[0] != 0 {
					live = nil
				}
				us := make([][]float64, len(arms))
				ratio := make([][]float64, len(arms))
				for r := range rounds {
					got := make([]float64, len(arms))
					for j := range live {
						i := live[(j+r)%len(live)]
						fc := calls[i]
						got[i] = fc.time(func() {
							for _, ci := range run[i] {
								fc.one(ci)
							}
						})
					}
					for _, i := range live {
						us[i] = append(us[i], got[i])
						ratio[i] = append(ratio[i], got[i]/got[0])
					}
				}
				for _, i := range live {
					a := arms[i]
					m, iqr := medianIQR(ratio[i])
					um, _ := medianIQR(us[i])
					var form []string
					for _, ci := range run[i] {
						cd := calls[i].codes[ci]
						if slices.Contains(cd.Passes, "flash") {
							form = append(form, fmt.Sprintf("%s %dx%d keys %+v %s", cd.Name, cd.LiveGroups(calls[i].R), cd.GPU.Group[0], cd.Keys, calls[i].resources(ci)))
						}
					}
					t.Logf("%s %dq%dkv%dd latent %v f32 values %v at %d, split %d slices %d: %8.1f us, ratio %.4f IQR/median %.4f n %d; %s", d.Name(), c.heads, c.kvh, c.dim,
						c.latent, c.f32v, p0, a.Split, a.Slices, um, m, iqr/m, rounds, strings.Join(form, "; "))
				}
				for _, fc := range calls {
					fc.close()
				}
			}
		}
	}
}

type flashArmCase struct {
	attendRowsCase
	latent bool
}

// flashArmCases is BenchmarkComposedFlashArms's geometries.
func flashArmCases() []flashArmCase {
	return []flashArmCase{{attendRowsCase{32, 8, 64, 0, false, false}, false}, {attendRowsCase{32, 8, 128, 0, false, false}, false},
		{attendRowsCase{32, 8, 128, 0, false, true}, false}, {attendRowsCase{32, 32, 96, 0, false, false}, false},
		{attendRowsCase{16, 8, 256, 0, false, false}, false}, {attendRowsCase{16, 8, 160, 0, false, false}, false},
		{attendRowsCase{16, 8, 192, 0, false, false}, false}, {attendRowsCase{heads: 16, kvh: 1, dim: 576}, true}}
}

// BenchmarkComposedFlashCrossing logs, for each LAUNCH:PLANE pair of
// JITLLM_FLASH_PRICES (the profile's where unset), the history position
// past which each of BenchmarkComposedFlashArms's geometries runs the split
// form, which those arms' split 1 against the pick measures.
func BenchmarkComposedFlashCrossing(t *testing.B) {
	testlock.GPU(t)
	var pf composer.Flash
	for _, ps := range composer.Default().Profiles[composer.DeviceGPU].Passes {
		if fl, ok := ps.(composer.Flash); ok {
			pf = fl
		}
	}
	prices := []composer.Flash{pf}
	if env := os.Getenv("JITLLM_FLASH_PRICES"); env != "" {
		prices = nil
		for _, f := range strings.Split(env, ",") {
			a := pf
			if _, err := fmt.Sscanf(f, "%d:%d", &a.Launch, &a.Plane); err != nil {
				t.Fatalf("JITLLM_FLASH_PRICES %q: want LAUNCH:PLANE,...", env)
			}
			prices = append(prices, a)
		}
	}
	for _, d := range openDevices() {
		defer d.Close()
		if d.API() != "ptx" {
			continue
		}
		dev := gpuDevice(d)
		dev.Matrix = [3]int{16, 16, 16}
		for _, a := range prices {
			var line []string
			for _, c := range flashArmCases() {
				req, _ := flashRequest(dev, c.attendRowsCase, 12800, c.latent)
				_, codes, err := flashRegistry(a).Form(req)
				if err != nil {
					t.Fatal(err)
				}
				past := 0
				for _, cd := range codes {
					if slices.Contains(cd.Passes, "flash") && cd.Keys.Past > 0 {
						past = cd.Keys.Past
					}
				}
				line = append(line, fmt.Sprintf("%dq%dkv%dd f32v %v %d", c.heads, c.kvh, c.dim, c.f32v, past))
			}
			t.Logf("%s launch %d plane %d: %s", d.Name(), a.Launch, a.Plane, strings.Join(line, "; "))
		}
	}
}

// medianIQR is v's median and interquartile range.
func medianIQR(v []float64) (float64, float64) {
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	n := len(s)
	return s[n/2], s[3*n/4] - s[n/4]
}

// BenchmarkComposedFlashLatent is BenchmarkComposedFlash at a latent
// attention's geometry, DeepSeek-V2-Lite's: 16 query heads over one kv head
// whose binary16 row of 576 is its key and its value. JITLLM_FLASH_SHAPES
// and JITLLM_FLASH_AT are BenchmarkComposedFlash's, and JITLLM_FLASH_DUMP
// names a directory each code's sm_70 PTX is written to.
//
//	go test ./composer -run '^$' -bench ComposedFlashLatent -benchtime 1x
func BenchmarkComposedFlashLatent(t *testing.B) {
	testlock.GPU(t)
	p0 := 1536
	if v, err := strconv.Atoi(os.Getenv("JITLLM_FLASH_AT")); err == nil && v >= 0 {
		p0 = v
	}
	for _, d := range openDevices() {
		defer d.Close()
		if d.API() != "ptx" {
			continue
		}
		dev := gpuDevice(d)
		dev.Matrix = [3]int{16, 16, 16}
		for _, fl := range flashConfigs(t) {
			flashRunWith(t, d, flashRegistry(fl), dev, attendRowsCase{heads: 16, kvh: 1, dim: 576}, p0, 8, true, nil)
		}
	}
}

// TestFlashScaleAddIsTheSharedSum holds the flash form whose weighted sums
// stay in tiles, each block's products added to them in one fused
// multiply-add (Device.ScaleAdd), to the form that carries them through
// workgroup memory: the same arithmetic, so every output word is equal, on
// every CUDA device that lowers the row scale and does not carry sums in its
// accumulator, at Llama's head width and Gemma 3's (sliced, flashSlices),
// with float32 and binary16 values and a chunk 13k positions in. The violation is the binary16 arm's values moved
// by one ulp at one position the chunk attends.
func TestFlashScaleAddIsTheSharedSum(t *testing.T) {
	testlock.GPU(t)
	ran := 0
	for _, d := range openDevices() {
		defer d.Close()
		dev := gpuDevice(d)
		if d.API() != "ptx" || !dev.ScaleAdd || dev.ScaleRows {
			continue
		}
		dev.Matrix = [3]int{16, 16, 16}
		for _, c := range []attendRowsCase{{32, 8, 128, 0, false, true}, {32, 8, 128, 0, false, false}, {32, 8, 64, 0, false, false}, {16, 8, 256, 0, false, false}} {
			for _, p0 := range []int{0, 12800} {
				t.Run(fmt.Sprintf("%s/%dq%dkv%dd/f32values%v/at%d", d.Name(), c.heads, c.kvh, c.dim, c.f32v, p0), func(t *testing.T) {
					shared := dev
					shared.ScaleAdd = false
					want := flashRun(t, d, composer.Default(), shared, c, p0, 0)
					got := flashRun(t, d, composer.Default(), dev, c, p0, 0)
					if n := differ(got, want); n > 0 {
						t.Fatalf("%d of %d output words differ from the form that sums through workgroup memory", n, len(want))
					}
					if !c.f32v && p0 > 0 {
						moved := flashRunWith(t, d, composer.Default(), dev, c, p0, 0, false, func(v []uint32) { v[len(v)/3] ^= 1 })
						if differ(moved, want) == 0 {
							t.Fatal("a value moved by one ulp changed no output word: the comparison sees nothing")
						}
					}
					ran++
				})
			}
		}
	}
	if ran == 0 {
		t.Skip("no CUDA device lowers the row scale without carrying sums in its accumulator")
	}
}

func differ(a, b []uint32) int {
	n := 0
	for i := range a {
		if a[i] != b[i] {
			n++
		}
	}
	return n + abs(len(a)-len(b))
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

// flashRegistry is the default registry, its flash pass fl where fl states
// a shape.
func flashRegistry(fl composer.Flash) *composer.Registry {
	reg := composer.Default()
	if fl.Rows != 0 {
		p := reg.Profiles[composer.DeviceGPU]
		p.Passes = slices.Clone(p.Passes)
		for i, ps := range p.Passes {
			if _, ok := ps.(composer.Flash); ok {
				p.Passes[i] = fl
			}
		}
		reg.Profiles[composer.DeviceGPU] = p
	}
	return reg
}

// flashRun forms case c's attention for a 512-row chunk at position p0 in
// the served models' pool layout on d, runs it on seeded inputs and returns
// its output's words; with rounds past zero it logs each code's median
// microseconds over that many rounds, and the kernels' resources.
func flashRun(t testing.TB, d backend.Device, reg *composer.Registry, dev composer.Device, c attendRowsCase, p0, rounds int) []uint32 {
	return flashRunWith(t, d, reg, dev, c, p0, rounds, false, nil)
}

// flashRunWith is flashRun with the value history's words passed through
// edit before they are written, where it is set; latent states a history
// whose values are its keys' rows, one kv head of binary16 rows (MLA's).
func flashRunWith(t testing.TB, d backend.Device, reg *composer.Registry, dev composer.Device, c attendRowsCase, p0, rounds int, latent bool, edit func([]uint32)) []uint32 {
	fc := newFlashCall(t, d, reg, dev, c, p0, latent, edit)
	defer fc.close()
	for ci := range fc.codes {
		fc.one(ci)
	}
	words := fc.result()
	if rounds == 0 {
		return words
	}
	med := func(v []float64) float64 {
		s := append([]float64(nil), v...)
		sort.Float64s(s)
		return s[len(s)/2]
	}
	for ci, cd := range fc.codes {
		var us []float64
		for range rounds {
			us = append(us, fc.time(func() { fc.one(ci) }))
		}
		t.Logf("%s %dq%dkv%dd f32 values %v scaleadd %v rows %d at %d: %-24s %v %4d workgroups of %4d, keys %+v: %8.1f us  %s", d.Name(), c.heads, c.kvh, c.dim,
			c.f32v, dev.ScaleAdd && !dev.ScaleRows, fc.R, p0, cd.Name, cd.Passes[len(cd.Passes)-1], cd.LiveGroups(fc.R), cd.GPU.Group[0], cd.Keys, med(us), fc.resources(ci))
	}
	return words
}

// flashCall is case c's attention formed and bound on d for a chunk at p0,
// as flashRunWith runs it.
type flashCall struct {
	t     testing.TB
	codes []composer.Code
	op    *loneOp
	args  [][]backend.Buf
	out   backend.Buf
	R, w  int
	bufs  []backend.Buf
}

func (fc *flashCall) close() {
	if fc.op != nil {
		fc.op.close()
	}
	for _, bf := range fc.bufs {
		bf.Free()
	}
}

func (fc *flashCall) sync() {
	if err := fc.out.Read(make([]byte, 4)); err != nil {
		fc.t.Fatal(err)
	}
}

func (fc *flashCall) one(ci int) {
	if err := fc.op.kerns[ci].Launch(fc.codes[ci].LiveGroups(fc.R), fc.codes[ci].GPU.Group[0], fc.args[ci]...); err != nil {
		fc.t.Fatal(err)
	}
}

// time is f's mean microseconds over five runs, the queue drained before
// and after.
func (fc *flashCall) time(f func()) float64 {
	const reps = 5
	fc.sync()
	t0 := time.Now()
	for range reps {
		f()
	}
	fc.sync()
	return float64(time.Since(t0).Nanoseconds()) / 1e3 / reps
}

func (fc *flashCall) result() []uint32 {
	res := make([]byte, 4*fc.w)
	if err := fc.out.Read(res); err != nil {
		fc.t.Fatal(err)
	}
	words := make([]uint32, len(res)/4)
	for i := range words {
		words[i] = binary.LittleEndian.Uint32(res[4*i:])
	}
	return words
}

func (fc *flashCall) resources(ci int) string {
	if r, ok := backend.KernelResourcesOf(fc.op.kerns[ci]); ok {
		return fmt.Sprintf("regs %d, spill %d, shared %d, resident %d", r.Regs, r.SpillBytes, r.SharedBytes, r.Resident)
	}
	return ""
}

// flashRequest is the attention newFlashCall forms: a chunk of R rows
// (512, or JITLLM_FLASH_ROWS) at position p0 over pages of 64.
func flashRequest(dev composer.Device, c attendRowsCase, p0 int, latent bool) (composer.Request, bool) {
	const page = 64
	R := 512
	if v, err := strconv.Atoi(os.Getenv("JITLLM_FLASH_ROWS")); err == nil && v > 0 {
		R = v
	}
	keys := (p0+R+page-1)/page*page + 2*page
	b := graph.New()
	hist := composer.History{Keys: composer.Pool{ByDim: true}, Values: composer.Pool{Half: !c.f32v}}
	var n int
	if latent {
		k := b.In("k", c.kvh*c.dim)
		n = b.KVAppend(k, k, 0)
		hist = composer.History{Keys: composer.Pool{Half: true}, Values: composer.Pool{Half: true}, ValuesInKeys: true}
	} else {
		n = b.KVAppend(b.In("k", c.kvh*c.dim), b.In("v", c.kvh*c.dim), 0)
	}
	halfKV := !latent && !c.f32v && os.Getenv("JITLLM_FLASH_KV") == "half"
	if halfKV {
		hist = composer.History{Keys: composer.Pool{Half: true}, Values: composer.Pool{Half: true}}
	}
	scale := 1 / math.Sqrt(float64(c.dim))
	b.Out(b.Attend(b.In("q", c.heads*c.dim), n, graph.Attrs{NHead: c.heads, NKVHead: c.kvh, HeadDim: c.dim, Scale: scale}))
	return composer.Request{Graph: b.G, Step: composer.Step{Rows: R, Page: page, Keys: keys, Seqs: 1}, Device: dev, History: hist}, halfKV
}

func newFlashCall(t testing.TB, d backend.Device, reg *composer.Registry, dev composer.Device, c attendRowsCase, p0 int, latent bool, edit func([]uint32)) *flashCall {
	req, halfKV := flashRequest(dev, c, p0, latent)
	g, R, page, keys := req.Graph, req.Step.Rows, req.Step.Page, req.Step.Keys
	_, codes, err := reg.Form(req)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(3))
	rnd := func(n int) []uint32 {
		x := make([]uint32, n)
		for i := range x {
			x[i] = math.Float32bits(float32(rng.NormFloat64()))
		}
		return x
	}
	w := c.kvh * c.dim
	rows := make([]uint32, R*4)
	for r := range R {
		p := uint32(p0 + r)
		copy(rows[r*4:], []uint32{0, 0, p + 1, p})
	}
	pages := make([]uint32, keys/page)
	for i := range pages {
		pages[i] = uint32(i)
	}
	vals := map[graph.ValueID][]uint32{}
	for _, in := range g.In {
		vals[in] = rnd(R * g.Values[in].Width)
	}
	vals[g.Out[0]] = make([]uint32, R*c.heads*c.dim)
	vpool := rnd(keys * w)
	if !c.f32v || latent {
		vpool = vpool[:keys*w/2]
		for i, x := range vpool {
			// Two binary16 values a word, each of a magnitude below one.
			vpool[i] = x&0xBBFFBBFF | 0x30003000
		}
	}
	if edit != nil {
		edit(vpool)
	}
	tables := map[string][]uint32{"rows": rows, "rows.n": {uint32(R)}, "pages": pages, "kv.k": rnd(keys * w), "kv.v": vpool}
	if halfKV {
		kp := rnd(keys * w / 2)
		for i, x := range kp {
			kp[i] = x&0xBBFFBBFF | 0x30003000
		}
		tables["kv.k"] = kp
	}
	if latent {
		tables["kv.k"] = vpool
	}
	fc := &flashCall{t: t, R: R, w: R * c.heads * c.dim}
	formed := false
	defer func() {
		if !formed {
			fc.close()
		}
	}()
	held := map[string]backend.Buf{}
	get := func(key string, words []uint32) backend.Buf {
		if bf, ok := held[key]; ok {
			return bf
		}
		bf, err := d.Alloc(max(4*len(words), 4))
		if err != nil {
			t.Fatal(err)
		}
		p := make([]byte, 4*len(words))
		for i, x := range words {
			binary.LittleEndian.PutUint32(p[4*i:], x)
		}
		if len(p) > 0 {
			if err := bf.Write(p); err != nil {
				t.Fatal(err)
			}
		}
		held[key], fc.bufs = bf, append(fc.bufs, bf)
		return bf
	}
	if dir := os.Getenv("JITLLM_FLASH_DUMP"); dir != "" {
		for ci, cd := range codes {
			src, err := ptx.Lower(cd.GPU, "sm_70")
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(fmt.Sprintf("%s/%d-%s.ptx", dir, ci, cd.Name), []byte(src), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	op, err := compileLone(d, codes)
	if err != nil {
		t.Fatal(err)
	}
	fc.op = op
	args := make([][]backend.Buf, len(codes))
	scratch := scratchBytes(codes)
	for ci, cd := range codes {
		for i, bd := range cd.Binds {
			o := bd.Operand
			var key string
			var words []uint32
			switch {
			case o.Kind == composer.OperandValue && vals[o.Value] != nil:
				key, words = fmt.Sprintf("v%d", o.Value), vals[o.Value]
			case o.Kind == composer.OperandTable && tables[tableName(o)] != nil:
				key, words = "t"+tableName(o), tables[tableName(o)]
			case bd.Words != nil:
				key, words = fmt.Sprintf("c%d.%d", ci, i), bd.Words
			case o.Kind == composer.OperandScratch || o.Kind == composer.OperandValue:
				key = scratchKey(o)
				words = make([]uint32, scratch[key]/4)
			default:
				t.Fatalf("%s binds %+v, which the probe does not hold", cd.Name, o)
			}
			args[ci] = append(args[ci], get(key, words))
		}
	}
	fc.codes, fc.args, fc.out = codes, args, held[fmt.Sprintf("v%d", g.Out[0])]
	formed = true
	return fc
}

// flashConfigs is the flash forms the probe times: JITLLM_FLASH_SHAPES, a
// comma list of ROWS:KEYS:SHARED[:SPLIT[:SLICES]], or the profile's alone.
func flashConfigs(t testing.TB) []composer.Flash {
	env := os.Getenv("JITLLM_FLASH_SHAPES")
	if env == "" {
		return []composer.Flash{{}}
	}
	var out []composer.Flash
	for _, f := range strings.Split(env, ",") {
		var v []int
		for _, x := range strings.Split(f, ":") {
			n, err := strconv.Atoi(x)
			if err != nil {
				t.Fatalf("JITLLM_FLASH_SHAPES %q: %v", f, err)
			}
			v = append(v, n)
		}
		if len(v) < 3 || len(v) > 5 {
			t.Fatalf("JITLLM_FLASH_SHAPES %q: want ROWS:KEYS:SHARED[:SPLIT[:SLICES]]", f)
		}
		fl := composer.Flash{Rows: v[0], Keys: v[1], Shared: v[2], Half: true}
		if len(v) >= 4 {
			fl.Split = v[3]
		}
		if len(v) == 5 {
			fl.Slices = v[4]
		}
		out = append(out, fl)
	}
	return out
}
