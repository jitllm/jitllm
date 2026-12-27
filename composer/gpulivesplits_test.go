package composer_test

import (
	"encoding/binary"
	"fmt"
	"github.com/jitllm/jitllm/internal/testdevices"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/engine/probe"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testlock"
)

// TestDecodeSplitFollowsTheHistory forms a decode step's attention on every
// GPU at a history bound of 4096 positions and of 262144, a step of one row
// and of eight rows a call of one row takes (the band of a joint step of
// few sessions), and runs it at histories of one position, a ragged few,
// each side of every bound where the step's partitions change, and the
// bound's last: each output held to the definition, and the partitions that
// did work (a partial whose sum is past zero) and the workgroups launched
// counted. At a history both forms hold, both take the same partitions and
// launch the same workgroups -- the step's history, not the form's bound,
// sizes the work -- and no more partitions do work than the history's
// partitions (Partitions.Of). A form whose partitions followed its bound
// launches and fills its bound's at every history. A device whose step runs
// a row's partitions in order in one workgroup (Running) is held to the
// definition and to the same launch at both bounds; a CUDA card runs them
// side by side, and the gate fails where none did.
func TestDecodeSplitFollowsTheHistory(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	defer func() {
		for _, d := range devs {
			d.Close()
		}
	}()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU")
	}
	ran, apart := 0, map[string]int{}
	for _, d := range devs {
		for _, sh := range [][3]int{{16, 8, 128}, {8, 2, 256}} {
			for _, rows := range []int{1, 8} {
				name := fmt.Sprintf("%s/%dq%dkv%dd/rows%d", d.API(), sh[0], sh[1], sh[2], rows)
				t.Run(name, func(t *testing.T) {
					short := map[int][2]int{}
					for _, bound := range []int{4096, 262144} {
						f := formDecode(t, d, sh, rows, bound)
						defer f.close()
						if len(f.parts.Count) > 0 {
							apart[d.API()]++
						}
						hists := []int{1, 2, 37, 1000, 3000, bound - 1, bound}
						for _, from := range f.parts.From {
							if from <= 20000 {
								hists = append(hists, from-1, from, from+1)
							}
						}
						slices.Sort(hists)
						for _, n := range slices.Compact(hists) {
							if n < 1 || n > bound {
								continue
							}
							worked, groups := f.run(t, n)
							ran++
							if want := f.parts.Of(n); worked > want {
								t.Errorf("bound %d, %d positions: %d partitions did work, past the history's %d", bound, n, worked, want)
							}
							if n > 3000 {
								continue
							}
							if s, ok := short[n]; ok && s != [2]int{worked, groups} {
								t.Errorf("%d positions: %d partitions did work over %d workgroups at bound 4096, %d over %d at bound %d",
									n, s[0], s[1], worked, groups, bound)
							}
							short[n] = [2]int{worked, groups}
						}
						t.Logf("bound %d: partitions %v from %v; at 1000 positions %v", bound, f.parts.Count, f.parts.From, short[1000])
					}
				})
			}
		}
	}
	if ran == 0 {
		t.Fatal("no history ran")
	}
	for _, d := range devs {
		if d.API() == "ptx" && apart["ptx"] == 0 {
			t.Fatal("no CUDA form ran its partitions side by side: the gate counted nothing on the device the split's launch serves")
		}
	}
}

// TestSplitWaveIsWhatTheCardHolds forms a decode step's attention on every
// CUDA device and holds the wave its partitions are counted in to the
// driver's occupancy of the compiled stage: a wave the card does not hold
// leaves the last one part empty (on a V100, 320 workgroups where it holds
// 240 at once ran 13% slower than 240).
func TestSplitWaveIsWhatTheCardHolds(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	defer func() {
		for _, d := range devs {
			d.Close()
		}
	}()
	ran := 0
	for _, d := range devs {
		m, ok := d.(backend.MultiprocessorDevice)
		if d.API() != "ptx" || !ok {
			continue
		}
		for _, sh := range [][3]int{{16, 8, 128}, {8, 2, 256}} {
			f := formDecode(t, d, sh, 1, 40960)
			for _, k := range f.kerns {
				r, ok := backend.KernelResourcesOf(k)
				if !ok || r.Name != "stage" {
					continue
				}
				ran++
				want := m.Multiprocessors() * r.Resident
				if got := composer.SplitWave(1, sh[0], sh[1], sh[2], gpuDevice(d)); got != want {
					t.Errorf("%dq%dkv%dd: partitions counted in waves of %d workgroups, the card holds %d (%d a unit, %d bytes of workgroup memory)",
						sh[0], sh[1], sh[2], got, want, r.Resident, r.SharedBytes)
				}
			}
			f.close()
		}
	}
	if ran == 0 {
		t.Skip("no CUDA device: the driver's occupancy is the gate's reference")
	}
}

// TestResidentProbeReadsTheDriversOccupancy holds the residency probe to the
// driver's occupancy of its own walk on every CUDA device, at workgroups
// bounded by their threads and by their workgroup memory: the probe is the
// reference where no driver states an occupancy, and a walk that loads the
// unit with its threads counts a unit's workgroups short.
func TestResidentProbeReadsTheDriversOccupancy(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	defer func() {
		for _, d := range devs {
			d.Close()
		}
	}()
	ran := 0
	for _, d := range devs {
		m, ok := d.(backend.MultiprocessorDevice)
		if d.API() != "ptx" || !ok {
			continue
		}
		for _, threads := range []int{32, 128, 256} {
			for _, bytes := range []int{8192, 16384, 26624} {
				w, err := composer.ResidentWalk(gpuDevice(d), threads, bytes/4, 1, threads)
				if err != nil {
					t.Fatal(err)
				}
				k, err := d.Compile(w)
				if err != nil {
					t.Fatal(err)
				}
				r, ok := backend.KernelResourcesOf(k)
				k.Close()
				if !ok {
					t.Fatalf("%s: no occupancy of the walk", d.Name())
				}
				got, err := probe.Resident(d, threads, bytes)
				if err != nil {
					t.Fatal(err)
				}
				ran++
				if want := m.Multiprocessors() * r.Resident; got != want {
					t.Errorf("%s: %d threads, %d bytes: the probe reads %d workgroups resident, the driver %d", d.Name(), threads, bytes, got, want)
				}
			}
		}
	}
	if ran == 0 {
		t.Skip("no CUDA device: the driver's occupancy is the gate's reference")
	}
}

// TestSplitWaveIsMeasuredWhereTheCardStatesNone holds a split's wave on a
// device whose runtime states its units but not the workgroup memory a unit
// holds (Vulkan's vendor extensions) to what the card holds, measured: the
// unit's memory the probe measures (probe.UnitShared) makes the wave as
// many of the stage's workgroups as the card runs at once, by a walk of the
// stage's threads and workgroup memory (probe.Resident). A wave of 0 there
// left a count of a chunk a partition, a wave and a fraction: Qwen3-0.6B on
// the V100 read 0.944 of the bound's count at a 30k history.
func TestSplitWaveIsMeasuredWhereTheCardStatesNone(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	defer func() {
		for _, d := range devs {
			d.Close()
		}
	}()
	ran := 0
	for _, d := range devs {
		m, ok := d.(backend.MultiprocessorDevice)
		if _, states := d.(backend.SharedMemoryDevice); !ok || m.Multiprocessors() == 0 || states {
			continue
		}
		shared, err := probe.UnitShared(d)
		if err != nil {
			t.Fatalf("%s: %v", d.Name(), err)
		}
		dev := gpuDevice(d)
		dev.UnitShared = shared
		t.Logf("%s (%s): %d units, a unit holds %d bytes of workgroup memory", d.Name(), d.API(), m.Multiprocessors(), shared)
		for _, sh := range [][3]int{{16, 8, 128}, {8, 2, 256}} {
			got := composer.SplitWave(1, sh[0], sh[1], sh[2], dev)
			f := formDecode(t, d, sh, 1, 40960)
			for _, c := range f.codes {
				if c.GPU.Name != "stage" {
					continue
				}
				ran++
				bytes := 0
				var arrays []int
				for _, o := range c.GPU.Ops {
					if o.Kind == ir.OpShared {
						bytes += 4 * int(o.Imm)
						arrays = append(arrays, int(o.Imm))
					}
				}
				t.Logf("%dq%dkv%dd: the stage's workgroup arrays %v words, passes %v", sh[0], sh[1], sh[2], arrays, c.Passes)
				want, err := probe.Resident(d, c.GPU.Group[0], bytes)
				if err != nil {
					t.Fatalf("%s: %v", d.Name(), err)
				}
				if got == 0 || got != want {
					t.Errorf("%s: %dq%dkv%dd: partitions counted in waves of %d workgroups, the card holds %d of the stage's (%d threads, %d bytes of workgroup memory)",
						d.Name(), sh[0], sh[1], sh[2], got, want, c.GPU.Group[0], bytes)
				}
			}
			f.close()
		}
	}
	if ran == 0 {
		t.Skip("no device states its units and not a unit's workgroup memory")
	}
}

// decodeForm is a decode attention's codes compiled on a device.
type decodeForm struct {
	d          backend.Device
	sh         [3]int
	rows       int
	codes      []composer.Code
	kerns      []backend.Kernel
	parts      composer.Partitions
	q, k, v, o graph.ValueID
	part       composer.Operand
}

func formDecode(t *testing.T, d backend.Device, sh [3]int, rows, bound int) *decodeForm {
	t.Helper()
	b := graph.New()
	f := &decodeForm{d: d, sh: sh, rows: rows}
	f.k, f.v = b.In("k", sh[1]*sh[2]), b.In("v", sh[1]*sh[2])
	n := b.KVAppend(f.k, f.v, 0)
	f.q = b.In("q", sh[0]*sh[2])
	b.Out(b.Attend(f.q, n, graph.Attrs{NHead: sh[0], NKVHead: sh[1], HeadDim: sh[2], Scale: 1 / math.Sqrt(float64(sh[2]))}))
	f.o = b.G.Out[0]
	_, codes, err := composer.Default().Form(composer.Request{Graph: b.G, Step: composer.Step{Rows: rows, Page: 64, Keys: bound}, Device: gpuDevice(d),
		History: composer.History{Keys: composer.Pool{ByDim: true}, Values: composer.Pool{Half: true}}})
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range codes {
		if !c.Band.Runs(1) || !c.Keys.Runs(1) {
			continue
		}
		k, err := d.Compile(c.GPU)
		if err != nil {
			f.close()
			t.Fatalf("compiling %s: %v", c.Name, err)
		}
		f.codes, f.kerns = append(f.codes, c), append(f.kerns, k)
		if len(c.Parts.Count) > 0 {
			f.parts = c.Parts
		}
		for _, bd := range c.Binds {
			if strings.HasSuffix(bd.Operand.Name, ".part") {
				f.part = bd.Operand
			}
		}
	}
	if len(f.parts.Count) == 0 || f.part.Name == "" {
		f.parts = composer.Partitions{}
		t.Logf("bound %d: one workgroup a row runs the partitions in order (Running), the chunks its history holds: held to the definition, its launch the call's rows'", bound)
	}
	return f
}

func (f *decodeForm) close() {
	for _, k := range f.kerns {
		k.Close()
	}
}

// liveKey and liveVal are position p's element e of the history's factors:
// the keys double over the first 2048 positions, so a later partition's
// maximum passes an earlier one's and the merge's rescaling is load-bearing.
func liveKey(p, e int) float32 {
	return float32(math.Sin(float64(p)*0.7311+float64(e)*1.913) * 0.75 * (1 + float64(min(p, 2048))/2048))
}
func liveVal(p, e int) float32 { return float32(math.Cos(float64(p)*1.137 + float64(e)*0.377)) }

// run launches the form at a history of n positions, the last appended by
// the step, and holds its row to the definition: the partitions of head
// 0 that did work and the workgroups launched.
func (f *decodeForm) run(t *testing.T, n int) (worked, groups int) {
	t.Helper()
	const page = 64
	H, Hk, D := f.sh[0], f.sh[1], f.sh[2]
	w := Hk * D
	pages := (n + page - 1) / page
	kpool, vpool := make([]uint32, pages*page*w), make([]uint32, pages*page*w/2)
	for p := range n - 1 {
		pg, off := p/page, p%page
		for e := range w {
			kpool[(pg*w+e)*page+off] = math.Float32bits(liveKey(p, e))
			hv, i := uint32(quant.EncodeHalf(liveVal(p, e))), (pg*page+off)*w+e
			vpool[i/2] |= hv << (16 * (i % 2))
		}
	}
	q, k, v := make([]float32, f.rows*H*D), make([]float32, f.rows*w), make([]float32, f.rows*w)
	for i := range H * D {
		q[i] = float32(math.Sin(float64(i)*2.17)) * 2
	}
	for e := range w {
		k[e], v[e] = liveKey(n-1, e), liveVal(n-1, e)
	}
	table := make([]uint32, f.rows*4)
	copy(table, []uint32{0, 0, uint32(n), uint32(n - 1)})
	pt := make([]uint32, pages*f.rows)
	for i := range pages {
		pt[i] = uint32(i)
	}
	bufs := map[string][]uint32{"rows": table, "rows.win": slices.Clone(table), "rows.n": {1}, "rows.cut": {1}, "pages": pt, "kv.k": kpool, "kv.v": vpool,
		fmt.Sprintf("v%d", f.q): f32w(q), fmt.Sprintf("v%d", f.k): f32w(k), fmt.Sprintf("v%d", f.v): f32w(v), fmt.Sprintf("v%d", f.o): poisoned(f.rows * H * D)}
	held := map[string]backend.Buf{}
	defer func() {
		for _, b := range held {
			b.Free()
		}
	}()
	scratch := scratchBytes(f.codes)
	get := func(key string, words []uint32) backend.Buf {
		if b, ok := held[key]; ok {
			return b
		}
		b, err := f.d.Alloc(max(4*len(words), 4))
		if err != nil {
			t.Fatal(err)
		}
		held[key] = b
		raw := make([]byte, 4*len(words))
		for i, x := range words {
			binary.LittleEndian.PutUint32(raw[4*i:], x)
		}
		if len(raw) > 0 {
			if err := b.Write(raw); err != nil {
				t.Fatal(err)
			}
		}
		return b
	}
	read := func(key string, m int) []uint32 {
		raw := make([]byte, 4*m)
		if err := held[key].Read(raw); err != nil {
			t.Fatal(err)
		}
		words := make([]uint32, m)
		for i := range words {
			words[i] = binary.LittleEndian.Uint32(raw[4*i:])
		}
		return words
	}
	for ci, c := range f.codes {
		args := make([]backend.Buf, len(c.Binds))
		for i, bd := range c.Binds {
			o := bd.Operand
			var key string
			var words []uint32
			switch {
			case o.Kind == composer.OperandValue && bufs[fmt.Sprintf("v%d", o.Value)] != nil:
				key = fmt.Sprintf("v%d", o.Value)
				words = bufs[key]
			case o.Kind == composer.OperandTable && bufs[o.Name] != nil:
				key, words = "t"+o.Name, bufs[o.Name]
			case bd.Words != nil:
				key, words = fmt.Sprintf("c%d.%d", ci, i), bd.Words
			case o.Kind == composer.OperandScratch || o.Kind == composer.OperandValue:
				key = scratchKey(o)
				words = poisoned(int(scratch[key] / 4))
			default:
				t.Fatalf("%s binds %+v, which the gate does not hold", c.Name, o)
			}
			args[i] = get(key, words)
		}
		g := c.Groups
		if f.rows > 1 {
			g = c.LiveGroups(1)
		}
		g = c.Parts.Launch(g, n)
		if len(c.Parts.Count) > 0 || len(f.parts.Count) == 0 {
			groups += g
		}
		if err := f.kerns[ci].Launch(g, c.GPU.Group[0], args...); err != nil {
			t.Fatalf("launching %s: %v", c.Name, err)
		}
	}
	got := wf32(read(fmt.Sprintf("v%d", f.o), H*D))
	sc := make([][]float64, H)
	for h := range sc {
		sc[h] = make([]float64, n)
	}
	kvec, vvec := make([]float64, w), make([]float64, w)
	for p := range n {
		for e := range w {
			kvec[e] = float64(liveKey(p, e))
		}
		for h := range H {
			var s float64
			for e, x := range kvec[h/(H/Hk)*D : h/(H/Hk)*D+D] {
				s += float64(q[h*D+e]) * x
			}
			sc[h][p] = s / math.Sqrt(float64(D))
		}
	}
	sums := make([]float64, H)
	for h := range H {
		top := slices.Max(sc[h])
		for p := range n {
			sc[h][p] = math.Exp(sc[h][p] - top)
			sums[h] += sc[h][p]
		}
	}
	want := make([]float64, H*D)
	for p := range n {
		for e := range w {
			vvec[e] = float64(quant.DecodeHalf(quant.EncodeHalf(liveVal(p, e))))
		}
		for h := range H {
			kv, wt := h/(H/Hk), sc[h][p]/sums[h]
			for e := range D {
				want[h*D+e] += wt * vvec[kv*D+e]
			}
		}
	}
	var num, den float64
	for i, o := range want {
		x := float64(got[i]) - o
		num, den = num+x*x, den+o*o
	}
	band := 1e-8
	if !composer.ExactArithOn(f.d.API()) {
		band = 1e-6
	}
	if e := num / den; !(e <= band) {
		t.Errorf("%d positions: NMSE %.3e against the definition, past %.0e", n, e, band)
	}
	// A partial a row and head is the weighted sums padded to 32, then 32
	// copies of the maximum and 32 of the sum (mainWorkgroups), a slot a
	// partition.
	if len(f.parts.Count) == 0 {
		return 0, groups
	}
	part := read(scratchKey(f.part), int(scratch[scratchKey(f.part)]/4))
	stride := (D+31)/32*32 + 64
	for p := range f.parts.Of(0) {
		s := math.Float32frombits(part[p*stride+stride-32])
		if !math.IsNaN(float64(s)) && s > 0 {
			worked++
		}
	}
	return worked, groups
}
