package composer_test

import (
	"encoding/binary"
	"fmt"
	"github.com/jitllm/jitllm/internal/testdevices"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testlock"
	"github.com/jitllm/jitllm/internal/testmodels"
)

type spreadRun struct {
	groups, group int
	out           [][]uint32
	nmse          []float64
}

// spreadRoles are the matvecs a case holds, one role each.
func spreadRoles() []jlm.Role { return []jlm.Role{jlm.RoleAttnQ, jlm.RoleAttnK, jlm.RoleAttnV} }

// runMatVecs forms one launch of len(rows) float matvecs over one input of K
// words on d under r, runs it with every output poisoned, and reads each row
// of each back with its error against float64.
func runMatVecs(t *testing.T, d backend.Device, r *composer.Registry, rows []int, K int, w [][]byte, x []float32) spreadRun {
	t.Helper()
	b := graph.New()
	in := b.In("x", K)
	formats := map[jlm.Role]jlm.Type{}
	outs := make([]graph.ValueID, len(rows))
	roles := spreadRoles()
	for i, n := range rows {
		outs[i] = b.MatVec(in, roles[i], n)
		formats[roles[i]] = jlm.TypeF32
	}
	b.Out(outs[0])
	b.G.Out = append(b.G.Out, outs[1:]...)
	_, codes, err := r.WithoutInt8(composer.DeviceGPU).Form(composer.Request{Graph: b.G, Formats: formats,
		Step: composer.Step{Rows: 1, Page: 64, Keys: 1, ActWindow: 32}, Device: gpuDevice(d)})
	if err != nil {
		t.Fatal(err)
	}
	if len(codes) != 1 {
		t.Fatalf("rows %v formed as %d launches, want one", rows, len(codes))
	}
	op, err := compileLone(d, codes)
	if err != nil {
		t.Fatal(err)
	}
	defer op.close()
	var bufs []backend.Buf
	defer func() {
		for _, bf := range bufs {
			bf.Free()
		}
	}()
	words := func(v []uint32) []byte {
		p := make([]byte, 4*len(v))
		for i, u := range v {
			binary.LittleEndian.PutUint32(p[4*i:], u)
		}
		return p
	}
	up := func(p []byte) backend.Buf {
		bf, err := d.Alloc(max(len(p), 4))
		if err != nil {
			t.Fatal(err)
		}
		if err := bf.Write(p); err != nil {
			t.Fatal(err)
		}
		bufs = append(bufs, bf)
		return bf
	}
	xs := make([]uint32, K)
	for i, v := range x {
		xs[i] = math.Float32bits(v)
	}
	outBuf := map[graph.ValueID]backend.Buf{}
	var args []backend.Buf
	for _, bd := range codes[0].Binds {
		o := bd.Operand
		var bf backend.Buf
		switch {
		case o.Kind == composer.OperandValue && o.Value == in:
			bf = up(words(xs))
		case o.Kind == composer.OperandValue:
			bf = up(words(poisoned(int(max(bd.Bytes/4, 1)))))
			outBuf[o.Value] = bf
		case o.Kind == composer.OperandWeight:
			i := slices.Index(spreadRoles(), o.Role)
			qs, dw, sc, err := layout.PackWeights(layout.Float32, w[i], rows[i], K)
			if err != nil {
				t.Fatal(err)
			}
			bf = up(words([][]uint32{qs, dw, sc}[o.Region]))
		default:
			ws := bd.Words
			if ws == nil {
				ws = make([]uint32, int(max(bd.Bytes, 4)/4))
			}
			bf = up(words(ws))
		}
		args = append(args, bf)
	}
	if err := op.kerns[0].Launch(codes[0].LiveGroups(1), codes[0].GPU.Group[0], args...); err != nil {
		t.Fatal(err)
	}
	run := spreadRun{groups: codes[0].LiveGroups(1), group: codes[0].GPU.Group[0]}
	for i, n := range rows {
		bf := outBuf[outs[i]]
		if bf == nil {
			t.Fatalf("rows %v: output %d is bound to nothing", rows, i)
		}
		p := make([]byte, 4*n)
		if err := bf.Read(p); err != nil {
			t.Fatal(err)
		}
		got := make([]uint32, n)
		var num, den float64
		for j := range n {
			got[j] = binary.LittleEndian.Uint32(p[4*j:])
			want := 0.0
			for k := range K {
				want += float64(math.Float32frombits(binary.LittleEndian.Uint32(w[i][4*(j*K+k):]))) * float64(x[k])
			}
			g := float64(math.Float32frombits(got[j]))
			num, den = num+(g-want)*(g-want), den+want*want
		}
		run.out = append(run.out, got)
		run.nmse = append(run.nmse, num/den)
	}
	return run
}

// TestSplitSpreadHoldsTheSum forms and runs float matvecs on every GPU
// present with the workgroup split as it ships and spread at 128 and at 256
// threads (Split.Spread). A spread launch is held to the float64 dot, to the
// shipped launch bit for bit (a narrower workgroup holds fewer rows of the
// same segments, so each row is summed in the same order), to one launch
// where the shipped form is one, and to the geometry it is for: more
// workgroups of fewer threads where the shipped launch holds under a quarter
// of the card's units, the same launch where it holds more. Every output is
// poisoned before the launch, so a row no thread wrote reads NaN. The
// violation, every split's last segment dropped, must fail the same gate.
func TestSplitSpreadHoldsTheSum(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the gate runs on one")
	}
	type shape struct {
		name string
		rows []int
		K    int
	}
	// "one workgroup" ships a single workgroup, under a quarter of any card
	// stating units: an Apple M4's 10 hold every other shape's launch wide,
	// so without it the gate selected no spread on a card that states its
	// units and compared the shipped launch with itself.
	shapes := []shape{
		{"one workgroup", []int{8}, 4096},
		{"hc down", []int{256}, 8192},
		{"few rows", []int{64}, 4096},
		{"ragged rows", []int{40}, 4096},
		{"a pair", []int{128, 128}, 4096},
		{"q k v", []int{4096, 1024, 1024}, 4096},
	}
	spreadSel, stated := 0, 0
	for _, d := range devs {
		defer d.Close()
		units := 0
		if m, ok := d.(backend.MultiprocessorDevice); ok {
			units = m.Multiprocessors()
		}
		if units > 0 {
			stated++
		}
		for _, sh := range shapes {
			t.Run(fmt.Sprintf("%s/%s", d.API(), sh.name), func(t *testing.T) {
				rng := rand.New(rand.NewSource(11))
				w := make([][]byte, len(sh.rows))
				for i, n := range sh.rows {
					w[i] = tiledWeights(quant.F32, layout.Float32, n, sh.K, rng)
				}
				x := make([]float32, sh.K)
				for i := range x {
					x[i] = float32(rng.NormFloat64())
				}
				base := runMatVecs(t, d, composer.Default(), sh.rows, sh.K, w, x)
				for i, e := range base.nmse {
					if !(e < 1e-10) {
						t.Fatalf("shipped launch, output %d: NMSE %.3g against float64", i, e)
					}
				}
				for _, n := range []int{128, 256} {
					r := composer.Default()
					r.SpreadSplits(composer.DeviceGPU, n)
					got := runMatVecs(t, d, r, sh.rows, sh.K, w, x)
					t.Logf("%s %s: shipped %dx%d, spread %d %dx%d", d.API(), sh.name, base.groups, base.group, n, got.groups, got.group)
					for i, e := range got.nmse {
						if !(e < 1e-10) {
							t.Fatalf("spread %d, output %d: NMSE %.3g against float64", n, i, e)
						}
						if !slices.Equal(got.out[i], base.out[i]) {
							t.Fatalf("spread %d, output %d: not the shipped launch's sum bit for bit", n, i)
						}
					}
					wide := units > 0 && 4*base.groups >= units
					switch {
					case wide && (got.groups != base.groups || got.group != base.group):
						t.Fatalf("spread %d: %dx%d where the shipped launch %dx%d already holds a quarter of %d units", n, got.groups, got.group, base.groups, base.group, units)
					case !wide && units > 0 && (got.groups <= base.groups || got.group >= base.group):
						t.Fatalf("spread %d: %dx%d where the shipped launch %dx%d holds under a quarter of %d units", n, got.groups, got.group, base.groups, base.group, units)
					case got.groups*got.group < base.groups*base.group:
						t.Fatalf("spread %d: %dx%d threads against the shipped %dx%d: rows were lost", n, got.groups, got.group, base.groups, base.group)
					}
					if got.groups != base.groups {
						spreadSel++
					}
				}
				r := composer.Default()
				r.SpreadSplits(composer.DeviceGPU, 128)
				r.DropSegments(composer.DeviceGPU)
				cut := runMatVecs(t, d, r, sh.rows, sh.K, w, x)
				for i, e := range cut.nmse {
					if e < 1e-6 {
						t.Fatalf("with every split's last segment dropped, output %d reads NMSE %.3g: the gate cannot see a split that sums wrong", i, e)
					}
				}
			})
		}
	}
	switch {
	case stated == 0:
		// A spread narrows a launch until it holds a workgroup for a quarter
		// of the device's units, so no device here can select one: the arms
		// above still hold every spread launch to the float64 dot and to the
		// shipped launch bit for bit, and the geometry each is for is the
		// claim that went unasserted (RULE 11: the device is the task).
		testmodels.Missing(t, "no device here states its units, so a spread has nothing to narrow")
	case spreadSel == 0:
		t.Fatal("no launch changed under spread on any device: the gate compared the shipped launch with itself")
	}
}
