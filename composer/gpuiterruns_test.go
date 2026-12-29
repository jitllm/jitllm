package composer_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testlock"
)

// TestComposedGPUIterateRuns holds an iteration whose elements each own a
// run of wider operands on every card, as TestComposedCPUIterateRuns holds
// the CPU device: the bound exact, the float within 1e-5, each output
// poisoned and guarded past its end.
func TestComposedGPUIterateRuns(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the gate proved nothing")
	}
	for _, d := range devs {
		defer d.Close()
		t.Run(d.API(), func(t *testing.T) {
			dev := gpuDevice(d)
			for _, c := range composer.RunCases() {
				t.Run(c.String(), func(t *testing.T) {
					g := composer.RunGraph(c)
					req := composer.Request{Graph: g, Step: composer.Step{Rows: 1, Page: 64, Keys: 1}, Device: dev, Apart: true}
					_, codes, err := composer.Default().FormKernels(req)
					if err != nil {
						t.Fatal(err)
					}
					var bufs []backend.Buf
					defer func() {
						for _, b := range bufs {
							b.Free()
						}
					}()
					alloc := func(w []uint32) backend.Buf {
						t.Helper()
						b, err := d.Alloc(4 * len(w))
						if err != nil {
							t.Fatal(err)
						}
						bufs = append(bufs, b)
						p := make([]byte, 4*len(w))
						for i, v := range w {
							binary.LittleEndian.PutUint32(p[4*i:], v)
						}
						if err := b.Write(p); err != nil {
							t.Fatal(err)
						}
						return b
					}
					in := composer.RunInputs(c)
					vals := map[graph.ValueID]backend.Buf{}
					for _, v := range g.Out {
						vals[v] = alloc(poisoned(g.Values[v].Width + 16))
					}
					for id, v := range g.Values {
						if w, ok := in[v.Name]; ok {
							vals[graph.ValueID(id)] = alloc(w)
						}
					}
					own := map[composer.Operand]backend.Buf{}
					for _, cd := range codes {
						k, err := d.Compile(cd.GPU)
						if err != nil {
							t.Fatalf("compiling %s: %v", cd.Name, err)
						}
						defer k.Close()
						args := make([]backend.Buf, len(cd.Binds))
						for i, bd := range cd.Binds {
							o := bd.Operand
							if b, ok := vals[o.Value]; o.Kind == composer.OperandValue && ok {
								args[i] = b
								continue
							}
							if o.Kind == composer.OperandValue {
								t.Fatalf("%s binds value %d, neither an input nor an output", cd.Name, o.Value)
							}
							b, ok := own[o]
							if !ok {
								w := bd.Words
								if w == nil {
									w = poisoned(int(max(bd.Bytes, 4) / 4))
								}
								b = alloc(w)
								own[o] = b
							}
							args[i] = b
						}
						if err := k.Launch(cd.Groups, cd.GPU.Group[0], args...); err != nil {
							t.Fatalf("launching %s: %v", cd.Name, err)
						}
					}
					var outs [][]uint32
					for _, v := range g.Out {
						raw := make([]byte, 4*(c.N+16))
						if err := vals[v].Read(raw); err != nil {
							t.Fatal(err)
						}
						o := make([]uint32, c.N+16)
						for i := range o {
							o[i] = binary.LittleEndian.Uint32(raw[4*i:])
						}
						for _, w := range o[c.N:] {
							if w != guardWord {
								t.Fatalf("%s was written past its end: %#x", g.Values[v].Name, w)
							}
						}
						outs = append(outs, o)
					}
					got := make([][]float32, c.N)
					for i := range got {
						got[i] = []float32{math.Float32frombits(outs[0][i]), math.Float32frombits(outs[1][i])}
					}
					if bad := composer.RunMismatch(got, composer.RunWant(c, in)); bad != "" {
						t.Fatalf("%d code(s): %s", len(codes), bad)
					}
				})
			}
		})
	}
}
