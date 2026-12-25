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

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testlock"
)

// concatNormed forms and runs streams rows of d floats joined and normalised
// head by head (the hyper-connection's norm of its residual streams) on dev,
// in heads of head floats, with the join also handed on where keep is set (so it is made, the way a
// norm beside another reader would see it). It returns the normalised row,
// each launch's name, and the names of the buffers the launches bind.
func concatNormed(t *testing.T, dev backend.Device, xs [][]float32, d, head int, keep bool) (out []float32, names, bound []string) {
	t.Helper()
	H := len(xs)
	b := graph.New()
	var ins []graph.ValueID
	for k := range xs {
		ins = append(ins, b.In(fmt.Sprintf("stream_%d", k), d))
	}
	cat := b.Emit(graph.OpConcat, ins, []graph.Result{{Name: "joined", Width: H * d}}, nil, graph.Attrs{}, nil, nil)[0]
	norm := b.Emit(graph.OpHeadNorm, []graph.ValueID{cat}, []graph.Result{{Name: "normed", Width: H * d}}, nil,
		graph.Attrs{Eps: 1e-6, HeadDim: head}, nil, nil)[0]
	b.G.Out = []graph.ValueID{norm}
	if keep {
		b.G.Out = append(b.G.Out, cat)
	}
	_, codes, err := composer.Default().Form(composer.Request{Graph: b.G,
		Step: composer.Step{Rows: 1, Page: 64, Keys: 1, ActWindow: 32}, Device: gpuDevice(dev)})
	if err != nil {
		t.Fatal(err)
	}
	op, err := compileLone(dev, codes)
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
	alloc := func(w []uint32) backend.Buf {
		bf, err := dev.Alloc(max(4*len(w), 4))
		if err != nil {
			t.Fatal(err)
		}
		p := make([]byte, 4*len(w))
		for i, v := range w {
			binary.LittleEndian.PutUint32(p[4*i:], v)
		}
		if len(p) > 0 {
			if err := bf.Write(p); err != nil {
				t.Fatal(err)
			}
		}
		bufs = append(bufs, bf)
		return bf
	}
	vals := map[graph.ValueID]backend.Buf{}
	own := map[composer.Operand]backend.Buf{}
	for k, v := range ins {
		w := make([]uint32, d)
		for i, f := range xs[k] {
			w[i] = math.Float32bits(f)
		}
		vals[v] = alloc(w)
	}
	for ci, c := range codes {
		names = append(names, c.Name)
		args := make([]backend.Buf, len(c.Binds))
		for i, bd := range c.Binds {
			o := bd.Operand
			bound = append(bound, fmt.Sprintf("%v:%s", o.Kind, o.Name))
			switch {
			case o.Kind == composer.OperandValue:
				bf, ok := vals[o.Value]
				if !ok {
					bf = alloc(poisoned(int(max(bd.Bytes/4, 1))))
					vals[o.Value] = bf
				}
				args[i] = bf
			default:
				bf, ok := own[o]
				if !ok {
					w := bd.Words
					if w == nil {
						w = poisoned(int(max(bd.Bytes, 4) / 4))
					}
					bf = alloc(w)
					own[o] = bf
				}
				args[i] = bf
			}
		}
		if err := op.kerns[ci].Launch(c.Groups, c.GPU.Group[0], args...); err != nil {
			t.Fatalf("launching %s: %v", c.Name, err)
		}
	}
	raw := make([]byte, 4*H*d)
	if err := vals[norm].Read(raw); err != nil {
		t.Fatal(err)
	}
	for i := range H * d {
		out = append(out, math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:])))
	}
	return out, names, bound
}

// TestConcatIsNotMadeForItsHeadNorm runs four streams of a row, joined and
// normalised head by head, on every GPU present: where the head norm is the
// join's only reader the join is never formed (no launch of its own and no
// buffer of it bound), and where something else reads it it is, in heads of
// one stream, two and all four. Each head's result is held to its own norm in
// float64; the streams differ by a decade each, so another grouping's norm,
// the violation, is far from every one.
func TestConcatIsNotMadeForItsHeadNorm(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the gate runs on one")
	}
	const H, D = 4, 2048
	rng := rand.New(rand.NewSource(5))
	xs := make([][]float32, H)
	for k := range xs {
		xs[k] = make([]float32, D)
		for i := range xs[k] {
			xs[k][i] = float32(rng.NormFloat64() * math.Pow(10, float64(k)))
		}
	}
	// norm is each head of head floats normalised by its own mean square.
	norm := func(head int) []float64 {
		out := make([]float64, H*D)
		flat := make([]float64, 0, H*D)
		for k := range xs {
			for _, v := range xs[k] {
				flat = append(flat, float64(v))
			}
		}
		for h := 0; h < H*D; h += head {
			var ss float64
			for _, v := range flat[h : h+head] {
				ss += v * v
			}
			for i := h; i < h+head; i++ {
				out[i] = flat[i] / math.Sqrt(ss/float64(head)+1e-6)
			}
		}
		return out
	}
	nmse := func(got []float32, ref []float64) float64 {
		var num, den float64
		for i, g := range got {
			d := float64(g) - ref[i]
			num, den = num+d*d, den+ref[i]*ref[i]
		}
		return num / den
	}
	for _, dev := range devs {
		defer dev.Close()
		for _, head := range []int{D, 2 * D, H * D} {
			t.Run(fmt.Sprintf("%s/head%d", dev.API(), head), func(t *testing.T) {
				want, wrong := norm(head), norm(D)
				if head == D {
					wrong = norm(H * D)
				}
				got, names, bound := concatNormed(t, dev, xs, D, head, false)
				kept, keptNames, keptBound := concatNormed(t, dev, xs, D, head, true)
				if e := nmse(got, want); !(e < 1e-10) {
					t.Fatalf("the join never made: NMSE %.3g against each head's own norm", e)
				}
				if e := nmse(kept, want); !(e < 1e-10) {
					t.Fatalf("the join made: NMSE %.3g against each head's own norm", e)
				}
				if e := nmse(got, wrong); e < 1e-3 {
					t.Fatalf("the heads read another grouping's norm at NMSE %.3g: the gate cannot tell a head's norm from another's", e)
				}
				if slices.ContainsFunc(bound, func(s string) bool { return strings.Contains(s, "joined") }) {
					t.Fatalf("the join is bound by %v although only a head norm reads it", names)
				}
				if !slices.ContainsFunc(keptBound, func(s string) bool { return strings.Contains(s, "joined") }) {
					t.Fatalf("the join is not bound where the graph hands it on: %v", keptNames)
				}
				if len(names) >= len(keptNames) {
					t.Fatalf("the join never made is %d launches %v, made %d %v", len(names), names, len(keptNames), keptNames)
				}
				t.Logf("%s head %d: never made %d launches %v; made %d launches %v", dev.API(), head, len(names), names, len(keptNames), keptNames)
			})
		}
	}
}
