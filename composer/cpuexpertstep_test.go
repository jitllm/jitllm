package composer

import (
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"testing"
	"unsafe"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/oracle"
)

// TestComposedCPUExpertBanksAtAPrefillStep runs the expert matvec over banks
// formed for a prefill step's rows, every token live, at ragged widths, rows
// and tokens, held to the oracle, on the float forms (int8 off: MXFP8's and
// NVFP4's only form, and the CPU's reference arm for the byte formats). A
// step of rows deals a bank's rows to calls a fixed tile at a time, and a
// jam of the tile's every vector of rows does not fit the vector registers
// beside a decode to floats: its jam runs fewer a trip (Kernel.JamHalves).
// On each tier (the host's, and on amd64 the SSE tier's) every format but
// NVFP4 must form it so in one arm at least. The violation: the picked
// sheet's second strip of rows (the vectors a jammed trip runs) in its first
// strip's place, as a jam reading the wrong strip would see it, must part
// from the oracle.
func TestComposedCPUExpertBanksAtAPrefillStep(t *testing.T) {
	arms := []namedCPUArm{{"host", hostArm()}}
	if runtime.GOARCH == "amd64" {
		arms = append(arms, namedCPUArm{"sse", cpuArm{tg: cpu.New(cpu.AtTier(cpu.TierSSE))}})
	}
	for _, arm := range arms {
		gateExpertBanksAtAPrefillStep(t, arm.name, arm.on)
	}
}

func gateExpertBanksAtAPrefillStep(t *testing.T, tier string, cpuOn cpuArm) {
	const E, P = 4, 2
	rng := rand.New(rand.NewSource(37))
	type format struct {
		fp8    jlm.Type
		q      quant.Type
		halves bool
	}
	formats := []format{{fp8: jlm.TypeMX8P, halves: true}, {fp8: jlm.TypeNV4P}, {q: quant.Q4_0, halves: true},
		{q: quant.Q5_0, halves: true}, {q: quant.Q8_0, halves: true}, {q: quant.TQ2_0, halves: true}}
	ran := 0
	for _, f := range formats {
		jt := f.fp8
		if f.fp8 == 0 {
			var ok bool
			if jt, ok = jlm.TypeOf(f.q); !ok {
				t.Fatalf("%v has no container type", f.q)
			}
		}
		halved := 0
		for _, sh := range []struct{ K, rows, tokens int }{{96, 128, 3}, {160, 256, 5}, {32, 128, 7}, {2048, 512, 2}, {256, 64, 3}, {96, 64, 3}, {160, 200, 5}, {64, 72, 7}} {
			K, rows, tokens := sh.K, sh.rows, sh.tokens
			if f.fp8 == 0 && K%int(f.q.BlockElems()) != 0 {
				continue
			}
			name := fmt.Sprintf("%s/%v/%dx%d/%d tokens", tier, jt, rows, K, tokens)
			dev := cpuDevice(cpuOn)
			b := graph.New()
			x := b.In("x", P*K)
			sel := b.In("sel", P)
			b.G.Values[sel].Elem = graph.ElemU32
			y := b.Emit(graph.OpExpertMatVec, []graph.ValueID{x, sel}, []graph.Result{{Name: "y", Width: P * rows}},
				[]graph.Binding{{Role: jlm.RoleExpGateBank, K: K, Rows: rows, Sheets: E}}, graph.Attrs{}, nil, nil)[0]
			b.Out(y)
			r := Default().WithoutInt8(DeviceCPU)
			ks, pcs, err := r.formCodes(Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleExpGateBank: jt},
				Step: Step{Rows: tokens, Page: 64, Keys: 1, ActWindow: 32}, Device: dev})
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			codes := make([]Code, len(pcs))
			for i, pc := range pcs {
				codes[i] = pc.Code
			}
			strip := 0
			for _, k := range ks {
				if _, ok := weightOf(k); !ok || k.JamHalves == 0 || !k.wide() {
					continue
				}
				for _, l := range k.Loops {
					strip = max(strip, k.JamVectors*l.Wide)
				}
			}

			var blocks []byte
			var pack func([]byte) [3][]uint32
			var ref func(e int, x []float32) []float32
			if f.fp8 != 0 {
				var w []float32
				blocks, w = fp8Blocks(t, f.fp8, E, rows, K, rng)
				pack = func(b []byte) [3][]uint32 { return fp8Pack(t, f.fp8, b, E, rows, K) }
				ref = func(e int, x []float32) []float32 { return fp8Ref(w[e*rows*K:], x, rows, K) }
			} else {
				q, ok := layout.QuantOf(f.q)
				if !ok {
					t.Fatalf("%v has no device layout", f.q)
				}
				for range E {
					blocks = append(blocks, cpuTestWeights(f.q, q, rows, K, rng)...)
				}
				per := len(blocks) / E
				src := append([]byte(nil), blocks...)
				pack = func(b []byte) [3][]uint32 {
					var planes [3][]uint32
					for s := range E {
						qs, d, sc, err := layout.PackWeights(q, b[s*per:(s+1)*per], rows, K)
						if err != nil {
							t.Fatalf("%s: %v", name, err)
						}
						planes[0], planes[1], planes[2] = append(planes[0], qs...), append(planes[1], d...), append(planes[2], sc...)
					}
					for i := range planes {
						if len(planes[i]) == 0 {
							planes[i] = []uint32{0}
						}
					}
					return planes
				}
				ref = func(e int, x []float32) []float32 {
					out := make([]float32, rows)
					if err := oracle.MatVec(out, f.q, src[e*per:(e+1)*per], x, rows, K); err != nil {
						t.Fatalf("%s: %v", name, err)
					}
					return out
				}
			}
			xs := make([]float32, tokens*P*K)
			for i := range xs {
				xs[i] = float32(rng.NormFloat64())
			}
			sels := make([]uint32, tokens*P)
			for i := range sels {
				sels[i] = uint32(rng.Intn(E))
			}
			sels[0] = E - 1
			want := make([]float32, 0, tokens*P*rows)
			for at, e := range sels {
				want = append(want, ref(int(e), xs[at*K:(at+1)*K])...)
			}
			run := func(planes [3][]uint32) []float32 {
				t.Helper()
				out := make([]uint32, tokens*P*rows+16)
				nan := math.Float32bits(float32(math.NaN()))
				for i := range out {
					out[i] = nan
				}
				_, err := runCPUBound(cpuOn, codes, xs, 1, planes, nil, func(o Operand) []uint32 {
					switch {
					case o.Kind == OperandValue && o.Value == sel:
						return sels
					case o.Kind == OperandValue && o.Value == y:
						return out
					}
					return nil
				})
				if err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				for i, v := range out[tokens*P*rows:] {
					if v != nan {
						t.Fatalf("%s: the kernels wrote past the output's end, at element %d", name, i)
					}
				}
				return append([]float32(nil), unsafe.Slice((*float32)(unsafe.Pointer(&out[0])), tokens*P*rows)...)
			}
			if e := cpuNMSE(run(pack(blocks)), want); math.IsNaN(e) || !(e < 1e-9) {
				t.Errorf("%s: %.3e from the oracle", name, e)
			}
			ran++
			if strip == 0 {
				continue
			}
			halved++
			t.Logf("%s: a jam of %d rows a trip", name, strip)
			if 2*strip > rows {
				t.Fatalf("%s: a strip of %d rows, the bank %d: no second strip to move", name, strip, rows)
			}
			row := len(blocks) / (E * rows)
			moved := append([]byte(nil), blocks...)
			sheet := int(sels[0]) * rows * row
			first, second := moved[sheet:sheet+strip*row], moved[sheet+strip*row:sheet+2*strip*row]
			tmp := append([]byte(nil), first...)
			copy(first, second)
			copy(second, tmp)
			if e := cpuNMSE(run(pack(moved)), want); !(e > 1e-6) {
				t.Errorf("%s: the sheet's second strip of %d rows in its first's place reads %.3e: the gate cannot see a strip", name, strip, e)
			}
		}
		if f.halves && halved == 0 {
			t.Errorf("%s/%v: no arm formed a jam of fewer vectors a trip than its tile holds: the gate ran nothing it is for", tier, jt)
		}
	}
	if ran != 42 {
		t.Fatalf("%s: %d arms ran, want 42", tier, ran)
	}
}
