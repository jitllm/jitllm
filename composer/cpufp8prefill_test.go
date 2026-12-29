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
	"github.com/jitllm/jitllm/graph"
)

// TestComposedCPUFP8ExpertsAtAPrefillStep runs the expert matvec over MXFP8
// and NVFP4 banks formed for a prefill step's rows, every token live, at
// ragged widths, rows and tokens, held to the oracle. A step of rows deals
// an MXFP8 bank's rows to calls a fixed tile at a time, and a jam of the
// tile's every vector of rows does not fit the vector registers beside the
// E4M3 decode: its jam runs fewer a trip (Kernel.JamHalves), and on each tier
// (the host's, and on amd64 the SSE tier's) one arm at least must form it so.
// The violation: the picked sheet's second strip of rows (the vectors a jammed
// trip runs) in its first strip's place, as a jam reading the wrong strip
// would see it, must part from the oracle.
func TestComposedCPUFP8ExpertsAtAPrefillStep(t *testing.T) {
	arms := []namedCPUArm{{"host", hostArm()}}
	if runtime.GOARCH == "amd64" {
		arms = append(arms, namedCPUArm{"sse", cpuArm{tg: cpu.New(cpu.AtTier(cpu.TierSSE))}})
	}
	for _, arm := range arms {
		gateFP8ExpertsAtAPrefillStep(t, arm.name, arm.on)
	}
}

func gateFP8ExpertsAtAPrefillStep(t *testing.T, tier string, cpuOn cpuArm) {
	const E, P = 4, 2
	rng := rand.New(rand.NewSource(37))
	ran, halved := 0, 0
	for _, ty := range []jlm.Type{jlm.TypeMX8P, jlm.TypeNV4P} {
		for _, sh := range []struct{ K, rows, tokens int }{{96, 128, 3}, {160, 256, 5}, {32, 128, 7}, {2048, 512, 2}, {96, 64, 3}, {160, 200, 5}, {64, 72, 7}} {
			K, rows, tokens := sh.K, sh.rows, sh.tokens
			name := fmt.Sprintf("%s/%v/%dx%d/%d tokens", tier, ty, rows, K, tokens)
			dev := cpuDevice(cpuOn)
			b := graph.New()
			x := b.In("x", P*K)
			sel := b.In("sel", P)
			b.G.Values[sel].Elem = graph.ElemU32
			y := b.Emit(graph.OpExpertMatVec, []graph.ValueID{x, sel}, []graph.Result{{Name: "y", Width: P * rows}},
				[]graph.Binding{{Role: jlm.RoleExpGateBank, K: K, Rows: rows, Sheets: E}}, graph.Attrs{}, nil, nil)[0]
			b.Out(y)
			r := Default().WithoutInt8(DeviceCPU)
			ks, pcs, err := r.formCodes(Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleExpGateBank: ty},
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

			blocks, w := fp8Blocks(t, ty, E, rows, K, rng)
			bank := fp8Pack(t, ty, blocks, E, rows, K)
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
				want = append(want, fp8Ref(w[int(e)*rows*K:], xs[at*K:], rows, K)...)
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
			if e := cpuNMSE(run(bank), want); math.IsNaN(e) || !(e < 1e-9) {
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
			if e := cpuNMSE(run(fp8Pack(t, ty, moved, E, rows, K)), want); !(e > 1e-6) {
				t.Errorf("%s: the sheet's second strip of %d rows in its first's place reads %.3e: the gate cannot see a strip", name, strip, e)
			}
		}
	}
	if ran != 14 {
		t.Fatalf("%s: %d arms ran, want 14", tier, ran)
	}
	if halved == 0 {
		t.Fatalf("%s: no arm formed a jam of fewer vectors a trip than its tile holds: the gate ran nothing it is for", tier)
	}
	t.Logf("%s: %d arms, %d of them a halved jam", tier, ran, halved)
}
