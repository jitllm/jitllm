package composer

import (
	"testing"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestEpilogueFusesAMapIntoTheKernelBeforeIt holds the epilogue pass to its
// own claim -- a map runs inside the workgroup kernel before it where that
// kernel's last step writes each element of the map's space whole -- and
// measures the reach it lacks.
//
// The pass had no test. It is in the GPU profile and it rewrites kernels, so a
// run where it fused nothing looked exactly like a run where it fused
// everything (RULE 10).
//
// Beside the fold it censuses every map the pass is handed by the distance back
// to the kernel producing what it reads: immediately after one, APART from one,
// or reading nothing an earlier kernel wrote. Epilogue.Apply pairs out[i] with
// out[i+1] alone, so a map apart from its producer is outside its reach by
// construction rather than by any condition it tests, and that count is the
// reach it lacks.
//
// This gate does not build an apart case, and two attempts to build one did not
// survive: an unrelated matvec placed between a map and its producer left the
// pass with NO map at all, an earlier pass having folded it into the consumer
// first. That is worth knowing before widening the pairing -- the composer may
// already order a producer beside its map -- but two attempts are not a survey,
// and the census is here so a real model's graph can answer it.
//
// Why it is worth measuring. Each map the pass leaves behind is a phase that
// stays, and a decode token is mostly phases: a persistent composition turned
// 744 launches into 128 kernels in 680 phases, and lost 4-11% for exactly that
// reason, because a block is a dependency chain (gpu-kernels.md, "A persistent
// decode block"). The note there says what wins is "fusion that keeps an
// intermediate on chip ... and so removes phases", which is this pass.
// Qwen4-35B-A3B runs 2610 kernel launches a token.
//
// A fold over a SCALAR is not a case this pass is for -- the kernel before it
// does not write each element of the map's space whole -- so a graph built from
// one says nothing about the pass either way. A first draft of this gate was
// built from one and read "folded nothing away", which would have been reported
// as a defect in the pass rather than in the graph.
func TestEpilogueFusesAMapIntoTheKernelBeforeIt(t *testing.T) {
	const embd, outw = 2048, 4096
	dev := Device{Kind: DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, ExactDiv: true, Regs: 32,
		Matrix: [3]int{16, 16, 16}, Fragment: ir.MMAVolta(), HalfPairs: true, VectorLoads: true,
		Shared: 96 << 10, GroupShared: 96 << 10, Buffers: 32}
	formats := map[jlm.Role]jlm.Type{jlm.RoleAttnQ: jlm.TypeQ4S}

	for _, arm := range []struct {
		name  string
		build func() *graph.Graph
	}{
		{"after", func() *graph.Graph {
			b := graph.New()
			x := b.In("x", embd)
			y := b.MatVec(x, jlm.RoleAttnQ, outw)
			b.Out(b.Map("act", graph.Attrs{Fn: graph.MapExp}, nil, outw, y))
			return b.G
		}},
	} {
		t.Run(arm.name, func(t *testing.T) {
			var in, out [][]*Kernel
			r := Default()
			p := r.Profile(DeviceGPU)
			var ps []Pass
			for _, q := range p.Passes {
				if q.Name() == "epilogue" {
					q = seenPass{q, &in, &out}
				}
				ps = append(ps, q)
			}
			p.Passes = ps
			r.SetProfile(DeviceGPU, p)
			if _, _, err := r.Form(Request{Graph: arm.build(), Formats: formats,
				Step: Step{Rows: 1, Page: 64, Keys: 1, ActWindow: 32}, Device: dev}); err != nil {
				t.Fatal(err)
			}
			if len(in) == 0 {
				t.Fatal("the epilogue pass never ran, so this arm held nothing")
			}

			writesOf := func(k *Kernel) map[Operand]bool {
				m := map[Operand]bool{}
				for _, s := range k.Stores {
					m[k.Bufs[s.Buf].Operand] = true
				}
				return m
			}
			readsOf := func(k *Kernel) map[Operand]bool {
				m := map[Operand]bool{}
				for _, nd := range k.Nodes {
					if nd.Op == OpLoad {
						m[k.Bufs[nd.Buf].Operand] = true
					}
				}
				return m
			}

			fused, maps, adjacent, apart, noProducer := 0, 0, 0, 0, 0
			for i := range in {
				if d := len(in[i]) - len(out[i]); d > 0 {
					fused += d
				}
				for j, k := range in[i] {
					if k.Kind != PrimMap {
						continue
					}
					maps++
					rd, at := readsOf(k), -1
					for q := j - 1; q >= 0; q-- {
						w, hit := writesOf(in[i][q]), false
						for o := range rd {
							if w[o] {
								hit = true
								break
							}
						}
						if hit {
							at = q
							break
						}
					}
					switch {
					case at < 0:
						noProducer++
					case at == j-1:
						adjacent++
					default:
						apart++
					}
				}
			}
			t.Logf("%s: epilogue ran %d time(s), folded %d kernel(s) away; of %d map(s), %d sat immediately "+
				"after a producer, %d sat APART from one, %d read nothing an earlier kernel wrote",
				arm.name, len(in), fused, maps, adjacent, apart, noProducer)

			if maps == 0 {
				t.Fatalf("%s: the pass was handed no map at all, so neither half of this arm held anything", arm.name)
			}
			if fused == 0 {
				t.Errorf("%s: folded nothing away with %d map(s) in front of it, %d immediately after a producer: "+
					"a pass in the profile that never fires reads like one that always does", arm.name, maps, adjacent)
			}
		})
	}
}
