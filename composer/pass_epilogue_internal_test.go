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
// counts what it DECLINES, by how far a declined map sits from the kernel
// that produced what it reads.
//
// The pass had no test. It is in the GPU profile and it rewrites kernels, so
// a run where it fused nothing would have looked exactly like a run where it
// fused everything (RULE 10).
//
// The census is the measurement a fusion lever needs. Epilogue.Apply walks
// ADJACENT pairs only -- out[i] against out[i+1] -- so a map whose producer is
// earlier but not immediately before it is never considered, however well it
// satisfies every other condition. Each one it declines is a phase that stays,
// and a phase is what a decode token is mostly made of: on a persistent
// composition 744 launches became 128 kernels in 680 phases, because the block
// is a dependency chain (gpu-kernels.md, "A persistent decode block"). The
// note there says what wins is "fusion that keeps an intermediate on chip ...
// and so removes phases", which is this pass, so how much reach it lacks is
// worth a number rather than a guess.
func TestEpilogueFusesAMapIntoTheKernelBeforeIt(t *testing.T) {
	// A matvec and an elementwise map over its whole output: the case the
	// pass names, where the kernel before writes each element of the map's
	// space whole and the map reads that element alone. A fold over a scalar
	// is NOT such a case, so a graph built from one says nothing about this
	// pass either way.
	const embd, outw = 2048, 4096
	dev := Device{Kind: DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, ExactDiv: true, Regs: 32,
		Matrix: [3]int{16, 16, 16}, Fragment: ir.MMAVolta(), HalfPairs: true, VectorLoads: true,
		Shared: 96 << 10, Buffers: 32}
	b := graph.New()
	x := b.In("x", embd)
	y := b.MatVec(x, jlm.RoleAttnQ, outw)
	b.Out(b.Emit(graph.OpMap, []graph.ValueID{y}, []graph.Result{{Name: "act", Width: outw}}, nil,
		graph.Attrs{Fn: graph.MapExp}, nil, nil)[0])
	g := b.G
	formats := map[jlm.Role]jlm.Type{jlm.RoleAttnQ: jlm.TypeQ4S}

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
	if _, _, err := r.Form(Request{Graph: g, Formats: formats,
		Step: Step{Rows: 1, Page: 64, Keys: 1, ActWindow: 32}, Device: dev}); err != nil {
		t.Fatal(err)
	}
	if len(in) == 0 {
		t.Fatal("the epilogue pass never ran, so this gate held nothing")
	}

	// writesOf is the operands kernel k stores, and readsOf those it loads.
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
		// Census the maps the pass was handed, by the distance back to the
		// kernel producing something they read.
		for j, k := range in[i] {
			if k.Kind != PrimMap {
				continue
			}
			maps++
			rd, at := readsOf(k), -1
			for q := j - 1; q >= 0; q-- {
				w := writesOf(in[i][q])
				hit := false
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
	t.Logf("epilogue ran %d time(s): %d kernel(s) folded away; of %d map(s) handed to it, %d sat immediately "+
		"after a producer, %d sat APART from one, %d read nothing an earlier kernel wrote",
		len(in), fused, maps, adjacent, apart, noProducer)

	if fused == 0 {
		t.Errorf("the epilogue pass folded nothing away over %d run(s) with %d map(s) in front of it, %d of them "+
			"immediately after a producer: a pass in the profile that never fires reads like one that always does",
			len(in), maps, adjacent)
	}
	// The pass considers out[i] against out[i+1] alone, so a map APART from
	// its producer is out of its reach by construction, not by any condition
	// it tests. That count is the reach it lacks, and it is reported rather
	// than bounded: bounding it would be asserting today's kernel order.
	if apart > 0 {
		t.Logf("%d map(s) of %d are out of the pass's reach because it pairs adjacent kernels only, not because "+
			"a condition refused them", apart, maps)
	}
}
