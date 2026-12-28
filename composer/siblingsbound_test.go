package composer

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestSiblingsHoldTheJoinToTheWorkgroupMemoryTheDeviceStates forms two
// projections of one prompt's rows, each of another format, up to the
// siblings pass, one's workgroup arrays restated as words of another kind
// so no share can take the other's: joined, the launch declares both,
// 64 KiB, past the 48 KiB a V100 states a workgroup under Vulkan, where
// each alone declares 32 KiB. Stating that figure, the pass must run them
// apart, as the lowering would refuse the join; stating none, they join and
// declare past it, so the figure is what keeps them apart; stating the
// join's own bytes, they join again.
func TestSiblingsHoldTheJoinToTheWorkgroupMemoryTheDeviceStates(t *testing.T) {
	const group = 48 << 10
	dev := Device{Kind: DeviceGPU, Slots: 80 * 2048, Lanes: ir.SubgroupLanes, Units: 80, ExactDiv: true, VectorLoads: true, Buffers: 32}
	for _, rows := range []int{64, 512} {
		for _, f := range [][2]jlm.Type{{jlm.TypeQ4S, jlm.TypeQ8}, {jlm.TypeQ6S, jlm.TypeF16}, {jlm.TypeQ8, jlm.TypeQ8}} {
			b := graph.New()
			x := b.In("x", 1024)
			b.Out(b.MatVec(x, jlm.RoleFFNGate, 3072))
			b.Out(b.MatVec(x, jlm.RoleFFNUp, 3072))
			r := Default()
			prof := r.Profile(DeviceGPU)
			at := slices.IndexFunc(prof.Passes, func(p Pass) bool { return p.Name() == Siblings{}.Name() })
			if at < 0 {
				t.Fatal("the card's profile runs no siblings pass")
			}
			prof.Passes = prof.Passes[:at]
			r.SetProfile(DeviceGPU, prof)
			ks, err := r.formKernels(Request{Graph: b.G, Device: dev, Step: Step{Rows: rows, Page: 64, Keys: 1, ActWindow: 32},
				Formats: map[jlm.Role]jlm.Type{jlm.RoleFFNGate: f[0], jlm.RoleFFNUp: f[1]}})
			if err != nil {
				t.Fatalf("%d rows, %v beside %v: %v", rows, f[0], f[1], err)
			}
			last := -1
			for i, k := range ks {
				if slices.ContainsFunc(k.Bufs, func(bf Buf) bool { return bf.Kind == BufShared }) {
					last = i
				}
			}
			if last < 0 {
				t.Fatalf("%d rows, %v beside %v: no kernel declares workgroup memory", rows, f[0], f[1])
			}
			for i, bf := range ks[last].Bufs {
				if bf.Kind == BufShared {
					ks[last].Bufs[i].Elem = ir.U32
					if bf.Elem == ir.U32 {
						ks[last].Bufs[i].Elem = ir.F32
					}
				}
			}
			alone := 0
			for _, k := range ks {
				alone = max(alone, sharedBytes(k))
			}
			loose, err := Siblings{}.Apply(ks, dev)
			if err != nil {
				t.Fatal(err)
			}
			joined := 0
			for _, k := range loose {
				if slices.Contains(k.Passes, Siblings{}.Name()) {
					joined = max(joined, sharedBytes(k))
				}
			}
			if alone > group || joined <= group {
				t.Fatalf("%d rows, %v beside %v: %d bytes alone, %d joined stating no figure; want at most %d alone and past it joined, or this gate proves nothing",
					rows, f[0], f[1], alone, joined, group)
			}
			stated := dev
			stated.GroupShared = group
			tight, err := Siblings{}.Apply(ks, stated)
			if err != nil {
				t.Fatal(err)
			}
			for _, k := range tight {
				if n := sharedBytes(k); n > group {
					t.Errorf("%d rows, %v beside %v: %s declares %d bytes of workgroup memory, past the %d the device states (%s; passes %v)",
						rows, f[0], f[1], k.Name, n, group, sharedParts(k), k.Passes)
				}
			}
			wide := dev
			wide.GroupShared = joined
			if out, err := (Siblings{}).Apply(ks, wide); err != nil || len(out) != len(loose) {
				t.Errorf("%d rows, %v beside %v: stating the %d bytes the join declares, %d launches (%v), want the %d stating none",
					rows, f[0], f[1], joined, len(out), err, len(loose))
			}
			t.Logf("%d rows, %v beside %v: %d bytes alone, %d joined; %d launches stating none, %d stating %d", rows, f[0], f[1], alone, joined, len(loose), len(tight), group)
		}
	}
}
