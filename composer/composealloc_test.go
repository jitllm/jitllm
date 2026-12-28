package composer_test

import (
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/graph"
)

// BenchmarkComposeAllocates is what one form costs the allocator. Forming is
// not on a token's path -- it runs only when an instance is made, relocated
// or tuned -- so it is held to no allocation budget, and nothing had
// measured what it spends.
//
// It spends a great deal. A 37 s instance of a 35B mixture on a V100 runs 39
// GC cycles whose heap reaches 2.7-4.9 GB and whose live set after each is
// 0.56-1.0 GB, so three quarters of every cycle is garbage. The passes are
// written clone-then-mutate: Kernel.clone copies eleven slices and detaches
// the per-node, per-buf and per-store ones, and there are over a hundred
// clone sites across the passes.
//
// This reports bytes and allocations for one Form of a real graph, so the
// cost of a pass that copies where it could patch is a number rather than an
// inference from gctrace. It is a benchmark, not a floor: RULE 4 keeps perf
// assertions out of correctness tests, and a floor here would pin today's
// pass list.
//
// Each arm runs under both walks (Profile.Serial): the passes that read
// nothing across kernels walk them side by side, and a goroutine a kernel is
// itself an allocation, so the walk belongs in the same measurement as the
// clones it parallelises. The side by side arm reads a wall and the serial
// one the work; bytes and allocations are the comparable pair, since a walk
// that spends more of them has moved cost rather than saved it.
func BenchmarkComposeAllocates(b *testing.B) {
	v100 := composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, ExactDiv: true, Regs: 32,
		Matrix: [3]int{16, 16, 16}, Fragment: ir.MMAVolta(), HalfPairs: true, VectorLoads: true, Shared: 96 << 10, GroupShared: 96 << 10, Buffers: 32}
	walks := []struct {
		name string
		reg  func() *composer.Registry
	}{
		{"side-by-side", composer.Default},
		{"serial", func() *composer.Registry { return composer.Default().WithSerialKernels(composer.DeviceGPU) }},
	}
	for _, arm := range []struct {
		name string
		keys int
		g    func() *graph.Graph
		more []composer.History
	}{
		{"attention", 262144, attentionOnly, nil},
		{"pooled-selection", 262144, pooledSelection, []composer.History{{ValuesInKeys: true, Period: 4}}},
	} {
		req := composer.Request{
			Graph:   arm.g(),
			History: composer.History{Keys: composer.Pool{ByDim: true}, Values: composer.Pool{Half: true}},
			More:    arm.more,
			Step:    composer.Step{Rows: 512, Page: 64, Keys: arm.keys, Seqs: 1},
			Device:  v100,
		}
		for _, w := range walks {
			b.Run(arm.name+"/"+w.name, func(b *testing.B) {
				// One form outside the timer, so a request that cannot form
				// fails the benchmark rather than timing an error path.
				if _, _, err := w.reg().Form(req); err != nil {
					b.Fatal(err)
				}
				b.ReportAllocs()
				b.ResetTimer()
				for b.Loop() {
					if _, _, err := w.reg().Form(req); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
