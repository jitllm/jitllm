package engine

import (
	"math"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestACardKeepsTheBanksItStreams: a card streaming a mixture's experts with
// the CPU unlisted -- its frames' source the page cache's view -- keeps every
// bank it streams in its own frames, read in by the warm read behind
// placement, and its page space takes the selections that repeat. Once the
// warm read has read every streamed expert and stopped, and a prompt and
// eight tokens have run, the measured decode tokens:
//
//   - copy no byte out of host memory into the card's frames
//     (GPU.HostSourced) and read none from the file (File.PagedBytes): each
//     miss is sent from the frames that hold its page;
//   - hit the space (Stats.StreamCacheHits), and send less than the
//     selection: the bytes a token uploads are below its selected experts'
//     at the bytes a miss sends;
//   - read the same logits at the page cache's auto size and at 0.
//
// And the host holds no expert page, in the instance's view or the cache:
// the card's frames are the only reader of the banks they keep, and a copy
// on the host would be the banks held twice. The model is opened with a
// preload, as `jitllm run` and the server open it.
//
// synth-hf-ergo and the mixed-format Qwen3 mixture stream through a space
// of two selections a block, every block on the card. olmoe runs as `jitllm
// run -devices cuda:0 -vram 1200M` does, its space sized by what the budget
// leaves past the blocks.
//
// VIOLATION SIGNATURE. Frames sized to their staging alone because they have
// a source (sizeFrames from #487 until this gate): the warm read reads
// nothing, and every miss copies its page out of host memory into the
// staging (olmoe on a V100: 0 experts warmed, 73 GiB copied over 154
// tokens, 10.7 tok/s against 14.1). A preload run on the view of an
// instance that does not list the CPU (#491), or frames that keep the
// banks handing what they read to the cache: the host holds every expert
// page a second time (olmoe: 1024 pages, 3.8 GiB). A card whose composed
// state takes the space's room (main before the forms left with their
// blocks): olmoe's space is nine sheets, one block gets none, the space
// takes no hit and every token sends every selected expert (493 MB, 6.1
// tok/s).
func TestACardKeepsTheBanksItStreams(t *testing.T) {
	prompt := []int32{2, 7, 11, 19, 23, 31, 37, 43, 47, 53, 59, 61}
	for _, name := range oneSpaceModels() {
		t.Run(name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(name))
			for _, spec := range testdevices.Specs("cuda:0") {
				t.Run(spec, func(t *testing.T) {
					var ref [][]float32
					for _, arm := range []struct {
						name  string
						cache sched.Mem
					}{{"cache", sched.Auto()}, {"no cache", sched.Mem{}}} {
						t.Run(arm.name, func(t *testing.T) {
							got := keptBanksArm(t, path, spec, arm.cache, prompt, 24, func(m *model.Model) []gpu.Option {
								return append(streamedSpace(2*splitSlots(m)), uploadMisses())
							})
							if ref == nil {
								ref = got
								return
							}
							for i := range ref {
								for j := range ref[i] {
									if math.Float32bits(got[i][j]) != math.Float32bits(ref[i][j]) {
										t.Fatalf("token %d logit %d: %v %s, %v with the cache", i, j, got[i][j], arm.name, ref[i][j])
									}
								}
							}
						})
					}
				})
			}
		})
	}
	t.Run("olmoe", func(t *testing.T) {
		const name = "olmoe-1b-7b-0924-instruct-Q4_K_M.gguf"
		if _, ok := existingModel(testmodels.Path(name)); !ok {
			testmodels.Missing(t, "MODEL MISSING: %s", name)
		}
		path := jlmOf(t, testmodels.Path(name))
		for _, spec := range testdevices.Specs("cuda:0") {
			t.Run(spec, func(t *testing.T) {
				keptBanksArm(t, path, spec, sched.Auto(), prompt, 48, func(*model.Model) []gpu.Option {
					return []gpu.Option{gpu.WithBudget(sched.Bytes(1200 << 20))}
				})
			})
		}
	})
}

// warmedAll waits for the warm read behind placement to have read want
// experts and stopped, and fails t where it stops short of them. It reads
// behind the caller, at the disk's rate, so a gate that measures before it
// lands measures the warm read.
func warmedAll(t *testing.T, g *gpu.GPU, want int) {
	t.Helper()
	last, since := -1, time.Now()
	for {
		n := g.Stats().StreamWarmed
		if n != last {
			last, since = n, time.Now()
		}
		switch still := time.Since(since); {
		case n >= want && still >= time.Second:
			return
		case n < want && still >= 5*time.Second:
			t.Fatalf("the warm read behind placement read %d of the streamed blocks' %d experts into the card's frames", n, want)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// keptBanksArm runs prompt and then n greedy tokens on spec with every block
// on the card and the CPU unlisted, the host's pages through a page cache of
// size, and holds the tokens after the first eight to the gate's three
// counts, once the warm read has read every streamed expert. It returns the
// measured tokens' logits.
func keptBanksArm(t *testing.T, path, spec string, size sched.Mem, prompt []int32, n int, opts func(*model.Model) []gpu.Option) [][]float32 {
	t.Helper()
	m, err := model.Open(path, model.WithPreload(4))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec)}, opts(m)...)...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	pc := NewPageCache(size)
	defer pc.Close()
	s := testInstance(t, m, len(prompt)+n+8, WithKVF16(false), WithDevices(spec), WithPageCache(pc))
	defer s.Close()
	if err := s.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	mix := mixtureBlocks(m)
	st := g.Stats()
	if s.GPULayers() != m.Cfg.NLayer || st.Streaming != mix {
		t.Fatalf("%d of %d blocks on %s, %d of %d mixture blocks streaming: the configuration under test was not selected (%s)",
			s.GPULayers(), m.Cfg.NLayer, spec, st.Streaming, mix, declinesOf(st))
	}
	if st.SpaceBlocks != mix {
		t.Fatalf("%d of %d streaming blocks in the page space (%d sheet(s), %d block(s) without room): the card left the space no room, and every token sends every selected expert",
			st.SpaceBlocks, mix, st.StreamCacheSize, st.StreamCacheShort)
	}
	warmedAll(t, g, mix*m.Cfg.NExpert)
	l, err := s.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	argmax := func(l []float32) int32 {
		best := 0
		for i, v := range l {
			if v > l[best] {
				best = i
			}
		}
		return int32(best)
	}
	next := argmax(l)
	const settle = 8
	var out [][]float32
	var st0 gpu.Stats
	var copied0, paged0 uint64
	for i := range n {
		if i == settle {
			st0 = g.Stats()
			c, _ := g.HostSourced()
			copied0, paged0 = uint64(c), m.Container.PagedBytes()
		}
		l, err := s.Forward(next)
		if err != nil {
			t.Fatalf("Forward: %v (%s)", err, g.Err())
		}
		for _, v := range l {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("token %d: a non-finite logit", i)
			}
		}
		if i >= settle {
			out = append(out, append([]float32(nil), l...))
		}
		next = argmax(l)
	}
	st = g.Stats()
	c, _ := g.HostSourced()
	copied, paged := uint64(c)-copied0, m.Container.PagedBytes()-paged0
	hits, misses := st.StreamCacheHits-st0.StreamCacheHits, st.StreamCacheMisses-st0.StreamCacheMisses
	sent := st.StreamBytes - st0.StreamBytes
	tokens := n - settle
	h := m.Container.H
	onHost := 0
	for p := int(h.NBlocks) + int(h.NRunBlocks); p < m.Container.NPages(); p++ {
		if s.fr.Resident(p) {
			onHost++
		}
	}
	t.Logf("%d tokens: %d hit(s), %d miss(es), %d byte(s) sent, %d copied from host memory, %d read from the file; space %d sheet(s), %d block(s) without room, %d expert(s) warmed; %d of %d expert pages on the host",
		tokens, hits, misses, sent, copied, paged, st.StreamCacheSize, st.StreamCacheShort, st.StreamWarmed, onHost, h.NExpPages)
	switch selected := tokens * mix * m.Cfg.NExpertUsed; {
	case misses == 0:
		t.Fatal("the measured tokens missed no expert: nothing streamed, and the frames had nothing to send")
	case copied != 0:
		t.Fatalf("the measured tokens copied %d bytes out of host memory into the card's frames: the frames did not keep the banks they stream", copied)
	case paged != 0:
		t.Fatalf("the measured tokens read %d bytes from the file", paged)
	case st.StreamCacheShort != 0:
		t.Fatalf("%d block(s) without room in the space", st.StreamCacheShort)
	case hits == 0:
		t.Fatalf("%d misses and no hit: the space took no selection that repeated", misses)
	case hits+misses != selected:
		t.Fatalf("%d hits and %d misses over %d selections", hits, misses, selected)
	case sent >= int64(selected)*(sent/int64(misses)):
		t.Fatalf("%d bytes sent over %d tokens: every selected expert, at %d a miss", sent, tokens, sent/int64(misses))
	case onHost != 0:
		t.Fatalf("the host holds %d of the %d expert pages the card's frames keep: the banks are held twice", onHost, h.NExpPages)
	}
	return out
}
