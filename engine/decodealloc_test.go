package engine

import (
	"fmt"
	"os"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device/cpudev"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"
)

// TestDecodeDoesNotAllocateAcrossCards holds a warm decode token at zero
// engine allocations where blocks read another block's history across two
// cards: the readers on one card, the block whose history they read on the
// other, the readers' card holding a copy of it appended every token. It is a
// gate of two cards, never one card under two backends (distinctCards).
func TestDecodeDoesNotAllocateAcrossCards(t *testing.T) {
	resident := WithPageBudget(sched.Bytes(1 << 40))
	for _, name := range []string{"synth-gemma4-e.gguf", "synth-gemma3n.gguf"} {
		t.Run(name, func(t *testing.T) {
			p := testmodels.Path(name)
			d := testdevices.Take(t, 2, "cuda:0,vulkan:1")
			g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(d[0] + "," + d[1])}, testTierOpts(t)...)...)
			if err != nil || g == nil {
				noDevice(t, d[0]+","+d[1], err)
			}
			defer g.Close()
			distinctCards(t, g)
			m, err := model.Open(jlmOf(t, p))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			_, cut := historyCut(t, m)
			up := map[int]Place{}
			for li := cut; li < m.Cfg.NLayer; li++ {
				up[li] = Place{On: d[1]}
			}
			r0 := g.Stats()
			decodeAllocs(t, m, g, resident,
				WithPlacement(Placement{Blocks: up, Rest: &Place{On: d[0]}, Head: &Place{On: d[0]}, Strict: true}))
			if n := g.Stats().HistoryCopyPages - r0.HistoryCopyPages; n == 0 {
				t.Fatalf("no page reached a history copy: the arm read no history across the cards")
			}
		})
	}
}

// TestDecodeDoesNotAllocateAcrossTheCPU holds a warm decode token at zero
// allocations with Gemma 4's and Gemma 3n's KV-sharing blocks split across
// the CPU device and a CUDA or a Vulkan card, both ways: the readers on the
// card, whose copy of the CPU's history takes the source's row every token,
// and the readers on the CPU device, whose copy takes it from the card's.
// The history is floats and binary16 (WithKVF16), whose pages the card
// narrows and widens.
// synth-gemma3n restated to keep each block's history past its rows
// (pastTheRows) copies entries, and a block reading two others' histories
// past its own (readsTwoFixture) copies those. Every byte the card holds
// after an arm is in its ledger, the copies' staging included.
func TestDecodeDoesNotAllocateAcrossTheCPU(t *testing.T) {
	resident := WithPageBudget(sched.Bytes(1 << 40))
	for _, name := range []string{"synth-gemma4-e.gguf", "synth-gemma3n.gguf", "synth-gemma3n.gguf@past", readsTwoFixture} {
		for _, c := range []struct{ readersUp, f16 bool }{{true, false}, {false, false}, {true, true}, {false, true}} {
			for _, d := range testdevices.Specs("cuda:0", "vulkan:0") {
				readersUp := c.readersUp
				t.Run(fmt.Sprintf("%s/readers-on-the-card-%t/f16-%t/%s", name, readersUp, c.f16, d), func(t *testing.T) {
					past := strings.HasSuffix(name, "@past")
					p := testmodels.Path(strings.TrimSuffix(name, "@past"))
					g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(d)}, testTierOpts(t)...)...)
					if err != nil || g == nil {
						noDevice(t, d, err)
					}
					defer g.Close()
					m, err := model.Open(jlmOf(t, p))
					if err != nil {
						t.Fatal(err)
					}
					defer m.Close()
					if past {
						f := m.FrontGraphs()
						for li := range f.Blocks {
							f.Blocks[li] = pastTheRows(f.Blocks[li], 1)
						}
					}
					_, cut := historyCut(t, m)
					lower, upper := d, nn.CPU
					if readersUp {
						lower, upper = nn.CPU, d
					}
					r0 := g.Stats()
					decodeAllocs(t, m, g, WithKVF16(c.f16), resident, crossPlace(m.Cfg.NLayer, cut, lower, upper))
					s := g.Stats()
					if readersUp && s.HostCopyPages == r0.HostCopyPages || !readersUp && s.HostReadPages == r0.HostReadPages {
						t.Fatalf("no page crossed to a copy (%d to the card's, %d to the CPU's): the arm read no history across the CPU and the card",
							s.HostCopyPages-r0.HostCopyPages, s.HostReadPages-r0.HostReadPages)
					}
					if s.Allocated > s.BudgetUsed {
						t.Fatalf("after the arm the card holds %d bytes and its ledger charges %d (%d of them its scratch): a buffer the copies made was not charged to the pool",
							s.Allocated, s.BudgetUsed, s.ScratchBytes)
					}
					t.Logf("after the arm the card holds %d bytes, its ledger charges %d (%d its scratch, %d rounding)", s.Allocated, s.BudgetUsed, s.ScratchBytes, s.RoundingBytes)
					n0, _ := r0.ServedPart(nn.ConvertedHalves)
					n1, _ := s.ServedPart(nn.ConvertedHalves)
					// A history past the rows' is held at f32 on the card: no
					// conversion crosses it.
					if want := c.f16 && !past; want != (n1 > n0) {
						t.Fatalf("%d binary16 page conversions with the history binary16 %t: the arm did not hold the pool it names", n1-n0, c.f16)
					}
				})
			}
		}
	}
}

// TestDecodeDoesNotAllocate holds a warm decode token at ZERO heap
// allocations, on the host and on every device backend present, for a
// dense model and a mixture. A count of allocations does not depend on the
// clock -- the same token allocates the same objects on a hot box and a cold
// one -- so this is a correctness-style gate and not a timing one (RULE 4).
// What does vary is the runtime's own caches refilling, which countAllocs
// tells apart from the engine's allocations by the stack that made them.
//
// What it guards is the closure handed to the worker pool or a device's owner
// thread: one that captures locals escapes and costs an allocation per region,
// which is how a token came to make 32-125 of them. The allocator and the
// collector are part of the token and no kernel counter sees them.
func TestDecodeDoesNotAllocate(t *testing.T) {
	// A dense model, a mixture, and a hybrid -- whose linear blocks keep a
	// recurrent state per session in the device's pools -- and the mixture
	// whose banks are of several formats (mixedSpaceModel), whose narrow
	// selection makes a split step's group count vary token to token.
	// JITLLM_ALLOC_MODELS adds more: a step's arms need every block on the
	// card, so a model only a large card holds (a latent-attention mixture,
	// gpt-oss's biased banks) is covered only where one is named.
	names := []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "olmoe-1b-7b-0924-instruct-Q4_K_M.gguf",
		mixedSpaceModel, "qwen35/Qwen3.5-0.8B-Q4_K_M.gguf", "synth-glm4moe.gguf",
		"synth-qwen2moe.gguf", "synth-ernie45moe.gguf", "synth-hunyuanmoe.gguf", "synth-minimaxm2.gguf",
		"hunyuan/tencent_Hunyuan-0.5B-Instruct-Q4_K_M.gguf", "Qwen3-0.6B-IQ4_XS.gguf"}
	// Every principle fixture (paging_test.go): one graph per architecture
	// that has no real model in the list above.
	for _, n := range slices.Concat(principleFixtures(), principleMixtures()) {
		if !slices.Contains(names, n) {
			names = append(names, n)
		}
	}
	if v := os.Getenv("JITLLM_ALLOC_MODELS"); v != "" {
		names = append(names, strings.Split(v, ",")...)
	}
	// The backends, by kind unless JITLLM_TEST_DEVICES names the devices: a
	// box whose default index is not the card under test pins them there.
	specs := testdevices.Specs("cuda", "vulkan", "metal")
	// Every block resident whatever the host has free: the gate measures a
	// resident model's decode, and the default page budget is eight tenths of
	// MemAvailable when the model opens. With other jobs holding the laptop's
	// memory that once fell below olmoe's 4 GiB, and its windows read 300-400
	// pages and allocated a read goroutine for each. A budget the model fits
	// is a choice of this gate, not a second path: paging is gated elsewhere
	// (TestPagingDoesNotChangeTheAnswer), and scripts/cap bounds what it holds.
	resident := WithPageBudget(sched.Bytes(1 << 40))
	// Every embedding model's warm call (embedprinciples_test.go).
	eachEmbedModel(t, func(t *testing.T, path string) { embedDoesNotAllocate(t, path, specs) })
	eachTagModel(t, func(t *testing.T, path string) { tagDoesNotAllocate(t, path, specs) })
	// Every prediction block's entry (specentry_test.go).
	eachSpecModel(t, specEntryDoesNotAllocate)
	for _, name := range names {
		t.Run(name, func(t *testing.T) {
			// jlmOf skips naming the model when neither it nor its container
			// is here, and opens a container alone on a host that keeps no
			// GGUFs (arm64).
			p := testmodels.Path(name)
			// The host's tuners pinned: they settle over hundreds of tokens,
			// allocating as they choose, and the gate cannot tell when that is
			// done. The device's split tuner runs at load and keeps its default.
			// The arms that need a model opened their own way run first and close
			// it before the shared one opens, so one copy is resident at a time:
			// olmoe twice is 9 GiB, past scripts/cap 8G's MemoryHigh, where the
			// kernel throttles the cgroup into reclaim and the gate crawls.
			// The CPU's blocks are what the composer forms for it (host).
			// The head on one device and the blocks on another, every part
			// composed: each token's input row is gathered on the head's device
			// and read back, and block 0's device uploads it as the residual
			// crosses (tier's materializeComposed). Two physical cards where
			// JITLLM_TEST_DEVICES names them.
			if name == "Llama-3.2-1B-Instruct-Q4_K_M.gguf" {
				t.Run("two-device", func(t *testing.T) {
					d := testdevices.Take(t, 2, "cuda:0,vulkan:1")
					g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(d[0] + "," + d[1])}, testTierOpts(t)...)...)
					if err != nil || g == nil {
						noDevice(t, d[0]+","+d[1], err)
					}
					defer g.Close()
					instOpts := []Option{resident, WithPlacement(Placement{Rest: &Place{On: d[1]}, Head: &Place{On: d[0]}})}
					m2, err := model.Open(jlmOf(t, p))
					if err != nil {
						t.Fatal(err)
					}
					defer m2.Close()
					r0 := g.Stats()
					decodeAllocs(t, m2, g, instOpts...)
					st := g.Stats()
					backs := st.EmbedReadBacks - r0.EmbedReadBacks
					n, _ := st.ServedPart(nn.ComposedEmbed)
					if backs < 64 || n < 64 {
						t.Fatalf("%d rows read back and %d composed on %s for blocks on %s: the arm did not cross devices (%s)",
							backs, n, d[0], d[1], declinesOf(st))
					}
					t.Logf("%d rows gathered on %s and read back for blocks on %s", backs, d[0], d[1])
				})
			}
			// The server's decode groups: a dense model, a mixture and a
			// hybrid split over two devices, two groups stepping at once.
			switch name {
			case "Llama-3.2-1B-Instruct-Q4_K_M.gguf", "olmoe-1b-7b-0924-instruct-Q4_K_M.gguf",
				"qwen35/Qwen3.5-0.8B-Q4_K_M.gguf":
				t.Run("two-device-groups", func(t *testing.T) { groupedStepAllocs(t, p, resident) })
			}
			// One CPU device for every arm's instance below, as a front end
			// holds one: its parts are composed once, not again for each
			// arm's device.
			cd, err := OpenCPU()
			if err != nil {
				t.Fatal(err)
			}
			defer cd.Close()
			instOpts2 := []Option{resident, WithCPU(cd)}
			m, err := model.Open(jlmOf(t, p))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			// The device keeps a model's forms while an instance holds the
			// model there (HoldModel): one held across the arms, as a
			// serving engine's are, keeps them for every arm's instances.
			hold := testInstance(t, m, 8, instOpts2...)
			defer hold.Close()
			t.Run("host", func(t *testing.T) {
				decodeAllocs(t, m, nil, instOpts2...)
			})
			// The step across host sessions (stepRouted) a server's step loop
			// runs a host-only model's requests through.
			t.Run("host-step", func(t *testing.T) { hostStepAllocs(t, m, false, instOpts2...) })
			t.Run("host-step-chunk", func(t *testing.T) { hostStepAllocs(t, m, true, instOpts2...) })
			// The q8_0 cache: its append is the generated quantizer, with
			// padding and spill space reserved at load, so a warm token
			// allocates nothing either.
			t.Run("host-q8", func(t *testing.T) {
				q8Opts := append(append([]Option(nil), instOpts2...), WithKVType(model.KVQ8_0))
				s := testInstance(t, m, 8, q8Opts...)
				q8 := s.KVType() == model.KVQ8_0
				s.Close()
				if !q8 {
					t.Fatal("a q8_0 cache was asked for and not selected")
				}
				decodeAllocs(t, m, nil, q8Opts...)
			})
			// A free-memory floor's watches read while the tokens run, every
			// millisecond: the host's through the instance's quota, the
			// card's through the tier's.
			if name == "Llama-3.2-1B-Instruct-Q4_K_M.gguf" {
				// The instance paging under a budget of three pages, every
				// page-in out of the process's page cache: a warm token takes
				// its pages back from the cache and reads nothing.
				t.Run("host-paged-cached", func(t *testing.T) {
					pc := NewPageCache(sched.Auto())
					defer pc.Close()
					// A CPU device of its own: the held instance's frames
					// on cd retain every page, and this arm must page.
					o := []Option{WithPageBudget(sched.Bytes(3 * m.PageSize())), WithPageCache(pc)}
					h0 := pc.Stats().Counts.Hits
					decodeAllocs(t, m, nil, o...)
					if h := pc.Stats().Counts.Hits - h0; h < int64(m.Cfg.NLayer) {
						t.Fatalf("%d page(s) came from the cache: the arm did not page through it", h)
					}
				})
				t.Run("host-keep-free", func(t *testing.T) {
					w := sched.NewMemWatch()
					defer w.Close()
					var reads atomic.Int64
					read := func() (uint64, uint64) { reads.Add(1); return w.Read() }
					o := append(append([]Option(nil), instOpts2...), WithKeepFree(sched.Percent(0.001)), withHostFree(read),
						WithKeepFreeEvery(time.Millisecond))
					r0 := reads.Load()
					decodeAllocs(t, m, nil, o...)
					if n := reads.Load() - r0; n < 8 {
						t.Fatalf("the host's watch read %d times while the tokens ran", n)
					}
				})
				// The same, the floor kept with a second instance's: the
				// plan reads both and divides between them.
				t.Run("host-keep-free-shared", func(t *testing.T) {
					w := sched.NewMemWatch()
					defer w.Close()
					var reads atomic.Int64
					read := func() (uint64, uint64) { reads.Add(1); return w.Read() }
					o := append(append([]Option(nil), instOpts2...), WithKeepFree(sched.Percent(0.001)), withHostFree(read),
						WithKeepFreeEvery(time.Millisecond), WithPageFloor(NewPageFloor()))
					other := testInstance(t, m, 8, o...)
					defer other.Close()
					r0 := reads.Load()
					decodeAllocs(t, m, nil, o...)
					if n := reads.Load() - r0; n < 8 {
						t.Fatalf("the host's watches read %d times while the tokens ran", n)
					}
				})
				for _, spec := range specs {
					t.Run(spec+"/keep-free", func(t *testing.T) {
						g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec),
							gpu.WithKeepFree(gpu.KeepFree{Every: sched.Percent(0.001)}), gpu.WithKeepFreeEvery(time.Millisecond)}, testTierOpts(t)...)...)
						if err != nil || g == nil {
							noDevice(t, spec, err)
						}
						defer g.Close()
						// A device sharing the host's memory has no card watch:
						// its floor is the host's, kept by the host's watch.
						unified := false
						for _, b := range g.Budgets() {
							unified = unified || b.Host
						}
						opts := instOpts2
						var reads atomic.Int64
						if unified {
							w := sched.NewMemWatch()
							defer w.Close()
							read := func() (uint64, uint64) { reads.Add(1); return w.Read() }
							opts = append(append([]Option(nil), instOpts2...), WithKeepFree(sched.Percent(0.001)), withHostFree(read),
								WithKeepFreeEvery(time.Millisecond))
						}
						r0, h0 := g.Stats().KeepFreeReads, reads.Load()
						decodeAllocs(t, m, g, opts...)
						n, h := g.Stats().KeepFreeReads-r0, reads.Load()-h0
						switch {
						case unified && (n != 0 || h < 8):
							t.Fatalf("%s shares the host's memory: the card's watch read %d times and the host's %d while the tokens ran, want 0 and the host's", spec, n, h)
						case !unified && n < 8:
							t.Fatalf("the card's watch read %d times while the tokens ran", n)
						}
					})
				}
			}
			for _, spec := range specs {
				t.Run(spec, func(t *testing.T) {
					g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec)}, testTierOpts(t)...)...)
					if err != nil || g == nil {
						noDevice(t, spec, err)
					}
					defer g.Close()
					t.Logf("%s is %s", spec, g.Name())
					t.Run("decode", func(t *testing.T) { decodeAllocs(t, m, g, instOpts2...) })
					t.Run("step", func(t *testing.T) { stepAllocs(t, m, g, stepAll, instOpts2...) })
					t.Run("step-one-head", func(t *testing.T) { stepAllocs(t, m, g, stepOneHead, instOpts2...) })
					t.Run("step-chunk", func(t *testing.T) { stepAllocs(t, m, g, stepChunk, instOpts2...) })
					t.Run("step-solo", func(t *testing.T) { stepAllocs(t, m, g, stepSolo, instOpts2...) })
					t.Run("step-draw", func(t *testing.T) { stepAllocs(t, m, g, stepDraw, instOpts2...) })
					t.Run("turns", func(t *testing.T) { turnAllocs(t, m, g, spec, instOpts2...) })
				})
				// The mixture's experts streamed into one page space of the
				// card (TestCardPagesShareOneSpace), smaller than two blocks'
				// selections, so a warm token's misses take other blocks'
				// pages: the lookups and the fills allocate nothing either.
				if slices.Contains(oneSpaceModels(), name) {
					t.Run(spec+"/one-expert-space", func(t *testing.T) {
						k := m.Cfg.NExpertUsed
						gs, err := openGPU(t, append(append([]gpu.Option{gpu.WithDevices(spec)}, testTierOpts(t)...), streamedSpace(2*k-1)...)...)
						if err != nil || gs == nil {
							noDevice(t, spec, err)
						}
						defer gs.Close()
						decodeAllocs(t, m, gs, append(append([]Option(nil), instOpts2...), WithSplitSelection(false))...)
						checkOneSpace(t, gs.Stats(), k, false)
					})
					// The same fill in four groups: every group past the
					// first is read on one of the card's readers, so a warm
					// token starts no goroutine of its own, and the readers
					// end with the card.
					t.Run(spec+"/one-expert-space-groups", func(t *testing.T) {
						k := m.Cfg.NExpertUsed
						g0 := runtime.NumGoroutine()
						o := append(append([]gpu.Option{gpu.WithDevices(spec)}, testTierOpts(t)...), streamedSpace(2*k-1)...)
						gs, err := openGPU(t, append(o, gpu.WithConfig(func(c *gpu.Config) { c.StreamGroups = 4 }))...)
						if err != nil || gs == nil {
							noDevice(t, spec, err)
						}
						closed := false
						defer func() {
							if !closed {
								gs.Close()
							}
						}()
						decodeAllocs(t, m, gs, append(append([]Option(nil), instOpts2...), WithSplitSelection(false))...)
						st := gs.Stats()
						checkOneSpace(t, st, k, false)
						if st.StreamOverlaps == 0 {
							t.Fatal("no group was read on a reader: the fill never ran in groups")
						}
						gs.Close()
						closed = true
						deadline := time.Now().Add(5 * time.Second)
						for runtime.NumGoroutine() > g0+2 && time.Now().Before(deadline) {
							time.Sleep(10 * time.Millisecond)
						}
						if n := runtime.NumGoroutine(); n > g0+2 {
							t.Fatalf("goroutines %d -> %d after the card closed: its readers did not end", g0, n)
						}
					})
					// The same space with each warm token's selection split
					// where its pages are (TestSplitSelectionRunsWhereItsPagesAre):
					// the misses run on the CPU device, which allocates
					// nothing either.
					t.Run(spec+"/split-selection", func(t *testing.T) {
						k := m.Cfg.NExpertUsed
						gs, err := openGPU(t, append(append([]gpu.Option{gpu.WithDevices(spec), hostMisses()}, testTierOpts(t)...), streamedSpace(splitSlots(m))...)...)
						if err != nil || gs == nil {
							noDevice(t, spec, err)
						}
						defer gs.Close()
						decodeAllocs(t, m, gs, instOpts2...)
						st := gs.Stats()
						t.Logf("%d split steps, %d experts on the card, %d on the host, %d fills", st.SplitSteps, st.SplitHits, st.SplitMisses, st.SplitFills)
						if st.SplitSteps == 0 || st.SplitHits == 0 || st.SplitMisses == 0 || st.SplitHits+st.SplitMisses != k*st.SplitSteps {
							t.Fatalf("%d split steps of %d experts on the card and %d on the host: the warm tokens did not split", st.SplitSteps, st.SplitHits, st.SplitMisses)
						}
					})
					// The same space, the split on and the cost sending every
					// miss to the card (TestMissesFollowTheMeasuredCost): the
					// choice allocates nothing either.
					t.Run(spec+"/misses-uploaded-by-cost", func(t *testing.T) {
						gs, err := openGPU(t, append(append([]gpu.Option{gpu.WithDevices(spec), uploadMisses()}, testTierOpts(t)...), streamedSpace(splitSlots(m))...)...)
						if err != nil || gs == nil {
							noDevice(t, spec, err)
						}
						defer gs.Close()
						decodeAllocs(t, m, gs, instOpts2...)
						st := gs.Stats()
						t.Logf("%d steps uploaded by cost, %d run on the host", st.MissUploads[0], st.MissHosted[0])
						if st.MissUploads[0] == 0 || st.MissHosted[0] != 0 || st.SplitMisses != 0 {
							t.Fatalf("%d decode steps uploaded, %d experts run on the host: the cost did not send the misses to the card", st.MissUploads[0], st.SplitMisses)
						}
					})
				}
				// The head streamed (head=DEV~) on a card with room: a page no
				// page-in wants, so a warm token pages nothing and allocates
				// nothing. A card of its own: a head another arm placed there
				// resident would be adopted.
				t.Run(spec+"/decode-streamed-head", func(t *testing.T) {
					gs, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec)}, testTierOpts(t)...)...)
					if err != nil || gs == nil {
						noDevice(t, spec, err)
					}
					defer gs.Close()
					io := append(append([]Option(nil), instOpts2...),
						WithPlacement(Placement{Rest: &Place{On: spec}, Head: &Place{On: spec, Stream: true}}))
					decodeAllocs(t, m, gs, io...)
					n := gs.Stats().HeadsStreamed
					if !m.Cfg.TiedEmbd && n == 0 {
						t.Fatalf("an untied head placed streamed on %s was not a page: this arm measured a resident head", spec)
					}
					t.Logf("%d streamed projection(s) placed", n)
				})
				// Every block served whole by the composer, and the head
				// on a tier of its own, with the prompt's
				// row forms placed beside them (ComposedPrompt): its warm token
				// allocates nothing either. Without the captured graph too,
				// where every token runs the served code (a replayed
				// recording runs none of it).
				if slices.Contains(composedAllocModels(), name) {
					for _, noGraph := range []bool{false, true} {
						parts := []nn.Parts{nn.ComposedEmbed, nn.ComposedTable, nn.ComposedBlock, nn.ComposedHead, nn.ComposedSample}
						t.Run(fmt.Sprintf("%s/composed step/no graph %v", spec, noGraph), func(t *testing.T) {
							opts := []gpu.Option{gpu.WithDevices(spec),
								gpu.WithConfig(func(c *gpu.Config) {
									c.NoGraph, c.PromptRows = noGraph, 64
								})}
							gc, err := openGPU(t, append(opts, testTierOpts(t)...)...)
							if err != nil || gc == nil {
								noDevice(t, spec, err)
							}
							defer gc.Close()
							decodeAllocs(t, m, gc, instOpts2...)
							greedyAllocs(t, m, gc, instOpts2...)
							sampledAllocs(t, m, gc, instOpts2...)
							for _, k := range parts {
								if n, _ := gc.Stats().ServedPart(k); n == 0 {
									t.Fatalf("composed part %#x never ran: this arm measured the tier's own", uint8(k))
								}
							}
						})
					}
				}
			}
		})
	}
}

// composedAllocModels are the models whose composed step the gate measures:
// a dense model, a latent attention model whose every block the front end
// states (JITLLM_ALLOC_MODELS names it), and a mixture: a sigmoid router with a
// selection bias beside a shared expert; and the attention features read at
// a row's position (mistral3's temperature, Llama 4's on its unrotated
// layers beside its input-weighted experts) and dbrx's clamped q, k and v.
func composedAllocModels() []string {
	return []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "synth-deepseek-dense", "synth-glm4moe.gguf",
		"qwen35/Qwen3.5-0.8B-Q4_K_M.gguf", "synth-mistral3.gguf", "synth-llama4-q8.gguf", "synth-dbrx.gguf"}
}

// TestLongDecodeDoesNotAllocate is TestDecodeDoesNotAllocate's host arm past
// four KV pages of context, which that gate's window -- under one page, by
// design -- never reaches. The attention's page walk once collected a window's
// spans into a four-span array, so every head of every token allocated past
// 1024 positions: a picture's prompt alone (Phi-4-reasoning-vision's 2003)
// was enough, and every gate decoded short.
func TestLongDecodeDoesNotAllocate(t *testing.T) {
	m, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	// Past four pages, and short of the next page boundary over the window so
	// no page is committed inside it.
	const ctx, warm, n = 5*kvPageTarget + 16, 16, 64
	s := testInstance(t, m, ctx+warm+n+8)
	defer s.Close()
	ids := make([]int32, ctx)
	for i := range ids {
		ids[i] = int32(5 + i%500)
	}
	if _, err := s.Prefill(ids); err != nil {
		t.Fatal(err)
	}
	for i := range warm {
		if _, err := s.Forward(int32(7 + i)); err != nil {
			t.Fatal(err)
		}
	}
	if pg := s.kv.layers[0].p; s.pos/pg < 5 {
		t.Fatalf("the window starts at position %d of %d-position pages: under five pages, which is not "+
			"what this gate is for", s.pos, pg)
	}
	r0 := m.Container.Reads()
	w := countAllocs(func() {
		for i := range n {
			if _, err := s.Forward(int32(3 + i)); err != nil {
				t.Fatal(err)
			}
		}
	})
	allocVerdict(t, fmt.Sprintf("host, positions %d..%d", s.pos-n, s.pos), w, n, m.Container.Reads()-r0, 0)
}

// stepMode is which shape of step stepAllocs runs: the shapes the server's
// step loop makes (server/batch.go).
type stepMode int

const (
	stepAll     stepMode = iota // every session decodes and wants logits
	stepOneHead                 // only the first wants logits: the one-row head
	stepChunk                   // the third feeds a prompt chunk, no logits, beside two decoding
	stepSolo                    // one run alone, which StepRuns takes through Forward
	stepDraw                    // every session decodes and draws its token by its own sampler on the card
)

// stepAllocs is decodeAllocs for StepRuns: three sessions on g, every block
// and the head on the device so the runs go as rows of one ragged step, in
// the shape mode names.
func stepAllocs(t *testing.T, m *model.Model, g *gpu.GPU, mode stepMode, io ...Option) {
	prompts := []string{"The capital of France is", "Water boils at a temperature of",
		"The clerk counted barrels of salt on the upper floor, and"}
	// As decodeAllocs: the window sits inside one 128-position grain, past the
	// warm-up that crosses the first, and short of 256. A chunk run moves two
	// positions a step, so that arm takes half the steps.
	warm, n, chunk := 128, 64, 1
	if mode == stepChunk {
		warm, n, chunk = 64, 32, 2
	}
	var runs []Run
	toks := make([][]int32, len(prompts))
	for i, pr := range prompts {
		ids := m.Vocab.Encode(pr, true)
		st := testInstance(t, m, len(ids)+chunk*(warm+n)+8, io...)
		defer st.Close()
		if err := st.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		if st.GPULayers() != m.Cfg.NLayer || !st.HeadOnDevice() {
			t.Skipf("CARD TOO SMALL: %d of %d blocks, head %v -- a joint step needs them all, this arm "+
				"proved nothing", st.GPULayers(), m.Cfg.NLayer, st.HeadOnDevice())
		}
		if _, err := st.Prefill(ids); err != nil {
			t.Fatal(err)
		}
		k, logits := 1, true
		switch {
		case mode == stepOneHead:
			logits = i == 0
		case mode == stepChunk && i == 2:
			k, logits = chunk, false
		}
		toks[i] = make([]int32, k)
		r := Run{Instance: st, Tokens: toks[i], Logits: logits}
		if mode == stepDraw {
			r.Draw = &Sampler{Temp: 0.8, TopK: 40, TopP: 0.95, RepeatPen: 1.1, Seed: int64(1 + i)}
			if i == 1 {
				// No top-k: the whole row's walk (nn.RowDraw). A synthetic
				// model's row is flat enough that top-p's survivors pass the
				// candidates and every step hands the row back; a low
				// temperature under min-p's floor keeps them among the
				// candidates (synth-hf-inkling2's row still passed them at 0.8).
				r.Draw.TopK, r.Draw.MinP, r.Draw.Temp = 0, 0.5, 0.05
			}
			r.Draw.Prime(ids)
		}
		runs = append(runs, r)
	}
	if mode == stepSolo {
		runs = runs[:1]
	}
	step := func(at int) {
		for i, tk := range toks {
			for j := range tk {
				tk[j] = int32(3 + (at+i+j)%64)
			}
		}
		if _, err := StepRuns(runs); err != nil {
			t.Fatal(err)
		}
	}
	for k := range warm {
		step(k)
	}
	// The placement is checked again after the warm-up: an instance whose
	// history outgrew what the card had left hands its blocks home
	// (SetRelocate), which is the answer a too-small card gives, not a
	// failure of the step -- but it is said, with what moved.
	if mode != stepSolo {
		for k, r := range runs {
			if err := r.Instance.StepRefusal(); err != nil && r.Instance.Relocations() > 0 {
				t.Skipf("CARD TOO SMALL after the warm-up: run %d moved %d block(s) home (%v), so the "+
					"step cannot be joint -- this arm proved nothing", k, r.Instance.Relocations(), err)
			}
		}
	}
	if err := prefaultExperts(instancesOf(runs)...); err != nil {
		t.Fatal(err)
	}
	c0, d0 := g.Stats(), g.DevStats()
	r0 := m.Container.Reads()
	var drew, back int64
	for _, r := range runs {
		drew -= r.Instance.SampledOnDevice
		back -= r.Instance.SampledBack
	}
	w := countAllocs(func() {
		for k := range n {
			step(warm + k)
		}
	})
	for _, r := range runs {
		drew += r.Instance.SampledOnDevice
		back += r.Instance.SampledBack
	}
	if mode == stepDraw && (drew+back != int64(n*len(runs)) || back >= int64(n)) {
		t.Fatalf("the card drew %d of the window's %d rows' tokens and handed %d back: the arm did not run the draws it names",
			drew, n*len(runs), back)
	}
	c1 := g.Stats()
	rows := 0
	for _, r := range runs {
		rows += len(r.Tokens)
	}
	want := n * rows
	if mode == stepSolo {
		want = 0 // one run is no step across sessions
	}
	// Each device counts the rows it ran, so on a tier over several devices
	// every device holding blocks counts the whole step and the rest none.
	//
	// The head's device counts it too: a card with no room for the
	// projection beside the blocks leaves it to another device (PrepHead),
	// where it is the step's own submission (gpu.GPU.LayersRows).
	d1, placed, hd := g.DevStats(), g.Placed(), g.HeadDevice()
	for i := range d1 {
		w := want
		if (i >= len(placed) || placed[i] == 0) && i != hd {
			w = 0
		}
		if got := d1[i].SessionRows - d0[i].SessionRows; got != w {
			why := make([]string, len(runs))
			for k, r := range runs {
				why[k] = fmt.Sprint(r.Instance.StepRefusal())
				if k > 0 && r.Instance.ldCand != runs[0].Instance.ldCand {
					why[k] += " (another device candidate than run 0's)"
				}
			}
			t.Fatalf("device %d (%d blocks) stepped %d row(s) across sessions, want %d: the arm did not run "+
				"the step it names; each run's refusal: %v", i, placed[i], got, w, why)
		}
	}
	if one := c1.RagHeadOne - c0.RagHeadOne; mode == stepOneHead && one != n {
		t.Fatalf("%d of %d steps took the one-row head, want %d", one, n, n)
	}
	allocVerdict(t, fmt.Sprintf("%d run(s) of %d row(s) a step", len(runs), rows), w, n,
		m.Container.Reads()-r0, g.Stats().Captures-c0.Captures)
}

// decodeAllocs decodes warm tokens on a fresh instance -- on g when it is not
// nil -- and fails on any heap allocation a token makes. It returns what the
// host ran in the window, for an arm's selection check.
// greedyAllocs is decodeAllocs's window decoded by ForwardGreedy, the token
// selected on the device: a warm one allocates nothing.
func greedyAllocs(t *testing.T, m *model.Model, g *gpu.GPU, io ...Option) {
	const warm, n = 160, 64
	s := testInstance(t, m, warm+n+8, io...)
	defer s.Close()
	if err := s.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	tok := int32(5)
	for range warm {
		got, err := s.ForwardGreedy(tok)
		if err != nil {
			t.Fatal(err)
		}
		tok = got
	}
	c0, r0 := g.Stats(), m.Container.Reads()
	w := countAllocs(func() {
		for range n {
			got, err := s.ForwardGreedy(tok)
			if err != nil {
				t.Fatal(err)
			}
			tok = got
		}
	})
	allocVerdict(t, "greedy decode", w, n, m.Container.Reads()-r0, g.Stats().Captures-c0.Captures)
}

// sampledAllocs is greedyAllocs for a sampled decode, top-k and the repeat
// penalty over a history that grows every token, on a tier whose composer
// serves the token: the composer's one form selects every one of the
// window's candidate sets.
func sampledAllocs(t *testing.T, m *model.Model, g *gpu.GPU, io ...Option) {
	const warm, n = 160, 64
	s := testInstance(t, m, warm+n+8, append(append([]Option(nil), io...), WithDeviceSample(DeviceSampleOn))...)
	defer s.Close()
	if err := s.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	smp := &Sampler{Temp: 1.3, TopK: 40, TopP: 0.9, MinP: 0.01, RepeatPen: 1.3, RepeatLastN: 32, Seed: 4242}
	tok := int32(5)
	step := func() {
		got, err := s.ForwardSample(tok, smp)
		if err != nil {
			t.Fatal(err)
		}
		smp.Observe(got)
		tok = got
	}
	for range warm {
		step()
	}
	c0, r0, d0 := g.Stats(), m.Container.Reads(), s.SampledOnDevice
	w := countAllocs(func() {
		for range n {
			step()
		}
	})
	c1 := g.Stats()
	if d := s.SampledOnDevice - d0; d != n {
		t.Fatalf("the device selected %d of the window's %d candidate sets", d, n)
	}
	if k := composedSamples(c1) - composedSamples(c0); k != n {
		t.Fatalf("the composer selected %d of the window's %d candidate sets (%s)", k, n, declinesOf(c1))
	}
	allocVerdict(t, "sampled decode", w, n, m.Container.Reads()-r0, c1.Captures-c0.Captures)
}

func decodeAllocs(t *testing.T, m *model.Model, g *gpu.GPU, io ...Option) decodeWindow {
	// The window is positions warm..warm+n-1, inside one of the device's
	// 128-position score grains (tier's scoreGrain): crossing one re-captures
	// the launch graph, which allocates its wrappers once per 128 positions
	// rather than per token. The warm-up crosses the first. It also stops
	// short of position 256, where the host's KV cache commits its next page:
	// growth, paid once per page of context, not per token.
	const warm, n = 160, 64
	s := testInstance(t, m, warm+n+8, io...)
	defer s.Close()
	if g != nil {
		if err := s.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		// The selection check: a device arm with nothing placed measured
		// the host twice.
		if s.GPULayers() == 0 {
			t.Skipf("no block placed on the device -- this arm proved nothing")
		}
	}
	placed := s.GPULayers()
	// The warm-up settles the tuners, the kernel caches and the pages, whose
	// one-off allocations are not a token's.
	for i := range warm {
		if _, err := s.Forward(int32(5 + i)); err != nil {
			t.Fatal(err)
		}
	}
	// Every routed expert resident, which a long decode reaches by itself: a
	// cold expert page is a read, and its read goroutine is an allocation
	// per page-in rather than per token.
	if err := prefaultExperts(s); err != nil {
		t.Fatal(err)
	}
	var c0 gpu.Stats
	if g != nil {
		c0 = g.Stats()
	}
	r0 := m.Container.Reads()
	_, a0 := cpudev.PoolOf(s.Devices()).NUMA()
	w := countAllocs(func() {
		for i := range n {
			if _, err := s.Forward(int32(3 + i%64)); err != nil {
				t.Fatal(err)
			}
		}
	})
	captures := 0
	if g != nil {
		captures = g.Stats().Captures - c0.Captures
	}
	_, a1 := cpudev.PoolOf(s.Devices()).NUMA()
	if g != nil && s.GPULayers() < placed {
		t.Fatalf("%d of the %d blocks placed on the device are still there after the window (%s): this arm measured the host", s.GPULayers(), placed, declinesOf(g.Stats()))
	}
	// Every block the CPU holds ran on the composer, the card's on the card.
	if want := (warm + n) * (m.Cfg.NLayer - placed); want > 0 {
		if served, _ := s.Account(nn.CPU).Steps.Of(nn.ComposedBlock); served != want {
			t.Fatalf("the composed CPU served %d of %d block steps (%v): this arm measured main's decode", served, want, s.Account(nn.CPU).FormErr)
		}
	}
	dw := decodeWindow{affine: a1 - a0}
	allocVerdict(t, fmt.Sprintf("%d of %d blocks placed, %d region(s) node-affine",
		s.GPULayers(), m.Cfg.NLayer, dw.affine), w, n, m.Container.Reads()-r0, captures)
	return dw
}

// decodeWindow is what the CPU device ran over decodeAllocs' window: regions
// dispatched node-affine (cpu.Pool.NUMA).
type decodeWindow struct{ affine int64 }

// allocVerdict reports a window of n tokens or steps and fails it: on an
// allocation by the engine, on a window the profile cannot account for, and
// on a window that was not the steady state it claims to be -- one that read
// a page or recorded the launch sequence again.
func allocVerdict(t *testing.T, what string, w windowAllocs, n int, reads int64, captures int) {
	t.Helper()
	// The failure below is on engine plus unattributed, so the line reports
	// both: a run that fails must show the count that failed it.
	t.Logf("%s: %d engine allocation(s) over %d, %d unattributed (tiny, no stack); %d in the runtime's "+
		"per-P caches (sync.Pool, sudogs, timers); %d page read(s)", what, w.engine, n,
		max(w.unattributed, 0), w.caches, reads)
	if captures != 0 {
		t.Fatalf("the window recorded the launch sequence %d time(s): it measured a re-capture, not a "+
			"replayed token; its %d engine allocation(s):\n%s", captures, w.engine, w.where)
	}
	if reads != 0 {
		t.Fatalf("the window read %d page(s): this measured page-ins, not a resident model's decode", reads)
	}
	if w.engine != 0 || w.unattributed > 0 {
		// The profile cannot see a tiny allocation (under 16 bytes, no
		// pointers) that lands in a block the allocator already has open, so
		// those count as unattributed; the stacks below still show the first
		// of each block.
		t.Fatalf("a warm decode allocates: %d object(s) over %d, of which\n%s"+
			"and %d the profile did not show (tiny allocations past the first in each 16-byte block)",
			w.engine+max(w.unattributed, 0), n, w.where, max(w.unattributed, 0))
	}
}

// prefaultExperts makes every routed expert page of a mixture resident in
// every frames the instances page through, as a decode does over enough
// tokens. Nothing on a dense model.
func prefaultExperts(ss ...*Instance) error {
	seen := map[*jlm.Frames]bool{}
	for _, s := range ss {
		m := s.m
		all := make([]int32, m.Cfg.NExpert)
		for i := range all {
			all[i] = int32(i)
		}
		for _, fr := range framesOfInstance(s) {
			if seen[fr] {
				continue
			}
			seen[fr] = true
			var h model.ExpertHold
			for li := range m.Cfg.NLayer {
				if !m.Cfg.MoEAt(li) {
					continue
				}
				var l model.Layer
				m.Layers[li].CloneTo(&l)
				err := m.EnsureExperts(fr, li, all, &h, &l)
				h.Release()
				if err != nil {
					return err
				}
			}
		}
	}
	return nil
}

// windowAllocs is what countAllocs found.
type windowAllocs struct {
	// engine is every allocation not below a cache of the runtime's or of
	// goffi's, and where the stacks that made them.
	engine int64
	where  string
	// caches is the allocations below a per-P cache of the runtime's -- a
	// sync.Pool, the sudog cache, a P's timer heap: refills after a
	// collection, or a P's first use of one, which a decode that allocates
	// nothing never triggers again -- and the runtime starting an OS thread
	// (runtime.allocm: an M, its g0 and profiling stacks), which a woken P
	// does when no idle thread is parked. That last read seven allocations
	// over a host decode and failed the gate on stacks with no
	// engine frame in them. countAllocs collects before the window,
	// so some are always here.
	caches int64
	// unattributed is what MemStats counted beyond the profile. Above zero
	// it is tiny allocations: under 16 bytes and pointer-free, they share a
	// block, and only the first in each block is profiled -- engine
	// allocations, since no runtime cache allocates that small. Below zero is
	// the profile seeing other goroutines in the moment between its snapshot
	// and the window's first count, which is harmless: those stacks are
	// classified with the rest.
	unattributed int64
}

// countAllocs runs f and splits the heap allocations it made by who made
// them, from an allocation profile at rate 1 taken around it.
//
// The split is the point. A process allocates in its runtime's per-P caches at
// random -- a sync.Pool (goffi's call frames, under every device call), the
// sudogs a parking pool worker takes, a P's timer heap -- each refilled or
// grown the first time a P needs it after a collection, and a gate that
// counted those failed one run in a few for the runtime's reasons. The
// engine's own allocations are exact either way.
func countAllocs(f func()) windowAllocs {
	was := runtime.MemProfileRate
	runtime.MemProfileRate = 1
	defer func() { runtime.MemProfileRate = was }()
	resample()
	before := memRecords()
	var a, b runtime.MemStats
	runtime.ReadMemStats(&a)
	f()
	runtime.ReadMemStats(&b)
	after := memRecords()

	var w windowAllocs
	seen := int64(0)
	for k, n := range after {
		n -= before[k]
		if n <= 0 {
			continue
		}
		frames := runtime.CallersFrames(k[:])
		cache, ours := false, false
		var top []string
		for {
			fr, more := frames.Next()
			switch {
			case strings.HasPrefix(fr.Function, "sync.(*Pool)."),
				strings.HasPrefix(fr.Function, "sync.(*poolChain)."),
				fr.Function == "runtime.acquireSudog",
				fr.Function == "runtime.(*timers).addHeap",
				fr.Function == "runtime.allocm",
				// A type assertion's per-site cache, which the runtime
				// grows on about one in a thousand of the site's misses, at
				// random: a window cannot count it the same way twice.
				fr.Function == "runtime.buildTypeAssertCache":
				cache = true
			case strings.HasSuffix(fr.Function, ".memRecords"):
				ours = true
			}
			if len(top) < 12 {
				top = append(top, fr.Function)
			}
			if !more {
				break
			}
		}
		if ours {
			continue
		}
		seen += n
		if cache {
			w.caches += n
			continue
		}
		w.engine += n
		w.where += fmt.Sprintf("  %d at %s\n", n, strings.Join(top, " <- "))
	}
	w.unattributed = int64(b.Mallocs-a.Mallocs) - seen
	return w
}

// resample makes every P take up a new MemProfileRate. Each P samples its
// next allocation after a byte count drawn at the old rate -- half a megabyte
// on average at the default -- so until a P has allocated past it, its
// allocations go unprofiled, and the window would read as unattributed. More
// goroutines than Ps, each allocating megabytes at once, take every P past
// its count.
func resample() {
	var wg sync.WaitGroup
	for range 8 * runtime.GOMAXPROCS(0) {
		wg.Go(func() {
			for range 8 {
				runtime.KeepAlive(make([]byte, 1<<20))
				runtime.Gosched()
			}
		})
	}
	wg.Wait()
}

// memRecords is the allocation profile by stack, complete up to the call: the
// profile can be two collections behind, so it collects three times first.
func memRecords() map[[32]uintptr]int64 {
	for range 3 {
		runtime.GC()
	}
	var rs []runtime.MemProfileRecord
	n, _ := runtime.MemProfile(nil, true)
	for {
		rs = make([]runtime.MemProfileRecord, n+64)
		var ok bool
		if n, ok = runtime.MemProfile(rs, true); ok {
			break
		}
	}
	m := make(map[[32]uintptr]int64, n)
	for _, r := range rs[:n] {
		m[r.Stack0] += r.AllocObjects
	}
	return m
}

// TestOffCardDecodeDoesNotAllocate is TestDecodeDoesNotAllocate's device arms
// on mixture blocks whose experts run off the card: on the host (hybrid), and
// sent to the card every token. A warm token of either makes no engine heap
// allocation, and each arm counts its path having run inside the window.
func TestOffCardDecodeDoesNotAllocate(t *testing.T) {
	for _, name := range []string{"synth-kimik3.gguf", "kimik3/Kimi-K3-0.40B.Q8_0.gguf"} {
		t.Run(name, func(t *testing.T) {
			for _, where := range []string{"card"} {
				// An F32 bank has no sheet layout to send (only hybrid needs none).
				if where == "card" && strings.HasPrefix(name, "synth") {
					continue
				}
				t.Run(where, func(t *testing.T) {
					instOpts := []Option{WithExperts(where)}
					m, err := model.Open(jlmOf(t, testmodels.Path(name)))
					if err != nil {
						t.Fatal(err)
					}
					defer m.Close()
					g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices("gpu:0")}, testTierOpts(t)...)...)
					if err != nil || g == nil {
						noDevice(t, "gpu:0", err)
					}
					defer g.Close()
					t.Run("decode", func(t *testing.T) { decodeAllocs(t, m, g, instOpts...) })
					if where == "host" {
						t.Run("step", func(t *testing.T) { stepAllocs(t, m, g, stepAll, instOpts...) })
					}
					// The selection check, on a state of its own: the windows'
					// states are gone and their counts with them.
					st := testInstance(t, m, 8, instOpts...)
					defer st.Close()
					st.SetDeviceLayers(g, m.Cfg.NLayer)
					s0 := g.Stats()
					for _, id := range []int32{5, 6} {
						if _, err := st.Forward(id); err != nil {
							t.Fatal(err)
						}
					}
					s1 := g.Stats()
					if s1.StreamFills == s0.StreamFills {
						t.Fatalf("experts %s: no fills -- the path under test never ran", where)
					}
				})
			}
		})
	}
}

// TestStepAllocsUnderABudget is TestDecodeDoesNotAllocate's step arm on a card
// held to budgets the step barely fits, which the full suite reaches only when
// another process happens to hold the card's memory. On the 4 GB laptop card
// over Vulkan, synth-gemma4-moe at 112 MiB places every block but leaves the
// head to another device, which refused the joint step; at 128 MiB the
// step's batched width does not fit beside the blocks, and every step built,
// refused and dropped it -- compiling its kernels again each time. A budget
// is bytes on a particular device, so on another card an arm may land
// elsewhere: CARD TOO SMALL, or a placement with room to spare.
func TestStepAllocsUnderABudget(t *testing.T) {
	m, err := model.Open(jlmOf(t, testmodels.Path("synth-gemma4-moe.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	spec := testdevices.One("vulkan")
	for _, mib := range []uint64{112, 128} {
		t.Run(fmt.Sprint(mib, "MiB"), func(t *testing.T) {
			g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), gpu.WithBudget(sched.Bytes(mib << 20))},
				testTierOpts(t)...)...)
			if err != nil || g == nil {
				noDevice(t, spec, err)
			}
			defer g.Close()
			stepAllocs(t, m, g, stepAll)
		})
	}
}

// TestPagedDecodeDoesNotAllocate is TestDecodeDoesNotAllocate's host arm on a
// model that does not fit: a page budget of a third of its blocks, so every
// warm token evicts and re-reads pages. Paging is the design, not a mode, and
// a paged token is held to the same zero as a resident one; the window must
// have read pages, or it measured a resident decode.
func TestPagedDecodeDoesNotAllocate(t *testing.T) {
	for _, name := range []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "Qwen3-0.6B-Q8_0.gguf"} {
		t.Run(name, func(t *testing.T) {
			src := jlmOf(t, testmodels.Path(name))
			probe, err := model.Open(src)
			if err != nil {
				t.Fatal(err)
			}
			page, nb := probe.PageSize(), uint64(probe.Cfg.NLayer)
			probe.Close()
			// No page cache: every warm token re-reads from the file. The
			// cached arm is TestDecodeDoesNotAllocate's host-paged-cached.
			pc := NewPageCache(sched.Bytes(0))
			defer pc.Close()
			instOpts := []Option{WithPageBudget(sched.Bytes(page * max(nb/3, 2))), WithPageCache(pc)}
			m, err := model.Open(src)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			const warm, n = 32, 32
			s := testInstance(t, m, warm+n+8, instOpts...)
			defer s.Close()
			for i := range warm {
				if _, err := s.Forward(int32(5 + i)); err != nil {
					t.Fatal(err)
				}
			}
			r0 := m.Container.Reads()
			w := countAllocs(func() {
				for i := range n {
					if _, err := s.Forward(int32(3 + i)); err != nil {
						t.Fatal(err)
					}
				}
			})
			reads := m.Container.Reads() - r0
			if reads == 0 {
				t.Fatal("the window read no page: the budget held the model, and this arm measured a resident decode")
			}
			// The reads are the point of this window, so allocVerdict is not
			// handed them: it refuses a window that read.
			allocVerdict(t, fmt.Sprintf("paged at %d of %d blocks, %d page read(s)", max(nb/3, 2), nb, reads), w, n, 0, 0)
		})
	}
}
