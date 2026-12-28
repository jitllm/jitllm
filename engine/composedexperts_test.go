package engine

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/nn"
)

// pagedExpertModels are the mixtures whose banks the composed block serves
// from pages on a card (TestComposedExpertPagesServe): the router families'
// fixtures with their matrices in Q8_0 and the checkpoints one card of 16 GiB
// runs. Their float banks stream too, a sheet at a time from the expert
// pages, in TestComposedBlocksServe's stream arms.
func pagedExpertModels() []string {
	return []string{"Qwen3-MOE-4x0.6B-Q4_K_M.gguf", "olmoe-1b-7b-0924-instruct-Q4_K_M.gguf",
		"synth-glm4moe-hf" + q8Suffix, "synth-qwen2moe-hf" + q8Suffix, "synth-ernie45moe-hf" + q8Suffix,
		"synth-hunyuanmoe-hf" + q8Suffix, "synth-dots1-hf" + q8Suffix, "synth-deepseek" + q8Suffix,
		"synth-deepseek-lite" + q8Suffix, "synth-gptoss.gguf", "synth-llama4-q8.gguf"}
}

// TestComposedExpertPagesServe serves each mixture's blocks composed with its
// routed banks in pages on the card (gpu.Config.StreamExperts): every token's
// selection read back, its experts sent to the block's pages from the host's
// pager, and the composed form reading each through the step's page table. A
// compact bank of the selection, re-read every token, and an expert cache
// holding a quarter of the experts, evicting the least recently used, under
// the host pager's budget of one page too (every expert evicted and brought
// back, out of the process's page cache and, with none, from the file,
// pageArms): each must give the whole banks' composed logits, every block
// served and none declined, the fills, the cache's misses, the page cache's
// hits and the bytes read from the file counted. With a page read from the wrong expert, or
// an eviction not re-read, it must not. Those arms send every miss; the cache
// once more with the split on and the measured cost choosing (the default)
// runs some on the host, each step filled or split, in the card's band; and
// with the host priced the cheaper, the steps that miss split, their
// card's banks launched ahead of the host's share, in the band too. A
// block the cache holds every pick of runs on the card alone (cardhits.go),
// reading no selection back and filling nothing (Stats.CardBlocks), its
// step's blocks replayed in a recording where one holds them; a step there
// that missed runs its blocks from the missed one again (Stats.CardRedone),
// that one's pages filled.
//
// VIOLATION SIGNATURE. The codes launched ahead allowed to write over what
// the cut's codes read (partForm.share's lives not stretched across them):
// a step the host hands back runs them again over it. A card whose host
// selects as it does hands none back, so "cache on the host, handed back"
// hands back every other one (gpu.PageFaultHandBack). "cache on the
// host" reads "the split steps' logits are 1.296e+00 from the whole banks'"
// on Qwen3-MOE-4x0.6B's cuda:0.
func TestComposedExpertPagesServe(t *testing.T) {
	models := pagedExpertModels()
	// JITLLM_PAGED_EXPERTS adds checkpoints past one card of 16 GiB,
	// comma-separated (docs/testing.md).
	if names := os.Getenv("JITLLM_PAGED_EXPERTS"); names != "" {
		models = append(models, strings.Split(names, ",")...)
	}
	ran := 0
	for _, file := range models {
		t.Run(file, func(t *testing.T) {
			path := testmodels.Path(file)
			if _, err := os.Stat(fixtureSource(path)); err != nil {
				testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS)", path)
			}
			src := jlmOf(t, path)
			m, err := model.Open(src)
			if err != nil {
				t.Fatal(err)
			}
			// The prompt is one row, the rest of it teacher-forced: every
			// later row a decode step the composer serves, so both arms read
			// one history (a prompt of several rows runs the tier's own
			// batched kernels, over the whole banks or the streamed ones).
			prompt := m.Vocab.Encode("The capital of France is", true)
			ids := prompt[:1]
			toks, _ := trainedToks(t, m, prompt, 24)
			toks = append(append([]int32(nil), prompt[1:]...), toks...)
			// The prompt's one row is a decode step too.
			steps := len(toks) + 1
			nExp, used, nLayer := int(m.Cfg.NExpert), int(m.Cfg.NExpertUsed), m.Cfg.NLayer
			moe := 0
			for li := range nLayer {
				if m.Cfg.MoEAt(li) {
					moe++
				}
			}
			m.Close()
			if nExp == 0 || used == 0 {
				t.Fatalf("%s states no routed experts", file)
			}
			// The card's expert pages, a quarter of each mixture's experts
			// for every mixture: past a token's selections, short of the banks.
			slots := max(used+1, nExp/4) * moe
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					// The arms are the upload's own: a step that misses sends
					// its pages, none runs them on the host, unless byCost.
					decode := func(t *testing.T, budget, byCost bool, arm pageArm, opts ...gpu.Option) ([][]float32, gpu.Stats, [2]int64) {
						t.Helper()
						pc := NewPageCache(arm.cache)
						defer pc.Close()
						instOpts := []Option{WithSplitSelection(byCost), WithPageCache(pc)}
						if budget {
							instOpts = append(instOpts, WithPageBudget(sched.Bytes(1)))
						}
						m, err := model.Open(src)
						if err != nil {
							t.Fatal(err)
						}
						defer m.Close()
						got, st, _ := composedDecode(t, m, instOpts, dev, ids, toks, nn.ComposedBlock, false, false, opts...)
						// Bytes read from the file, not frames claimed: the card's
						// staging claims a frame for every page it sends, copied
						// from the host's frames where they hold it.
						return got, st, [2]int64{pc.Stats().Counts.Hits, int64(m.Container.PagedBytes())}
					}
					arms := pageArms()
					// Every step runs every block once: emitted, replayed, or
					// emitted again from the block a step on the card missed at.
					blockSteps := func(st gpu.Stats) (served, declined int) {
						served, declined = st.ServedPart(nn.ComposedBlock)
						return served + st.ReplayedPart(nn.ComposedBlock) - st.CardRedone, declined
					}
					// The arms read each page on demand, no warm read beside
					// them, so a page-in past the resident arm's is a page read
					// again.
					stream := func(slots int) gpu.Option {
						return gpu.WithConfig(func(c *gpu.Config) {
							c.StreamExperts, c.SpacePages, c.NoStreamWarm = true, slots, true
						})
					}
					// A card that does not hold every bank whole streams the
					// rest by default: the reference is then those blocks' banks
					// in pages, served like the whole ones.
					want, whole, _ := decode(t, false, false, arms[0])
					if n, d := whole.ServedPart(nn.ComposedBlock); n == 0 || d != 0 {
						t.Fatalf("the default placement served %d block steps and declined %d (%s)", n, d, declinesOf(whole))
					}
					if whole.StreamBlocks > 0 {
						t.Logf("the card holds %d blocks streamed by default, %d fills", whole.StreamBlocks, whole.StreamFills)
					}
					resident := map[int][2]int64{}
					for _, arm := range []struct {
						name   string
						slots  int
						budget bool
						page   pageArm
					}{{"compact", -1, false, arms[0]}, {"compact under one page", -1, true, arms[0]}, {"compact under one page " + arms[1].name, -1, true, arms[1]},
						{"cache", slots, false, arms[0]}, {"cache under one page", slots, true, arms[0]}, {"cache under one page " + arms[1].name, slots, true, arms[1]}} {
						t.Run(arm.name, func(t *testing.T) {
							got, st, read := decode(t, arm.budget, false, arm.page, stream(arm.slots))
							served, declined := blockSteps(st)
							selections := st.StreamFills + st.CardBlocks - st.CardGates
							switch {
							case st.StreamBlocks < moe:
								t.Fatalf("%d blocks placed streamed of the %d mixtures: the configuration under test was not selected", st.StreamBlocks, moe)
							case declined != 0:
								t.Fatalf("%d block steps declined (%s)", declined, declinesOf(st))
							case served != steps*nLayer:
								t.Fatalf("%d block steps served of %d", served, steps*nLayer)
							case selections != steps*moe:
								t.Fatalf("%d selections read (%d fills, %d of %d blocks on the card through a gate's fill) where %d steps of %d streamed blocks read theirs",
									selections, st.StreamFills, st.CardGates, st.CardBlocks, steps, moe)
							case arm.slots > 0 && (st.StreamCacheMisses == 0 || st.StreamCacheHits == 0):
								t.Fatalf("the cache of %d slots hit %d and missed %d: it did not evict and keep", arm.slots, st.StreamCacheHits, st.StreamCacheMisses)
							case arm.slots > 0 && strings.HasPrefix(dev, "cuda") && st.CardGates == 0:
								t.Fatalf("no page gate filled a miss on %s: the gated path was not selected", dev)
							}
							worst := 0.0
							for i := range want {
								e := logitNMSE(want[i], got[i])
								if math.IsNaN(e) {
									t.Fatalf("step %d: NaN logits", i)
								}
								worst = max(worst, e)
							}
							if worst > 1e-10 {
								t.Fatalf("the banks in pages are %.3e from the whole banks' logits", worst)
							}
							t.Logf("%d block steps served from pages (%d replayed, %d run again), %d fills, %d gates filled over %d blocks on the card, cache %d hits %d misses, page cache %d hits, %d bytes read from the file: worst NMSE %.3e against the whole banks",
								served, st.ReplayedPart(nn.ComposedBlock), st.CardRedone, st.StreamFills, st.CardGates, st.CardBlocks, st.StreamCacheHits, st.StreamCacheMisses, read[0], read[1], worst)
							// The page cache's hits where there is one, the file's
							// bytes where there is none.
							k := 0
							if !arm.page.cache.Auto {
								k = 1
							}
							if !arm.budget {
								resident[arm.slots] = read
							} else if read[k] <= resident[arm.slots][k] {
								t.Fatalf("%s: a one-page budget read %d back against %d resident: the host evicted nothing", arm.page.name, read[k], resident[arm.slots][k])
							}
							if arm.budget {
								return
							}
							for _, f := range []gpu.PageFault{gpu.PageFaultSwap, gpu.PageFaultStale} {
								bad, _, _ := decode(t, false, false, arm.page, stream(arm.slots), gpu.WithPageFault(f))
								far := 0.0
								for i := range want {
									far = max(far, logitNMSE(want[i], bad[i]))
								}
								if !(far > 1e-6) {
									t.Fatalf("with page fault %d the logits are %.3e from the whole banks': the gate cannot see it", f, far)
								}
							}
						})
					}
					// The cache with the split on, the measured cost
					// choosing (the shipping default): a step that misses
					// fills its pages or runs its misses on the host, at
					// least one does the second (a rate nothing measured is
					// tried), and the logits stay in the card's band.
					byCost := func(t *testing.T, opts ...gpu.Option) gpu.Stats {
						got, st, _ := decode(t, false, true, arms[0], append([]gpu.Option{stream(slots)}, opts...)...)
						served, declined := blockSteps(st)
						hosted := st.MissHosted[0] + st.MissHosted[1]
						switch {
						case st.StreamBlocks < moe:
							t.Fatalf("%d blocks placed streamed of the %d mixtures: the configuration under test was not selected", st.StreamBlocks, moe)
						case declined != 0 || served != steps*nLayer:
							t.Fatalf("%d block steps served of %d (%d replayed, %d run again by %d resumes), %d declined (%s)",
								served, steps*nLayer, st.ReplayedPart(nn.ComposedBlock), st.CardRedone, st.CardResumes, declined, declinesOf(st))
						case hosted == 0 || hosted > st.SplitSteps+st.SplitFills:
							t.Fatalf("%d steps counted run on the host, %d split: the measured cost never ran a miss on the host", hosted, st.SplitSteps+st.SplitFills)
						case st.StreamFills+st.SplitSteps+st.CardBlocks-st.CardGates != steps*moe:
							t.Fatalf("%d fills, %d split steps, %d of %d blocks on the card through a gate's fill where %d steps of %d streamed blocks read their selection",
								st.StreamFills, st.SplitSteps, st.CardGates, st.CardBlocks, steps, moe)
						}
						worst := 0.0
						for i := range want {
							e := logitNMSE(want[i], got[i])
							if math.IsNaN(e) {
								t.Fatalf("step %d: NaN logits", i)
							}
							worst = max(worst, e)
						}
						up, host := st.MissRates()
						t.Logf("%d fills, %d gates filled over %d blocks on the card (%d resumes), %d steps split (%d experts on the host), measured upload %.3g B/s, host %.3g B/s: worst NMSE %.3e against the whole banks",
							st.StreamFills, st.CardGates, st.CardBlocks, st.CardResumes, st.SplitSteps, st.SplitMisses, up, host, worst)
						if worst > cardBand {
							t.Fatalf("the split steps' logits are %.3e from the whole banks' (bound %.0e)", worst, cardBand)
						}
						return st
					}
					t.Run("cache by cost", func(t *testing.T) { byCost(t) })
					t.Run("cache on the host", func(t *testing.T) { byCost(t, hostMisses()) })
					// Every other split step handed back, whether or not the
					// card's host ever selects otherwise on its own.
					t.Run("cache on the host, handed back", func(t *testing.T) {
						st := byCost(t, hostMisses(), gpu.WithPageFault(gpu.PageFaultHandBack))
						if st.SplitFills == 0 || st.SplitAhead == 0 {
							t.Fatalf("%d split steps handed back and %d launched ahead: no code ran a second time", st.SplitFills, st.SplitAhead)
						}
					})
					ran++
				})
			}
		})
	}
	if ran == 0 {
		testmodels.Missing(t, "no mixture served its banks from pages: this gate proved nothing")
	}
}

// TestComposedExpertPagesMove moves every block of a mixture, its banks in
// pages on the card (WithExperts("card")), from one card to the other
// mid-sequence and back, composed: the logits are the unmoved control's in
// the band of the two backends, every block step served and none declined,
// and the moved blocks fill their pages from the host's pager on the card
// they land on. The prompt goes through the decode path in both runs, as
// TestStreamedPromptIsTheSameInASecondSession's does: the control's, a model's
// first, would be a chunk with its streamed experts on the host.
func TestComposedExpertPagesMove(t *testing.T) {
	for _, name := range []string{"synth-glm4moe-hf" + q8Suffix, "synth-qwen2moe-hf" + q8Suffix, "Qwen3-MOE-4x0.6B-Q4_K_M.gguf"} {
		for _, parts := range []nn.Parts{nn.ComposedBlock} {
			t.Run(name, func(t *testing.T) {
				path := jlmOf(t, testmodels.Path(name))
				blocksMoveBetweenDevicesWith(t, path, moveWhole, parts, func(st gpu.Stats) {
					if st.StreamFills == 0 || st.StreamBlocks == 0 {
						t.Fatalf("%d streamed placements and %d fills: the banks were not in pages", st.StreamBlocks, st.StreamFills)
					}
					t.Logf("%d streamed placements, %d fills from pages", st.StreamBlocks, st.StreamFills)
				}, WithExperts("card"), WithPrefillForwardRows(16), WithSplitSelection(false))
			})
		}
	}
}

// cpuExpertModels are the mixtures whose blocks the composer serves on the
// CPU device with their banks read in the host's expert pages
// (TestComposedCPUExpertPagesServe): the router families' fixtures, Llama
// 4's input-weighted top-1, dbrx's clamped float banks, phimoe's
// sparsemixer (its weights a stated softmax per pick), Ling 2.0's grouped
// sigmoid router and MiniMax-M2's among them, a checkpoint, and DeepSeek's
// mixtures beside latent attention: V3's grouped sigmoid router and V2's
// softmax one.
func cpuExpertModels() []string {
	return []string{"Qwen3-MOE-4x0.6B-Q4_K_M.gguf", "synth-glm4moe-hf" + q8Suffix, "synth-qwen2moe-hf" + q8Suffix,
		"synth-ernie45moe-hf" + q8Suffix, "synth-hunyuanmoe-hf" + q8Suffix, "synth-dots1-hf" + q8Suffix,
		"synth-llama4-q8.gguf", "synth-dbrx.gguf", "synth-gptoss.gguf", "synth-phimoe.gguf",
		"synth-bailingmoe2.gguf", "synth-minimaxm2.gguf",
		"synth-deepseek" + q8Suffix, "synth-deepseek-lite" + q8Suffix}
}

// TestComposedCPUExpertPagesServe runs each mixture's blocks on the CPU device
// composed, its banks read in the host's expert pages at a page's stride,
// teacher-forced, against the CPU's float reference within the GGUF oracle's
// spread from it (TestComposedCPUBlocksServe's band): every block step served,
// none declined. Under a one-page budget every expert page is evicted and
// comes back between the steps that use it, out of the process's page cache
// and, with none, from the file (pageArms), and the composed logits are the
// resident run's bit for bit, the cache's hits and the file's page-ins
// counted. With the pager made to hold another expert's page than the one a
// kernel reads, the logits leave the resident run's.
func TestComposedCPUExpertPagesServe(t *testing.T) {
	const steps, page = 40, 32
	names := cpuExpertModels()
	if extra := os.Getenv("JITLLM_PAGED_EXPERTS"); extra != "" {
		names = append(names, strings.Split(extra, ",")...)
	}
	for _, file := range names {
		t.Run(file, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(file))
			// A fixture the GGUF oracle cannot read is held to its transformers
			// class over the golden's text, forced a step a token.
			src := fixtureSource(testmodels.Path(file))
			fm, openOpts := cpuFloat(t, path, page)
			toks := cpuTokens(t, fm, steps, openOpts...)
			if g := rowsGolden(src); g != "" {
				toks = goldenIDs(t, g, steps)
			}
			fm.Close()
			want, band := cpuReference(t, path, src, page, toks)
			arms := pageArms()
			run := func(f cpuFault, arm pageArm, io ...Option) ([][]float32, int64) {
				pc := NewPageCache(arm.cache)
				defer pc.Close()
				m, err := model.Open(path)
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()
				got := cpuLogits(t, m, toks, f, true, append(io, withKVPage(page), WithPageCache(pc))...)
				return got, arm.reads(m, pc)
			}
			got, gotIn := run(cpuFaultNone, arms[0])
			if q := q8Golden(t, file, src); q != "" {
				seq := lcppSeq{toks[:1], toks[1:], nil}
				d := hfBand(t, q, 0, got, seq)
				loss := goldenApart(t, q, rowsGolden(src), seq)
				ratios := make([]float64, len(d))
				for i := range d {
					ratios[i] = d[i] / band[i]
				}
				med, worst, widest := median(ratios), slices.Max(d), slices.Max(band)
				t.Logf("over %d steps the composed CPU is %.3g NMSE from its numerical reference at the median (%.3f of the float floor), %.3g at worst where the floor's widest is %.3g; the reference is %.3g from the float class at the median (the quantization's loss)",
					steps, median(d), med, worst, widest, median(loss))
				if !(med <= bandRatio) || !(worst <= bandWorst*widest) {
					t.Fatalf("the composed CPU mixture leaves its numerical reference: median %.3f of the float floor (bound %.1f), worst %.3g (bound %.1f x %.3g)",
						med, bandRatio, worst, bandWorst, widest)
				}
			} else {
				med, worst, widest := cpuBandTo(t, want, got, band)
				t.Logf("over %d steps the composed CPU is %.3f of the band from the float reference at the median, worst NMSE %.3g where the band's widest is %.3g",
					steps, med, worst, widest)
				if !(med <= bandRatio) || !(worst <= bandWorst*widest) {
					t.Fatalf("the composed CPU mixture leaves the band: median ratio %.3f (bound %.1f), worst %.3g (bound %.1f x %.3g)",
						med, bandRatio, worst, bandWorst, widest)
				}
			}
			for ai, arm := range arms {
				resident, residentIn := got, gotIn
				if ai > 0 {
					resident, residentIn = run(cpuFaultNone, arm)
				}
				paged, pagedIn := run(cpuFaultNone, arm, WithPageBudget(sched.Bytes(1)))
				if pagedIn <= residentIn {
					t.Fatalf("%s: a one-page budget read %d pages back against %d resident: nothing paged", arm.name, pagedIn, residentIn)
				}
				for i := range got {
					if !slices.Equal(resident[i], got[i]) || !slices.Equal(paged[i], got[i]) {
						t.Fatalf("%s: step %d: the composed logits differ from the resident run's with the cache (NMSE %.3e resident, %.3e paged)",
							arm.name, i, nmseF32(got[i], resident[i]), nmseF32(got[i], paged[i]))
					}
				}
				bad, _ := run(cpuFaultExpert, arm, WithPageBudget(sched.Bytes(1)))
				far := 0.0
				for i := range got {
					far = max(far, logitNMSE(got[i], bad[i]))
				}
				if !(far > 1e-6) && !math.IsNaN(far) {
					t.Fatalf("%s: with another expert's page held the logits are %.3e from the resident run's: the gate cannot see it", arm.name, far)
				}
				t.Logf("%s: %d pages read back under one page against %d resident, every logit identical; the wrong page held moves them %.3e",
					arm.name, pagedIn, residentIn, far)
			}
		})
	}
}

// q8Golden is the numerical reference's golden of a q8 fixture whose float
// class has a golden (rowsGolden), "" for any other; one it lacks fails.
func q8Golden(t *testing.T, file, src string) string {
	t.Helper()
	g := rowsGolden(src)
	if !strings.HasSuffix(file, q8Suffix) || g == "" {
		return ""
	}
	q := strings.TrimSuffix(g, ".json") + ".q8.json"
	if _, err := os.Stat(q); err != nil {
		t.Fatalf("the numerical reference of %s: %v -- run scripts/rowsgold.py experts q8", file, err)
	}
	return q
}

// goldenApart is each row's NMSE between two goldens' rows for seq.
func goldenApart(t *testing.T, a, b string, seq lcppSeq) []float64 {
	t.Helper()
	rows, _ := goldenRows(t, b, seq)
	return hfBand(t, a, 0, rows, seq)
}

// goldenRows is a golden's rows for seq, spread back to full rows at their
// stride (the logits between are zero, and hfBand reads only the stride's),
// and the stride.
func goldenRows(t *testing.T, path string, seq lcppSeq) ([][]float32, int) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		Stride int `json:"stride"`
		Seqs   []struct {
			IDs  []int32  `json:"ids"`
			Toks []int32  `json:"toks"`
			Rows []string `json:"rows"`
		} `json:"seqs"`
	}
	if err := json.Unmarshal(raw, &g); err != nil || g.Stride < 1 {
		t.Fatalf("%s: %v", path, err)
	}
	for _, gs := range g.Seqs {
		if !slices.Equal(gs.IDs, seq.ids) || !slices.Equal(gs.Toks, seq.toks) {
			continue
		}
		out := make([][]float32, len(gs.Rows))
		for i, r := range gs.Rows {
			b, err := base64.StdEncoding.DecodeString(r)
			if err != nil {
				t.Fatal(err)
			}
			out[i] = make([]float32, len(b)/4*g.Stride)
			for k := range len(b) / 4 {
				out[i][k*g.Stride] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*k:]))
			}
		}
		return out, g.Stride
	}
	t.Fatalf("%s holds no sequence the gate asks for", path)
	return nil, 0
}

// cpuExpertPromptModels are the mixtures whose prompts and batched steps
// TestComposedCPUExpertPromptsServe holds on the CPU device: cpuExpertModels
// and Gemma 4's mixture beside its dense MLP. JITLLM_PAGED_EXPERTS adds more.
func cpuExpertPromptModels() []string {
	return append(slices.Clone(cpuExpertModels()), "synth-gemma4-moe.gguf")
}

// cpuMixtureRowsModels are the mixtures whose prompts TestPrefillMatchesForward
// and whose batched steps TestBatchMatchesForward hold on the composed CPU:
// qwen3moe's float fixture and a checkpoint, Gemma 4's mixture beside its
// dense MLP, phimoe's sparsemixer, gpt-oss's MXFP4 banks and Ergo's, each
// expert's output normed by its own row of a table.
func cpuMixtureRowsModels() []string {
	return []string{"tiny-qwen3moe-f32.gguf", "Qwen3-MOE-4x0.6B-Q4_K_M.gguf", "synth-gemma4-moe.gguf",
		"synth-phimoe.gguf", "synth-gptoss.gguf", "synth-hf-ergo"}
}

// TestComposedCPUExpertPromptsServe runs each mixture's prompts and batched
// steps on the CPU device composed: a prompt of more rows than a call of
// the rows' form holds and its decode, and a batch of three sequences, each
// prompted into its own slot and stepped together -- the sequences of
// scripts/rowsgold.py, whose transformers rows are the band of a fixture
// the GGUF oracle cannot read, over that golden's ids. Every call holds the
// experts its rows pick, each once (cpuExperts), every block step served
// and none declined, the logits within main's own spread (or, for a float
// mixture, within f32's reduction order); under a one-page budget the
// experts are evicted and come back mid-prompt, out of the process's page
// cache and, with none, from the file (pageArms), and every logit is the
// resident run's bit for bit. Each violation -- another expert's page held
// than one a row reads, a row given another row's picks, each row's first
// pick's weight dropped -- moves the prompt's logits.
func TestComposedCPUExpertPromptsServe(t *testing.T) {
	const page, pn, decode = 32, 100, 6
	names := cpuExpertPromptModels()
	if extra := os.Getenv("JITLLM_PAGED_EXPERTS"); extra != "" {
		names = append(names, strings.Split(extra, ",")...)
	}
	for _, file := range names {
		t.Run(file, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(file))
			open := func(io ...Option) (*model.Model, []Option) {
				t.Helper()
				instOpts := append([]Option{withKVPage(page)}, io...)
				m, err := model.Open(path)
				if err != nil {
					t.Fatal(err)
				}
				return m, instOpts
			}
			fm, openOpts := cpuFloat(t, path, page)
			defer fm.Close()
			// Tokens spread over the vocabulary: a random fixture's greedy
			// tokens repeat, and rows of one token pick one set of experts.
			// A transformers golden holds its own text's.
			v := fm.Cfg.NVocab
			rng := rand.New(rand.NewSource(7))
			ids := make([]int32, 200+decode)
			for i := range ids {
				ids[i] = int32(v/8 + rng.Intn(v/2-v/8))
			}
			if g := rowsGolden(fixtureSource(testmodels.Path(file))); g != "" {
				ids = goldenIDs(t, g, len(ids))
			}
			prompts := [][]int32{ids[:7], ids[40:73], ids[100:150]}
			steps := ids[200 : 200+decode]
			// The prompt's last row and each batched sequence's prompt row:
			// logits the prompt's rows' form alone made.
			promptRows := []int{0}
			for i := range prompts {
				promptRows = append(promptRows, 1+decode+i*(1+decode))
			}
			prompt := func(m *model.Model, f cpuFault, composed bool, io ...Option) [][]float32 {
				t.Helper()
				out := cpuPrompt(t, m, ids, pn, decode, f, composed, io...)
				return append(out, cpuBatch(t, m, prompts, steps, f, composed, io...)...)
			}
			want := prompt(fm, cpuFaultNone, true, openOpts...)
			seqs := []lcppSeq{{ids[:pn], ids[pn : pn+decode], nil}}
			for _, p := range prompts {
				seqs = append(seqs, lcppSeq{p, steps, nil})
			}
			band := lcppBand(t, fixtureSource(testmodels.Path(file)), fm.Cfg.NLayer, want, seqs...)
			arms := pageArms()
			run := func(f cpuFault, arm pageArm, io ...Option) ([][]float32, int64) {
				t.Helper()
				pc := NewPageCache(arm.cache)
				defer pc.Close()
				m, openOpts2 := open(append(io, WithPageCache(pc))...)
				defer m.Close()
				got := prompt(m, f, true, openOpts2...)
				return got, arm.reads(m, pc)
			}
			got, gotIn := run(cpuFaultNone, arms[0])
			med, worst, widest := cpuBandTo(t, want, got, band)
			t.Logf("prompts of %d rows and a batch: %.3f of the band at the median, worst NMSE %.3g where the band's widest is %.3g",
				pn, med, worst, widest)
			// A q8 fixture's numerical reference is its q8 golden, at the
			// float floor, as the pages gate holds it.
			if q := q8Golden(t, file, fixtureSource(testmodels.Path(file))); q != "" {
				d := hfBand(t, q, 0, got, seqs...)
				ratios := make([]float64, len(d))
				for i := range d {
					ratios[i] = d[i] / band[i]
				}
				med, worst = median(ratios), 0
				for i, x := range d {
					if x > bandWorst*widest {
						toks := slices.Concat(ids[:pn], ids[pn:pn+i%(1+decode)])
						if s := i / (1 + decode); s > 0 {
							toks = slices.Concat(prompts[s-1], steps[:i%(1+decode)])
						}
						if why := q8Flip(t, path, page, toks); why != "" {
							t.Logf("row %d: %.3g against its numerical reference, a top-k flip:%s", i, x, why)
							continue
						}
					}
					worst = max(worst, x)
				}
				t.Logf("against its numerical reference: %.3f of the float floor at the median, worst unflipped %.3g", med, worst)
			}
			if !(med <= bandRatio) || !(worst <= bandWorst*widest) {
				t.Fatalf("the composed CPU's mixture prompts leave the band: median ratio %.3f (bound %.1f), worst %.3g (bound %.1f x %.3g)",
					med, bandRatio, worst, bandWorst, widest)
			}
			for ai, arm := range arms {
				resident, residentIn := got, gotIn
				if ai > 0 {
					resident, residentIn = run(cpuFaultNone, arm)
				}
				paged, pagedIn := run(cpuFaultNone, arm, WithPageBudget(sched.Bytes(1)))
				if pagedIn <= residentIn {
					t.Fatalf("%s: a one-page budget read %d pages back against %d resident: nothing paged", arm.name, pagedIn, residentIn)
				}
				for i := range got {
					if !slices.Equal(resident[i], got[i]) || !slices.Equal(paged[i], got[i]) {
						t.Fatalf("%s: row %d: the composed logits differ from the resident run's with the cache (NMSE %.3e resident, %.3e paged)",
							arm.name, i, nmseF32(got[i], resident[i]), nmseF32(got[i], paged[i]))
					}
				}
				t.Logf("%s: %d pages read back under one page against %d resident, every logit identical", arm.name, pagedIn, residentIn)
			}
			for _, v := range []struct {
				name string
				f    cpuFault
				arm  pageArm
				opts []Option
			}{
				{"another expert's page held", cpuFaultExpert, arms[0], []Option{WithPageBudget(sched.Bytes(1))}},
				{"another expert's page held, no cache", cpuFaultExpert, arms[1], []Option{WithPageBudget(sched.Bytes(1))}},
				{"a row given another row's picks", cpuFaultPicks, arms[0], nil},
				{"each row's first pick's weight dropped", cpuFaultWeight, arms[0], nil},
			} {
				bad, _ := run(v.f, v.arm, v.opts...)
				far := 0.0
				for _, i := range promptRows {
					far = max(far, logitNMSE(got[i], bad[i]))
				}
				t.Logf("violation %q: the prompts' rows move %.3e", v.name, far)
				if !(far > 1e-6) && !math.IsNaN(far) {
					t.Errorf("%s: the prompts' logits move %.3e: the gate cannot see it", v.name, far)
				}
			}
		})
	}
}

// TestComposedExpertPagesMoveToTheCPU moves every block of a mixture
// mid-sequence from a card, its banks in pages there, to the CPU device,
// its banks read in the host's expert pages, and back, composed on both:
// before the first move the logits are the unmoved run's bit for bit, after
// it in the band of the two devices' forms, every block step served on the
// card and on the CPU and none declined, the experts filled from pages on
// the card and read from them on the CPU.
func TestComposedExpertPagesMoveToTheCPU(t *testing.T) {
	const ntok, toCPU, back = 12, 4, 8
	for _, name := range []string{"synth-glm4moe-hf" + q8Suffix, "Qwen3-MOE-4x0.6B-Q4_K_M.gguf"} {
		for _, dev := range stepDevices() {
			t.Run(name+"/"+dev, func(t *testing.T) {
				g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
				if err != nil || g == nil {
					noDevice(t, dev, err)
				}
				defer g.Close()
				instOpts := []Option{WithExperts("card"), WithSplitSelection(false)}
				m, err := model.Open(jlmOf(t, testmodels.Path(name)))
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()
				toks := cpuTokens(t, m, ntok+1, instOpts...)
				nl := m.Cfg.NLayer
				run := func(move bool) ([][]float32, int, [nn.NumDeclines]int) {
					st := testInstance(t, m, ntok+2, instOpts...)
					defer st.Close()
					st.SetDeviceFallback(false)
					if err := st.SetDevice(g); err != nil {
						t.Fatal(err)
					}
					card, _ := st.DeviceOf(0)
					if st.GPULayers() != nl || card == "" || onCPU(card) {
						t.Fatalf("%s took %d of %d blocks", dev, st.GPULayers(), nl)
					}
					var out [][]float32
					for i, tk := range toks[:ntok] {
						if move && (i == toCPU || i == back) {
							to := "cpu"
							if i == back {
								to = card
							}
							if _, err := st.MoveBlocks(0, nl, to); err != nil {
								t.Fatalf("to %s: %v", to, err)
							}
						}
						lg, err := st.Forward(tk)
						if err != nil {
							t.Fatal(err)
						}
						out = append(out, slices.Clone(lg))
					}
					served, declined := st.Account(nn.CPU).Steps.Of(nn.ComposedBlock)
					return out, served, declined
				}
				want, _, _ := run(false)
				// The two devices' spread: the sequence on the CPU alone.
				cs := testInstance(t, m, ntok+2, instOpts...)
				widest := 0.0
				for i, tk := range toks[:ntok] {
					lg, err := cs.Forward(tk)
					if err != nil {
						t.Fatal(err)
					}
					widest = max(widest, logitNMSE(want[i], lg))
				}
				cs.Close()
				f0 := g.Stats().StreamFills
				got, served, declined := run(true)
				for i, n := range declined {
					if n > 0 {
						t.Fatalf("the CPU declined %d block steps: %s", n, nn.DeclineName(i))
					}
				}
				if served != (back-toCPU)*nl {
					t.Fatalf("the CPU served %d block steps of %d", served, (back-toCPU)*nl)
				}
				if fills := g.Stats().StreamFills - f0; fills == 0 {
					t.Fatal("the card filled no pages: its banks were not in pages")
				}
				composedRan(t, nn.ComposedBlock, nil, g)
				worst := 0.0
				for i := range want {
					e := logitNMSE(want[i], got[i])
					switch {
					case i < toCPU && !slices.Equal(want[i], got[i]):
						t.Fatalf("token %d is before any move and its logits differ (%.3e)", i, e)
					case math.IsNaN(e) || e > bandWorst*widest:
						t.Fatalf("token %d: the moved logits are %.3e from the unmoved run's, past %.1f x the devices' spread %.3e", i, e, bandWorst, widest)
					}
					worst = max(worst, e)
				}
				t.Logf("%d block steps on the CPU from pages; worst logit NMSE after the moves %.3e, the devices' spread %.3e", served, worst, widest)
			})
		}
	}
}

// TestStreamedPromptIsTheSameInASecondSession prefills one prompt in three
// sessions one after the other on one card, every mixture block's experts
// sent to the card (WithExperts("card")): the second starts with the first's
// experts in the card's caches, and every session's logits must be the
// first's bit for bit, on the tier's kernels and composed.
//
// The prompt goes through the decode path in every session
// (WithPrefillForwardRows). Left unset, a model takes a chunk for the first
// prompt, its streamed experts run on the host, and the decode path from the
// second on, once a device has run host experts (Instance.forwardRowsFor): the
// two paths part by the host's and the card's arithmetic (5.7e-04 to 8.4e-03
// on the V100) and sessions two and three agree bit for bit.
func TestStreamedPromptIsTheSameInASecondSession(t *testing.T) {
	for _, name := range []string{"synth-glm4moe-hf" + q8Suffix, "Qwen3-MOE-4x0.6B-Q4_K_M.gguf"} {
		for _, dev := range stepDevices() {
			t.Run(name+"/"+dev, func(t *testing.T) {
				g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
				if err != nil || g == nil {
					noDevice(t, dev, err)
				}
				defer g.Close()
				instOpts := []Option{WithExperts("card"), WithPrefillForwardRows(16), WithSplitSelection(false)}
				m, err := model.Open(jlmOf(t, testmodels.Path(name)))
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()
				prompt := m.Vocab.Encode("The capital of France is a city that", true)
				var out [3][]float32
				for i := range out {
					st := testInstance(t, m, len(prompt)+2, instOpts...)
					st.SetDeviceFallback(false)
					if err := st.SetDevice(g); err != nil {
						t.Fatal(err)
					}
					lg, err := st.Prefill(prompt)
					if err != nil {
						t.Fatal(err)
					}
					out[i] = slices.Clone(lg)
					st.Close()
				}
				if g.Stats().StreamBlocks == 0 {
					t.Fatal("no block was streamed: the configuration under test was not selected")
				}
				for i := 1; i < len(out); i++ {
					if !slices.Equal(out[0], out[i]) {
						t.Fatalf("session %d's prompt is %.3e from the first's", i+1, logitNMSE(out[0], out[i]))
					}
				}
			})
		}
	}
}

// streamArm is where a serving arm puts a mixture's routed experts: whole on
// the card (0), in pages under a budget the banks do not fit beside the
// blocks (the rate default), or in an expert space of half the
// experts and at least two rows' selections, so a prompt's calls of several
// rows fill their pages at once.
type streamArm int

const (
	streamBudget streamArm = iota + 1
	streamCache
)

// streamOpts is the tier options of arm a for mixture m on dev. For the
// budget it is found on the arm's own run -- its graph setting, the prompt
// ids prefilled and toks decoded a token at a time -- with the head home,
// where the arm keeps it: a budget, found by bisection, under which placement
// streams a mixture block, every block stays on the card with the run's
// history beside it, and the composer runs every step's blocks. Found rather
// than priced from the resident and the streamed placements, because several
// things give way to a budget before a block streams and each was a cut that
// streamed nothing: the KV pools' prewarm and a growth with room take
// doublings (524 KB on synth-ernie45moe against a cut of 87 KB); the reserved
// prompt width halves where a block's composed part does not fit, and that
// part (380 KB a block there) is wider than what streaming the bank saves
// (173 KB); a budget measured at the panel's longest context left a shorter
// prompt's blocks room to stay resident; and the history still to come is
// room to placement, so a run streams a block for it where its pages need
// the room (synth-ernie45moe's longest prompt both banks at position 257,
// placed resident), and a budget too low for even that sends a block home
// mid-run and its steps past the composer (188 of 192 block steps). The arm
// reserves the narrowest prompt width, which has nothing left to halve. The
// search starts at *near, the budget the previous prompt found, and leaves
// this prompt's there: the panel's prompts land within a grain of each other
// (olmoe's eight on one budget), where nine halvings a prompt of a 10.5 GB
// model (DeepSeek-V2-Lite) were the slowest arm of the serving gate. A
// fixture's banks are kilobytes, where the card's allocation pieces can make
// a streamed block cost what a resident one does, which no budget then tells
// apart.
//
// Both arms send every missed page to the card (uploadMisses): left to the
// rates a run measures, a step's misses run on the card or on the host as
// the timing falls, so two runs of one arm take different arithmetic and no
// comparison between them holds bit for bit, a hosted miss reads no page
// table for the arm's page violations to move, and a decode whose misses all
// run on the host fills no page. The host's side of a miss is
// TestMissesFollowTheMeasuredCost's.
func streamOpts(t *testing.T, store *tune.Store, m *model.Model, dev string, a streamArm, parts nn.Parts, noGraph bool, near *uint64, ids, toks []int32, io ...Option) []gpu.Option {
	t.Helper()
	switch a {
	case streamBudget:
		// The narrowest width the tier reserves: its row grain. No ragged
		// step is stated: its width is the reserve's floor, and its per-row
		// logits can be larger than the budgets searched here, which then
		// reserve no width at all.
		const rows = 32
		width := gpu.WithConfig(func(c *gpu.Config) { c.PromptRows, c.StepRows = rows, 0 })
		// try places the blocks under budget b, none for 0, streamed whole
		// with no expert cache or as placement decides, and runs the prompt as
		// the arm does: the stats once its history is in, how many blocks
		// placement put on the card, how many were streamed once the run
		// ended, how many pages its decoded steps filled, and whether every
		// block stayed there and the composer ran every step's.
		try := func(b uint64, stream bool) (st gpu.Stats, placed, streamed, decoded int, kept bool, lost string) {
			opts := []gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff), gpu.WithTuneStore(store),
				gpu.WithConfig(func(c *gpu.Config) {
					c.NoGraph = noGraph
					if stream {
						c.StreamExperts, c.SpacePages = true, -1
					}
				}), width, uploadMisses()}
			if b > 0 {
				opts = append(opts, gpu.WithBudget(sched.Bytes(b)))
			}
			g, err := openGPU(t, append(opts, testTierOpts(t)...)...)
			if err != nil || g == nil {
				noDevice(t, dev, err)
			}
			defer g.Close()
			s := testInstance(t, m, len(ids)+len(toks)+4, append(append([]Option(nil), io...), WithHeadPlacement(false))...)
			defer s.Close()
			s.SetDeviceFallback(false)
			if err := s.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			placed = s.GPULayers()
			if placed == m.Cfg.NLayer {
				if _, err := s.Prefill(ids); err != nil {
					t.Fatal(err)
				}
				decoded = -g.Stats().StreamFills
				for _, tok := range toks {
					if _, err := s.Forward(tok); err != nil {
						t.Fatal(err)
					}
				}
				decoded += g.Stats().StreamFills
			}
			for li := range m.Cfg.NLayer {
				if s.streamedAt(li) {
					streamed++
				}
			}
			st = g.Stats()
			if st.ReservedPrompt != rows {
				t.Fatalf("%s reserved a prompt of %d rows, not the %d asked", dev, st.ReservedPrompt, rows)
			}
			blocks, declined := st.ServedPart(nn.ComposedBlock)
			stepped := blocks + st.ReplayedPart(nn.ComposedBlock) - st.CardRedone
			kept = s.GPULayers() == m.Cfg.NLayer && st.KVEvictions == 0 && stepped == len(toks)*m.Cfg.NLayer
			if !kept && placed == m.Cfg.NLayer {
				lost = fmt.Sprintf(" (%d blocks on the card at the end, %d history pages sent home, %d of %d block steps composed, %d declined: %s)",
					s.GPULayers(), st.KVEvictions, stepped, len(toks)*m.Cfg.NLayer, declined, declinesOf(st))
			}
			return st, placed, streamed, decoded, kept, lost
		}
		mixed := mixtureBlocks(m)
		rs, rn, _, _, _, _ := try(0, false)
		ss, sn, _, _, _, _ := try(0, true)
		if rn != m.Cfg.NLayer || sn != m.Cfg.NLayer || ss.StreamBlocks == 0 {
			t.Fatalf("%s holds %d of %d blocks resident and %d streamed (%d of them streamed)", dev, rn, m.Cfg.NLayer, sn, ss.StreamBlocks)
		}
		resident, streamed := rs.BudgetUsed, ss.BudgetUsed
		if mixed == 0 || streamed >= resident {
			t.Fatalf("streaming saves the card nothing here, so no budget tells the two apart: %d bytes resident (scratch %d, composed %d, KV pool %d, rounding %d), "+
				"%d with every mixture block streamed (scratch %d, composed %d, KV pool %d, rounding %d, caches %d, %d streamed)",
				resident, rs.ScratchBytes, rs.ComposedBytes, rs.KVPoolBytes, rs.RoundingBytes,
				streamed, ss.ScratchBytes, ss.ComposedBytes, ss.KVPoolBytes, ss.RoundingBytes, ss.CacheBytes, ss.StreamBlocks)
		}
		saving := (resident - streamed) / uint64(mixed)
		// Under hi every block stays resident; low enough, placement leaves a
		// block on the CPU. Under a budget the KV pools start smaller than
		// these unbudgeted probes' (494 KB against 659 KB on
		// synth-ernie45moe) and grow by what they need rather than by
		// doublings, so the bisection starts from nothing rather than from the
		// streamed probe. A budget that streams nothing goes lower; one whose
		// run sent a block or its history off the card goes higher, its
		// banks streamed for the history and still short of its room:
		// synth-ernie45moe's longest prompt takes a page in each of its four
		// layers at position 257, 128 KB each on the card, which every
		// budget that streams a bank at placement (4.50 MB and below) cannot
		// give it, and which a bank streamed mid-run gives it at 4.97 MB.
		lo, hi := rs.Slack, resident+rs.Slack
		var budget uint64
		var at gpu.Stats
		var tries []string
		streams := 0
		// The highest such budget, to a sixteenth of a bank: lower ones page
		// whole blocks through the card as well (synth-glm4moe at 2.2 MB
		// against 3.9 MB resident).
		grain := max(saving/16, 1)
		// probe narrows [lo, hi) by a try at b, and reports whether b
		// streamed nothing a decoded step reads through a page it filled:
		// above the highest such budget. A budget whose pages hold every
		// expert the prompt touched streams a block and fills pages only at
		// the prompt, and its decode reads no page table the arm's swap
		// could move.
		probe := func(b uint64) bool {
			st, n, k, dec, kept, lost := try(b, false)
			tries = append(tries, fmt.Sprintf("%d bytes place %d of %d blocks, %d streamed, %d pages filled decoding, and the run keeps them and its history %v%s",
				b, n, m.Cfg.NLayer, k, dec, kept, lost))
			switch {
			case n != m.Cfg.NLayer || !kept:
				lo = b
			case k == 0 || dec == 0:
				hi = b
				return true
			default:
				budget, at, streams = b, st, k
				lo = b
			}
			return false
		}
		// From the previous prompt's budget, a grain at a time and doubling,
		// down while above it and up while not, to a step on each side.
		if g := *near; g > lo && g < hi {
			if probe(g) {
				for d := grain; hi-lo > grain && g-lo > d && probe(g-d); d *= 2 {
				}
			} else {
				for d := grain; hi-lo > grain && hi-g > d && !probe(g+d); d *= 2 {
				}
			}
		}
		for hi-lo > grain {
			probe(lo + (hi-lo)/2)
		}
		if budget == 0 {
			t.Fatalf("no budget under %d bytes streams a block whose decoded steps fill pages, with every block on the card and the run's history beside it: %s",
				hi, strings.Join(tries, "; "))
		}
		t.Logf("experts under a budget: %d bytes resident (scratch %d, composed %d, KV pool %d), %d streamed over %d mixture blocks, %d of slack; "+
			"the budget %d streams %d block(s) and %d fills (%d tries)", resident, rs.ScratchBytes, rs.ComposedBytes, rs.KVPoolBytes, streamed, mixed, rs.Slack, budget, streams, at.StreamFills, len(tries))
		*near = budget
		return []gpu.Option{gpu.WithBudget(sched.Bytes(budget)), width, uploadMisses()}
	case streamCache:
		e, k := int(m.Cfg.NExpert), int(m.Cfg.NExpertUsed)
		return []gpu.Option{gpu.WithConfig(func(c *gpu.Config) {
			c.StreamExperts, c.SpacePages = true, min(e, max(2*k, e/2))*mixtureBlocks(m)
		}), uploadMisses()}
	}
	return nil
}

// mixtureBlocks is how many of m's blocks hold a routed bank: what a stream
// arm has to stream.
func mixtureBlocks(m *model.Model) int {
	n := 0
	for li := range m.Cfg.NLayer {
		if _, b := m.BlockBytes(li); b > 0 {
			n++
		}
	}
	return n
}

// streamSelected fails t unless a run of arm a streamed its mixture blocks
// and with a cache filled a call of several rows at once.
func streamSelected(t *testing.T, st gpu.Stats, a streamArm) {
	t.Helper()
	switch {
	case st.StreamBlocks == 0 || st.StreamFills == 0:
		t.Fatalf("%d blocks placed streamed, %d fills: the configuration under test was not selected "+
			"(%d bytes used: scratch %d, composed %d, KV pool %d; %d declined (%s), %d page-ins, %d page-outs)",
			st.StreamBlocks, st.StreamFills, st.BudgetUsed, st.ScratchBytes, st.ComposedBytes, st.KVPoolBytes,
			st.Declined, st.DeclineWhy, st.PageIns, st.PageOuts)
	case a == streamCache && st.StreamRowFills == 0:
		t.Fatalf("no call of several rows filled its pages (%d fills)", st.StreamFills)
	case st.StreamPinned > 0 && st.StreamFromFrame == 0:
		// The card page-locks host memory (the halves are), and its frames
		// are that memory: a direct sheet staged through the halves was
		// read somewhere else.
		t.Fatalf("%d planes sent through the page-locked halves and none from the card's page-locked frames", st.StreamPinned)
	}
}

// q8Flip names the mixture blocks that pick other experts for the last of
// toks on the composed CPU's q8 forms than on its float forms over the same
// weights, "" where every block picks alike. A mixture's top-k is
// discontinuous, so a row whose selection the rounding flipped is excused,
// and only that one (hfQ8NMSE).
func q8Flip(t *testing.T, path string, page int, toks []int32) string {
	t.Helper()
	pick := func(io ...Option) []string {
		m, err := model.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		st := testInstance(t, m, len(toks)+1, io...)
		defer st.Close()
		sel := make([]string, m.Cfg.NLayer)
		for i, id := range toks {
			last := i == len(toks)-1
			st.Trace(func(l int, n string, v []float32) {
				if last && n == "moe_topk" {
					sel[l] = fmt.Sprint(v)
				}
			})
			if _, err := st.Forward(id); err != nil {
				t.Fatal(err)
			}
		}
		st.Trace(nil)
		return sel
	}
	q8 := pick(withKVPage(page))
	fl := pick(WithKVF16(false), withCPUFloat(), withKVPage(page))
	flipped := ""
	for l := range q8 {
		if q8[l] != fl[l] {
			flipped += fmt.Sprintf(" block %d float %s, q8 %s;", l, fl[l], q8[l])
		}
	}
	return flipped
}
