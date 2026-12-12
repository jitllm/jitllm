package engine

import (
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestStreamedExpertsComeFromTheHost: a card streaming a mixture's experts
// through a page space too small for them reads each expert page from the
// host's frames, which keep what the card streams while their budget has
// room (jlm.Frames.SetSource): a miss is a copy from host memory, never a
// read of the file, and the host holds each expert page once -- for the
// card and for the misses the host runs itself (hostMisses) alike.
// synth-hf-ergo and the mixed-format Qwen3 mixture, every block on the
// card, a space of one selection a block, the misses priced to the host and
// to the card in turn, under two page budgets:
//
//   - holds: every page with room to spare. Once the warm read behind
//     placement has settled and a prompt and sixteen tokens have run, eight
//     more tokens read no expert page from the file: the card's frames read
//     nothing (ChunksIn), and the host holds every expert page, none of them
//     also in the card's frames. What the file serves them is a block's
//     first miss run on the host, which reads the chunks of the block's own
//     page the host's share needs (the host let the page go when the card
//     took the block): a read with no such page newly in the host fails.
//   - part: half the expert pages. The pages the host has no room for are
//     read from the file, and the answer is the same: each token's logits
//     bit-equal to the holds arm's, and within the card's band of the CPU's
//     with the same greedy ids.
//
// VIOLATION SIGNATURE. The card's frames reading the file themselves and
// holding the streamed banks (main before this gate): with the misses run
// on the host, the host's budget left after the card's banks cannot hold
// the pages the host reads, so the measured tokens read the file, and the
// pages the host read are held twice.
func TestStreamedExpertsComeFromTheHost(t *testing.T) {
	for _, name := range oneSpaceModels() {
		t.Run(name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(name))
			for _, spec := range testdevices.Specs("cuda:0") {
				t.Run(spec, func(t *testing.T) { hostExperts(t, path, spec, name == mixedSpaceModel) })
			}
		})
	}
}

// real says the fixture is a real checkpoint, whose teacher-forced tokens
// can tie within the card's band of the CPU: there the card is held to the
// band and not the id.
func hostExperts(t *testing.T, path, spec string, real bool) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	f := m.Container
	nb := int(f.H.NBlocks) + int(f.H.NVisBlocks)
	var total, experts uint64
	for p := range f.NPages() {
		_, n := f.PageBounds(p)
		total += n
		if p >= nb {
			experts += n
		}
	}
	if experts == 0 {
		t.Fatal("the fixture has no expert pages: nothing streams through the host")
	}
	prompt := []int32{2, 7, 11, 19, 23, 31, 37, 43, 47, 53, 59, 61}
	warm := []int32{1, 5, 9, 13, 17, 21, 25, 29, 4, 6, 10, 12, 15, 16, 18, 20}
	meas := []int32{3, 8, 14, 22, 27, 33, 40, 45}
	ids := append(append([]int32(nil), warm...), meas...)
	maxSeq := len(prompt) + len(ids) + 8
	cpu := func() costLogits {
		s := testInstance(t, m, maxSeq, WithKVF16(false))
		defer s.Close()
		return costRun(t, s, prompt, ids, nil)
	}()
	type budget struct {
		name  string
		bytes uint64
		holds bool
	}
	for _, rate := range []struct {
		name string
		opt  gpu.Option
	}{{"host-cheaper", hostMisses()}, {"upload-cheaper", uploadMisses()}} {
		t.Run(rate.name, func(t *testing.T) {
			var holds costLogits
			for _, b := range []budget{{"holds", total + total/4, true}, {"part", experts / 2, false}} {
				t.Run(b.name, func(t *testing.T) {
					got := hostExpertsArm(t, m, spec, rate.opt, b.bytes, b.holds, maxSeq, prompt, warm, meas)
					checkCardLogits(t, got, cpu, !real)
					if b.holds {
						holds = got
						return
					}
					if holds.pre == nil {
						t.Fatal("the holds arm did not run: nothing to hold the part arm to")
					}
					for p := range got.toks {
						for i := range got.toks[p] {
							if got.toks[p][i] != holds.toks[p][i] {
								t.Fatalf("token %d logit %d: %v with half the experts held, %v with every one", p, i, got.toks[p][i], holds.toks[p][i])
							}
						}
					}
				})
			}
		})
	}
}

// hostExpertsArm runs prompt, warm and meas teacher-forced on an instance of
// page budget bytes with every block on the card streaming its experts, and
// holds the arm to what its budget promises (TestStreamedExpertsComeFromTheHost).
func hostExpertsArm(t *testing.T, m *model.Model, spec string, rate gpu.Option, bytes uint64, holds bool, maxSeq int, prompt, warm, meas []int32) costLogits {
	t.Helper()
	g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec), rate}, streamedSpace(splitSlots(m))...)...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	s := testInstance(t, m, maxSeq, WithKVF16(false), WithPageBudget(sched.Bytes(bytes)))
	defer s.Close()
	if err := s.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	mix := mixtureBlocks(m)
	if st := g.Stats(); s.GPULayers() != m.Cfg.NLayer || st.Streaming != mix || st.SpaceBlocks != mix {
		t.Fatalf("%d of %d blocks on %s, %d of %d mixture blocks streaming, %d in the space: the configuration under test was not selected (%s)",
			s.GPULayers(), m.Cfg.NLayer, spec, st.Streaming, mix, st.SpaceBlocks, declinesOf(st))
	}
	settleWarm(g)
	f := m.Container
	r := costRun(t, s, prompt, warm, nil)
	card := g.FramesOf(spec, f)
	if card == nil {
		t.Fatalf("%s holds no frames over the model: its experts were never streamed", spec)
	}
	nb := int(f.H.NBlocks) + int(f.H.NVisBlocks)
	had := make([]bool, nb)
	for p := range had {
		had[p] = s.fr.Resident(p)
	}
	reads, paged, cardIn := f.Reads(), f.PagedBytes(), card.ChunksIn()
	for _, id := range meas {
		l, err := s.Forward(id)
		if err != nil {
			t.Fatal(err)
		}
		r.toks = append(r.toks, append([]float32(nil), l...))
	}
	dReads, dPaged, dCard := f.Reads()-reads, f.PagedBytes()-paged, card.ChunksIn()-cardIn
	st := g.Stats()
	copied, handed := g.HostSourced()
	var touched int
	for p := range had {
		if !had[p] && s.fr.Resident(p) {
			touched++
		}
	}
	var host, twice int
	for p := nb; p < f.NPages(); p++ {
		h := s.fr.Resident(p)
		if h {
			host++
		}
		if h && card.Resident(p) {
			twice++
		}
	}
	t.Logf("%d misses, %d hits, %d on the host; the measured tokens read the file %d time(s), %d bytes, %d chunk(s) of it into the card's frames, %d block page(s) the host had let go; %d bytes copied from the host's frames, %d handed to them; %d of %d expert pages on the host, %d also in the card's frames",
		st.StreamCacheMisses, st.StreamCacheHits, st.MissHosted[0]+st.MissHosted[1], dReads, dPaged, dCard, touched, copied, handed, host, f.NPages()-nb, twice)
	if st.StreamCacheMisses == 0 {
		t.Fatal("no miss: the space was never short of a page, so nothing streamed")
	}
	if !holds {
		return r
	}
	switch {
	case dCard != 0:
		t.Fatalf("with a budget that holds every page, the card's frames read %d chunk(s) from the file in the measured tokens: a miss is a disk read", dCard)
	case dReads != 0 && touched == 0:
		t.Fatalf("with a budget that holds every page, the measured tokens read the file %d time(s), %d bytes, and no block page the host had let go", dReads, dPaged)
	case twice != 0:
		t.Fatalf("%d expert page(s) held by both the host's frames and the card's: the host holds the experts twice", twice)
	case host != f.NPages()-nb:
		t.Fatalf("%d of %d expert pages on the host with room for every one: the host did not keep what the card streams", host, f.NPages()-nb)
	}
	return r
}

// settleWarm waits for the warm read behind placement to stop reading.
func settleWarm(g *gpu.GPU) {
	last, still := -1, 0
	for range 300 {
		n := g.Stats().StreamWarmed
		if n == last {
			if still++; still == 5 {
				return
			}
		} else {
			last, still = n, 0
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// checkCardLogits holds a card's prompt and teacher-forced logits to the
// CPU's: within the card's band, and with ids the same greedy ids.
func checkCardLogits(t *testing.T, got, cpu costLogits, ids bool) {
	t.Helper()
	if gid, cid := Greedy(got.pre), Greedy(cpu.pre); ids && gid != cid {
		t.Fatalf("the prompt: the card's greedy id %d, the CPU's %d", gid, cid)
	}
	if e := logitNMSE(got.pre, cpu.pre); !(e <= cardBand) {
		t.Fatalf("the prompt: the card's logits %.3e NMSE from the CPU's (bound %.0e)", e, cardBand)
	}
	if len(got.toks) != len(cpu.toks) {
		t.Fatalf("%d tokens run, the CPU %d", len(got.toks), len(cpu.toks))
	}
	for p := range got.toks {
		if gid, cid := Greedy(got.toks[p]), Greedy(cpu.toks[p]); ids && gid != cid {
			t.Fatalf("token %d: the card's greedy id %d, the CPU's %d", p, gid, cid)
		}
		if e := logitNMSE(got.toks[p], cpu.toks[p]); !(e <= cardBand) {
			t.Fatalf("token %d: the card's logits %.3e NMSE from the CPU's (bound %.0e)", p, e, cardBand)
		}
	}
}

// TestPlacementReadsEachPageOnce: a model preloaded into the host's frames
// and placed on a card that streams its experts reads each page of its
// container from the file once. The card's frames copy every page the host
// holds -- a placed block's page at its offer, the streamed banks' pages at
// the warm read behind placement and at every miss -- rather than read it
// again (jlm.Frames.SetSource). The two fixtures of the one-space gates,
// every block on the card, the experts streamed through a space of one
// selection a block, the preload waited for before the placement; once the
// placement and the warm read behind it have settled, the file's paged
// bytes (jlm.File.PagedBytes, every frames' fills) are at most its pages'
// bytes, each rounded up to the fill chunk. A prompt and eight tokens then
// run, so the copies are read by a forward.
//
// VIOLATION SIGNATURE. The card's frames reading the file themselves (main
// before this gate): the offers read the placed blocks' pages a second time
// and the warm read every streamed bank a second time, well past the pages'
// bytes.
func TestPlacementReadsEachPageOnce(t *testing.T) {
	for _, name := range oneSpaceModels() {
		t.Run(name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(name))
			for _, spec := range testdevices.Specs("cuda:0") {
				t.Run(spec, func(t *testing.T) { placementReadsOnce(t, path, spec) })
			}
		})
	}
}

func placementReadsOnce(t *testing.T, path, spec string) {
	m, err := model.Open(path, model.WithPreload(4))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	f := m.Container
	var pages uint64
	cs := f.H.Chunk
	for p := range f.NPages() {
		_, n := f.PageBounds(p)
		pages += (n + cs - 1) / cs * cs
	}
	prompt := []int32{2, 7, 11, 19, 23, 31, 37, 43, 47, 53, 59, 61}
	ids := []int32{1, 5, 9, 13, 17, 21, 25, 29}
	s := testInstance(t, m, len(prompt)+len(ids)+8, WithKVF16(false))
	defer s.Close()
	if err := s.fr.WaitPreload(); err != nil {
		t.Fatal(err)
	}
	preloaded := f.PagedBytes()
	g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec)}, streamedSpace(splitSlots(m))...)...)
	if err != nil || g == nil {
		noDevice(t, spec, err)
	}
	defer g.Close()
	if err := s.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	mix := mixtureBlocks(m)
	if st := g.Stats(); s.GPULayers() != m.Cfg.NLayer || st.Streaming != mix {
		t.Fatalf("%d of %d blocks on %s, %d of %d mixture blocks streaming: the configuration under test was not selected (%s)",
			s.GPULayers(), m.Cfg.NLayer, spec, st.Streaming, mix, declinesOf(st))
	}
	settleWarm(g)
	read := f.PagedBytes()
	costRun(t, s, prompt, ids, nil)
	copied, _ := g.HostSourced()
	t.Logf("the pages are %d bytes; the preload read %d, and with the placement and the warm read the file was read for %d, with the tokens %d; the card copied %d from the host's frames",
		pages, preloaded, read, f.PagedBytes(), copied)
	switch {
	case preloaded < pages*9/10:
		t.Fatalf("the preload read %d of the pages' %d bytes: the host did not hold the model before the placement", preloaded, pages)
	case read > pages:
		t.Fatalf("the placement read the file for %d bytes, its pages are %d: the card read again what the host held", read, pages)
	}
}
