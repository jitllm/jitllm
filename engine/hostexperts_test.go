package engine

import (
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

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
	var copied int64
	if card := g.FramesOf(spec, f); card != nil {
		copied = card.Sourced()
	}
	t.Logf("the pages are %d bytes; the preload read %d, and with the placement and the warm read the file was read for %d, with the tokens %d; the card copied %d from the host's frames",
		pages, preloaded, read, f.PagedBytes(), copied)
	switch {
	case preloaded < pages*9/10:
		t.Fatalf("the preload read %d of the pages' %d bytes: the host did not hold the model before the placement", preloaded, pages)
	case read > pages:
		t.Fatalf("the placement read the file for %d bytes, its pages are %d: the card read again what the host held", read, pages)
	}
}
