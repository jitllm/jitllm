package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestALoadReadsEachByteOnce: a load reads every byte of the container's
// weights from the file once, however many devices it places them on. The
// model is opened as a server opens it -- its pages preloaded behind Open
// -- and placed at once, the placement racing the preload: every block on
// the CPU, every block and the head on one card, and the blocks split
// across two cards with the head on the second. A prompt and a few tokens
// follow. What the file served, past the payloads Open reads for itself,
// is held to the container's pages and its dense region: a card that read
// a page or the head again rather than copying what the host's frames hold
// reads past them. The mixtures of the one-space gates and a mixture with a
// prediction head.
func TestALoadReadsEachByteOnce(t *testing.T) {
	for _, name := range append(oneSpaceModels(), "synth-qwen35moe-hybrid-mtp.gguf") {
		t.Run(name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(name))
			t.Run("cpu", func(t *testing.T) { loadReadsOnce(t, path, "", "") })
			for _, spec := range testdevices.Specs("cuda:0") {
				t.Run(spec, func(t *testing.T) { loadReadsOnce(t, path, spec, "") })
			}
			t.Run("two cards", func(t *testing.T) {
				two := testdevices.Take(t, 2, "cuda:0,cuda:1")
				loadReadsOnce(t, path, two[0], two[1])
			})
		})
	}
}

func loadReadsOnce(t *testing.T, path, a, b string) {
	m, err := model.Open(path, model.WithPreload(4))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	f := m.Container
	opened := f.ReadBytes()
	weights := f.H.DenseLen
	for p := range f.NPages() {
		_, n := f.PageBounds(p)
		weights += n
	}
	prompt := []int32{2, 7, 11, 19, 23, 31, 37, 43}
	ids := []int32{1, 5, 9, 13}
	maxSeq := len(prompt) + len(ids) + 8
	var opts []Option
	dev := ""
	switch {
	case b != "":
		dev = a + "," + b
		nl := m.Cfg.NLayer
		up := map[int]Place{}
		for li := nl / 2; li < nl; li++ {
			up[li] = Place{On: b}
		}
		opts = append(opts, WithPlacement(Placement{Blocks: up, Rest: &Place{On: a}, Head: &Place{On: b}, Strict: true}))
	case a != "":
		dev = a
	}
	s := testInstance(t, m, maxSeq, append(opts, WithKVF16(false))...)
	defer s.Close()
	var g *gpu.GPU
	if dev != "" {
		g, err = openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil || g == nil {
			noDevice(t, dev, err)
		}
		defer g.Close()
		if b != "" {
			distinctCards(t, g)
		}
		if err := s.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		if st := g.Stats(); s.GPULayers() != m.Cfg.NLayer || !s.HeadOnDevice() {
			t.Fatalf("%d of %d blocks on %s, the head on it %v: the configuration under test was not selected (%s)",
				s.GPULayers(), m.Cfg.NLayer, dev, s.HeadOnDevice(), declinesOf(st))
		}
	}
	if err := s.fr.WaitPreload(); err != nil {
		t.Fatal(err)
	}
	if g != nil {
		settleWarm(g)
	}
	loaded := f.ReadBytes() - opened
	costRun(t, s, prompt, ids, nil)
	read := f.ReadBytes() - opened
	where := dev
	if where == "" {
		where = "cpu"
	}
	// What the cards copied out of the host's frames, which is the other way
	// a byte reaches a card: the file serves it once whichever card takes the
	// block, so a page read again out of the host's frames costs the same
	// memory traffic and the file's count cannot see it. The page part is
	// what a block owns; a dense entry is read by whoever binds it and
	// dropped again, so a model with a prediction head reads its head's
	// dense entries once per reader and the two cannot share one bound.
	var copied, copiedPages int64
	pages := weights - f.H.DenseLen
	if g != nil {
		copied, _ = g.HostSourced()
		copiedPages = g.HostSourcedPages()
	}
	t.Logf("%s: the weights are %d bytes (%d dense); the load read %d (%.4fx), with the tokens %d; "+
		"the cards copied %d from the host's frames, %d of it through a page (%.4fx of the pages' %d); Open read %d for itself",
		where, weights, f.H.DenseLen, loaded, float64(loaded)/float64(weights), read,
		copied, copiedPages, float64(copiedPages)/float64(max(pages, 1)), pages, opened)
	switch {
	case loaded < int64(weights)*9/10:
		t.Fatalf("the load read %d of the weights' %d bytes: the preload did not read the model", loaded, weights)
	case read > int64(weights):
		t.Fatalf("the file served %d bytes for weights of %d: a byte was read again", read, weights)
	case copiedPages > int64(pages):
		t.Fatalf("the cards copied %d bytes of pages out of the host's frames, the model's pages are %d: a page was "+
			"copied again (a page belongs to one block and a block lands on one card, so every card's page copies "+
			"together are the pages at most)", copiedPages, pages)
	}
}
