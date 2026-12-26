package engine

import (
	"fmt"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestAWindowedPromptRunsPastItsWindowInChunks prefills a prompt in two
// calls, the second starting past a windowed layer's window and a page, each
// call wider than one submission. A card whose experts stream through its
// page space runs such a call a block at a time, every piece of it through a
// block before the next block starts at the call's first row again; a piece's
// pages are taken, and released behind its window, in every block the
// session holds there, so a block the call had yet to run once found its
// window at the call's first row released by an earlier block's later pieces
// ("reads position 4096's window from page 15, released behind it"). Every
// block slides, so a block runs after another.
//
// The arms: every block on the CPU (the reference), half of them on the card
// and every one there, the experts streamed (a block at a time) and resident
// (a piece through every block). Each arm's last prompt logits and a few
// tokens after are held coherent with the CPU's, the card must release pages
// behind the window, and a streamed arm with every block placed must have
// run its second call a block at a time.
func TestAWindowedPromptRunsPastItsWindowInChunks(t *testing.T) {
	m, err := model.Open(jlmOf(t, testmodels.Path("synth-gptoss.gguf")))
	if err != nil {
		testmodels.Missing(t, "model not present: %v -- this gate proved nothing", err)
	}
	defer m.Close()
	nl := m.Cfg.NLayer
	const win, page, gen = 40, 64, 4
	// A period longer than the model: every block slides.
	defer jlmMut(m, func(c *jlm.Config) { c.SWAWindow, c.SWAPeriod, c.Windows = win, uint32(nl+1), nil })()
	for li := range nl {
		if w, _ := windowAt(m, li); w != win {
			t.Fatalf("block %d states a window of %d, not the %d restated: the gate would run another model", li, w, win)
		}
	}
	first, second := 600, 1100
	if first <= win+page {
		t.Fatalf("the second call starts at %d, inside the window and a page (%d)", first, win+page)
	}
	ids := make([]int32, first+second)
	for i := range ids {
		ids[i] = int32(3 + (i*13)%97)
	}
	maxSeq := len(ids) + gen + 8
	if maxSeq > m.Cfg.NCtx {
		t.Fatalf("the model's context of %d holds no %d positions", m.Cfg.NCtx, maxSeq)
	}
	type arm struct {
		placed  int
		experts bool // streamed through the card's page space
	}
	run := func(g *gpu.GPU, a arm) (out [][]float32, wide int, err error) {
		var opts []Option
		if a.experts {
			opts = append(opts, WithExperts("card"))
		}
		s := testInstance(t, m, maxSeq, opts...)
		defer s.Close()
		if g != nil {
			s.SetDeviceFallback(false)
			if err := s.SetDeviceLayers(g, a.placed); err != nil {
				t.Fatal(err)
			}
			if n := s.GPULayers(); n != a.placed {
				t.Fatalf("%d of %d blocks placed, want %d: %v", n, nl, a.placed, s.DeviceDeclines())
			}
		}
		if _, err := s.Prefill(ids[:first]); err != nil {
			return nil, 0, fmt.Errorf("the first %d rows: %w", first, err)
		}
		before := 0
		if g != nil {
			before = g.Stats().BlockPieces
		}
		lg, err := s.Prefill(ids[first:])
		if err != nil {
			return nil, 0, fmt.Errorf("the %d rows from %d: %w", second, first, err)
		}
		if g != nil {
			wide = g.Stats().BlockPieces - before
		}
		out = [][]float32{append([]float32(nil), lg...)}
		for range gen {
			if lg, err = s.Forward(int32(argmaxID(lg))); err != nil {
				return out, wide, err
			}
			out = append(out, append([]float32(nil), lg...))
		}
		if g != nil && s.GPULayers() != a.placed {
			return out, wide, fmt.Errorf("%d of the %d placed blocks are on the card after the prompt (%q)", s.GPULayers(), a.placed, g.Err())
		}
		return out, wide, nil
	}
	host, _, err := run(nil, arm{})
	if err != nil {
		t.Fatalf("the CPU: %v", err)
	}
	e := int(m.Cfg.NExpert)
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			for _, a := range []arm{{nl / 2, false}, {nl / 2, true}, {nl, false}, {nl, true}} {
				t.Run(fmt.Sprintf("%d-of-%d/streamed-experts=%v", a.placed, nl, a.experts), func(t *testing.T) {
					cfg := func(c *gpu.Config) {
						c.KVPage = page
						if a.experts {
							c.StreamExperts, c.SpacePages = true, e
						}
					}
					g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff),
						gpu.WithConfig(cfg)}, testTierOpts(t)...)...)
					if err != nil || g == nil {
						noDevice(t, dev, err)
					}
					defer g.Close()
					r0 := g.Stats().KVWindowReleased
					got, wide, err := run(g, a)
					if err != nil {
						t.Fatalf("window %d, page %d: %v", win, page, err)
					}
					rel := g.Stats().KVWindowReleased - r0
					t.Logf("%d page(s) released behind the window; the second call ran %d piece(s) a block at a time", rel, wide)
					if rel == 0 {
						t.Fatal("the card released no page behind the window: the prompt never outgrew it, so the gate held nothing")
					}
					if a.experts && a.placed == nl && wide == 0 {
						t.Fatal("the second call ran no piece a block at a time: the path under test was not selected")
					}
					for i := range host {
						if nmse, ok := coherentWithTheHost(host[i], got[i]); !ok {
							t.Fatalf("step %d: NMSE %.2e, argmax %d against the CPU's %d", i, nmse, argmaxID(got[i]), argmaxID(host[i]))
						}
					}
				})
			}
		})
	}
}
