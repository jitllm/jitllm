package engine

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// picturesHoldOneBlocksHistory, an arm of TestKVIsHeldOnce, encodes a picture through picture inputs on
// the CPU device -- Qwen2-VL's, Qwen2.5-VL's windowed blocks, Qwen3-VL's
// tapped ones and PaddleOCR-VL's -- and holds the run to one block's history at a time: each
// block's pages go once its call is done (kvCache.Spent), so the most the
// run held is the control's history over its blocks. Every block of the run
// is one whose keys no later call reads (kvLayout.callOnly), and the control
// states none, keeping every block's pages; the rows of the two arms are the
// same bits.
func picturesHoldOneBlocksHistory(t *testing.T) {
	for _, name := range []string{"synth-qwen2vl", "synth-qwen25vl", "synth-qwen3vl", "synth-paddleocrvl"} {
		t.Run(name, func(t *testing.T) {
			m, g, opts := openQVLPictures(t, name)
			t.Cleanup(func() { m.Close() })
			img := rgbPicture(g.Image.RGB, g.Image.W, g.Image.H)
			encode := func(spent bool) ([]float32, *kvCache) {
				s := testInstance(t, m, 64, opts...)
				t.Cleanup(func() { s.Close() })
				if inputOf(s, jlm.FrontInputPixels) == nil || inputOf(s, jlm.FrontInputPixels).kv == nil {
					t.Fatalf("the instance holds no picture input: %v", readyOf(s, jlm.FrontInputPixels))
				}
				rt := inputOf(s, jlm.FrontInputPixels)
				kv := rt.kv
				for li := rt.frame.lo; li < rt.frame.hi; li++ {
					if li >= len(kv.kvl.callOnly) || !kv.kvl.callOnly[li] {
						t.Fatalf("the run's block %d keeps its keys past its call", li-rt.frame.lo)
					}
				}
				if !spent {
					kv.kvl.callOnly = nil
				}
				kv.measure = true
				rows, err := testEncodePicture(s, img)
				if err != nil {
					t.Fatal(err)
				}
				return slices.Clone(rows), kv
			}
			rows, kv := encode(true)
			ctl, ckv := encode(false)
			nb := len(pixelGraphs(m).Blocks)
			held := ckv.peak
			if held == 0 || nb < 2 {
				t.Fatalf("the control's %d blocks a picture runs through hold %d bytes of history: the gate sees nothing", nb, held)
			}
			if !slices.Equal(rows, ctl) {
				t.Fatal("the picture input's rows differ from the control's, which keeps every block's history")
			}
			if kv.peak == 0 || kv.peak*uint64(nb) > held {
				t.Fatalf("the run held at most %d bytes, past one of %d blocks' share of the control's %d",
					kv.peak, nb, held)
			}
			t.Logf("%d blocks: at most %d bytes of history held, the control %d", nb, kv.peak, held)
		})
	}
}

// TestBlocksAttendAsTheirGraphsState: whether a block whose rows are a
// span's runs whole (nn.LayerPlan.NonCausal) is its graph's: every block of
// the input reading pixels attends both ways and runs whole, and one whose
// attention is stated causal does not.
func TestBlocksAttendAsTheirGraphsState(t *testing.T) {
	m, _, opts := openQVLPictures(t, "synth-qwen2vl")
	defer m.Close()
	s := testInstance(t, m, 64, opts...)
	defer s.Close()
	r := inputOf(s, jlm.FrontInputPixels)
	if r == nil || r.frame.hi <= r.frame.lo {
		t.Fatalf("the instance holds no blocks past the history: %v", readyOf(s, jlm.FrontInputPixels))
	}
	for li := r.frame.lo; li < r.frame.hi; li++ {
		if !s.planFor(li).NonCausal {
			t.Fatalf("the run's block %d, which attends both ways, does not run whole", li-r.frame.lo)
		}
	}
	g := m.Composing().BlockGraph(r.frame.lo)
	at := slices.IndexFunc(g.Ops, func(o graph.Op) bool { return o.Kind == graph.OpAttend })
	if at < 0 || !g.Ops[at].Attr.Bidir {
		t.Fatal("VIOLATION: the input's first block states no two-way attention to make causal")
	}
	g.Ops[at].Attr.Bidir = false
	defer func() { g.Ops[at].Attr.Bidir = true }()
	if s.planFor(r.frame.lo).NonCausal {
		t.Fatal("a block of the run whose attention is stated causal runs whole")
	}
	if !s.planFor(r.frame.lo + 1).NonCausal {
		t.Fatal("making one block causal changed another's")
	}
}
