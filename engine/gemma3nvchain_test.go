package engine

import (
	"encoding/json"
	"fmt"
	"os"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// openGemma3nV is the synth-gemma3nv fixture (scripts/gemma3nvisiongold.py)
// converted, its text model and its MobileNet-V5 picture input.
func openGemma3nV(t *testing.T) *model.Model {
	t.Helper()
	text, proj := testmodels.Path("synth-gemma3nv.gguf"), testmodels.Path("mmproj-synth-gemma3nv.gguf")
	if !sourcePresent(text, proj) {
		testmodels.Missing(t, "MODEL MISSING: %s and its mmproj (scripts/gemma3nvisiongold.py writes them) (RULE 11)", text)
	}
	m, err := model.Open(jlmOfPair(t, text, proj))
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// gemma3nvShapes is the golden's shape of each tap, channels then grid.
func gemma3nvShapes(t *testing.T) map[string][3]int {
	t.Helper()
	b, err := os.ReadFile(testmodels.Path("synth-gemma3nv.gold/shapes.json"))
	if err != nil {
		testmodels.Missing(t, "GOLDEN MISSING: %v (scripts/gemma3nvisiongold.py writes it)", err)
	}
	var s map[string][3]int
	if err := json.Unmarshal(b, &s); err != nil {
		t.Fatal(err)
	}
	return s
}

// TestGemma3nStatesItsChain holds Gemma 3n's stated MobileNet-V5 picture input to
// the reference's own shapes (the golden's taps, transformers' hooks on the
// stem and every block): the converter states each block as a program of its
// own (jlm.Statement.Chain) over the grid the block before it left, and the
// model's graphs write every block's rows and channels as the reference's
// block does; the head reads the last block and the last of the stage before
// it, and writes the 256 soft rows and the end-of-image marker's. The first
// block stated without its downsample is the violation: every block after it
// reads the wrong grid.
func TestGemma3nStatesItsChain(t *testing.T) {
	m := openGemma3nV(t)
	defer m.Close()
	want := gemma3nvShapes(t)
	tg := pixelGraphs(m)
	gsOf := tableOf(m, jlm.FrontInputPixels)
	D := int(outOf(m, jlm.FrontInputPixels))
	npix := int(blocksOf(m, jlm.FrontInputPixels))
	if !tg.Chain || len(tg.Blocks) != npix || len(tg.Blocks) == 0 {
		t.Fatalf("a chain of %d blocks (chained %v) for the run's %d", len(tg.Blocks), tg.Chain, npix)
	}
	e := tg.Classes[0].Entry[graph.PixRGBA8]
	ev := e.Values[e.Out[0]]
	if s := want["stem"]; ev.Rows != s[1]*s[2] || ev.Width != s[0] {
		t.Fatalf("the stem writes %d rows of %d, the reference %dx%d of %d", ev.Rows, ev.Width, s[1], s[2], s[0])
	}
	kinds := map[graph.OpKind]int{}
	for i, g := range tg.Blocks {
		o := g.Values[g.Out[0]]
		s, ok := want[fmt.Sprintf("blk%d", i)]
		if !ok {
			t.Fatalf("the golden has no block %d", i)
		}
		if o.Rows != s[1]*s[2] || o.Width != s[0] {
			t.Fatalf("block %d writes %d rows of %d, the reference %dx%d of %d", i, o.Rows, o.Width, s[1], s[2], s[0])
		}
		cg, err := graph.DecodeUnverified([]byte(gsOf.Block(i)), -1)
		if err != nil {
			t.Fatal(err)
		}
		for j := range cg.Ops {
			if k := cg.Ops[j].Kind; k == graph.OpUnfold || k == graph.OpRowsAttend {
				kinds[k]++
			}
		}
	}
	if tg.Out != 257 || tg.Fixed != 257 || tg.Head.Values[tg.Head.Out[0]].Width != D {
		t.Fatalf("the head writes %d rows (fixed %d) of %d, want 256 soft rows and the marker's of %d", tg.Out, tg.Fixed,
			tg.Head.Values[tg.Head.Out[0]].Width, D)
	}
	if len(tg.HeadFrom) != 1 {
		t.Fatalf("the head reads %d earlier blocks, want the last of the stage before the last", len(tg.HeadFrom))
	}
	from := tg.Blocks[tg.HeadFrom[0]]
	fo := from.Values[from.Out[0]]
	last := tg.Blocks[len(tg.Blocks)-1]
	lo := last.Values[last.Out[0]]
	t.Logf("%d blocks (%d edge residuals, %d attention), every one the reference's shape; the head fuses block %d's %d rows of %d "+
		"with the last's %d of %d into 257 rows of %d", len(tg.Blocks), kinds[graph.OpUnfold], kinds[graph.OpRowsAttend],
		tg.HeadFrom[0], fo.Rows, fo.Width, lo.Rows, lo.Width, D)
	if kinds[graph.OpUnfold] == 0 || kinds[graph.OpRowsAttend] == 0 {
		t.Fatal("the chain states no edge residual or no attention block")
	}
	if c := m.Container; c.Has(jlm.RoleStagePlace, 0, -1) || c.Has(jlm.RoleMarkerOffset, jlm.DenseBlock, -1) {
		t.Fatal("the container keeps the blocks' places or the hard tokens' offset, which the picture input holds")
	}

	// The violation: the first block stated without its downsample, in the
	// artefact the engine RUNS -- the stored graph. Perturbing the opcode
	// program beside it changes nothing.
	undo := storedEdit(t, func() string { return gsOf.Block(0) },
		func(v string) { gsOf.SetBlock(0, v) }, func(g *graph.Graph) int {
			for i := range g.Ops {
				o := &g.Ops[i]
				if o.Kind != graph.OpConv && o.Kind != graph.OpUnfold {
					continue
				}
				o.Attr.Stride = 1
				g.Values[o.Out[0]].Rows = g.Values[o.In[0]].Rows
				return 1
			}
			return 0
		})
	bad, err := m.BuildInput(jlm.FrontInputPixels)
	undo()
	if err == nil {
		g := bad.Blocks[0]
		o := g.Values[g.Out[0]]
		if s := want["blk0"]; o.Rows == s[1]*s[2] {
			t.Fatalf("VIOLATION: the first block without its downsample still writes the reference's %d rows", o.Rows)
		}
	}
	t.Logf("violation (the first block without its downsample): %v", err)
}
