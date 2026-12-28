package gpu

import (
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/nn"
)

// TestANarrowedWidthFormsTheFoldedHeadsTakes: a head folded into a prompt's
// last chunk reads that chunk's last row through a row take formed at the
// reserved prompt width (takeRows). A head placed before a later block
// narrows that width (narrowReserved) formed its takes at the wider one, so
// once the width narrows every chunk width up to it must find its take
// formed: a step composes nothing, and a chunk that asks for one unformed
// fails the block.
//
// The violation, narrowReserved not forming the takes again: the take at
// the narrowed width is unformed, and on a V100 through Vulkan
// engine.TestBlocksPageOnTheListedCard failed its first paged budget with
// "the composed copy at 256 rows was not formed at placement".
func TestANarrowedWidthFormsTheFoldedHeadsTakes(t *testing.T) {
	const vocab = 512
	p := fakePlan()
	p.Vocab = vocab
	g, err := New([]Slot{{Dev: &fakeDev{}, Bytes: 1 << 40}}, WithDeviceTune(TuneOff), WithConfig(func(c *Config) { c.StepRows = 512 }))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(g.Close)
	d := g.devs[0]
	q4 := func(rows, k int) nn.Weight {
		return nn.Weight{T: quant.Q4_0, Data: make([]byte, rows*(k/32)*18), Rows: rows, K: k}
	}
	if !g.PrepLayer(0, p, denseWeights(p, q4)) {
		t.Fatalf("PrepLayer: %s", g.Err())
	}
	h := &nn.Head{
		Vectors: []nn.RoleVector{{Role: jlm.RoleOutputNorm, V: make([]float32, p.NEmbd)}},
		W:       q4(vocab, p.NEmbd),
		Logits:  make([]float32, vocab),
	}
	headGraphs(h, p, jlm.RoleOutput)
	if !g.PrepHead(h) {
		t.Fatalf("PrepHead: %s", g.Err())
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	hb := d.bs
	if hb == nil || hb.head == nil || !hb.head.ok || hb.p.NEmbd != hb.head.k {
		t.Fatal("the head is not folded into the prompt's last chunk: the gate would ask for no take")
	}
	taken := func(rows int) bool {
		gr := d.takeGraphs[hb.p.NEmbd]
		return gr != nil && d.served[servedKey{kind: nn.PartCopy, graph: gr, rows: d.takeRows(rows)}] != nil
	}
	wide := d.promptW
	if wide < 2*batchGrain || !taken(wide) {
		t.Fatalf("at placement: reserved width %d, its take formed %v: the gate needs a width that halves, and its take", wide, taken(wide))
	}
	if !d.narrowReserved("the gate's next block") {
		t.Fatalf("the reserved width of %d rows did not narrow: %s", wide, d.LastErr)
	}
	if d.promptW >= wide {
		t.Fatalf("the reserved width went from %d to %d rows: it did not narrow", wide, d.promptW)
	}
	for _, rows := range []int{1, batchGrain, d.promptW} {
		if !taken(rows) {
			t.Errorf("a chunk of %d rows at the reserved width of %d (from %d): its take at %d rows is not formed, and a step composes nothing", rows, d.promptW, wide, d.takeRows(rows))
		}
	}
	t.Logf("the reserved width narrowed from %d to %d rows, the head's takes formed at it", wide, d.promptW)
}
