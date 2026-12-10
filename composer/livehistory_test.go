package composer_test

import (
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestPromptScratchFollowsTheLiveHistory forms a prompt's block of 512
// rows of one sequence on a device of a V100's CUDA statement at a model's
// whole context, and holds the scratch its kernels bind within 2 GiB of the
// card's 16 GB: an attention over its history (the control: the flash form
// keeps no row's scores), a pooled selection with the attention over what
// it keeps at Qwen3.8-Flash-Next's geometry (24 heads over 2, 256 wide, 4
// indexer heads of 128, blocks of 4, 512 kept, 262144 positions), and a
// selection of single positions at DeepSeek V3.2's indexer (64 heads of
// 128, 2048 kept, 163840 positions). A scratch sized by the formed bound
// rather than the live history -- a row's pooled keys of every block the
// context could hold, a row's dots with every position -- is a block the
// card refuses at the default context, whatever the prompt.
func TestPromptScratchFollowsTheLiveHistory(t *testing.T) {
	v100 := composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, ExactDiv: true, Regs: 32,
		Matrix: [3]int{16, 16, 16}, Fragment: ir.MMAVolta(), HalfPairs: true, VectorLoads: true, Shared: 96 << 10, Buffers: 32}
	hist := composer.History{Keys: composer.Pool{ByDim: true}, Values: composer.Pool{Half: true}}
	for _, arm := range []struct {
		name string
		g    *graph.Graph
		keys int
	}{
		{"attention", attentionOnly(), 262144},
		{"pooled-selection", pooledSelection(), 262144},
		{"position-selection", positionSelection(), 163840},
	} {
		_, codes, err := composer.Default().Form(composer.Request{Graph: arm.g, History: hist,
			Step: composer.Step{Rows: 512, Page: 64, Keys: arm.keys, Seqs: 1}, Device: v100})
		if err != nil {
			t.Fatal(err)
		}
		held := map[composer.Operand]int64{}
		for _, c := range codes {
			for _, b := range c.Binds {
				if b.Operand.Kind == composer.OperandScratch {
					held[b.Operand] = max(held[b.Operand], b.Bytes)
				}
			}
		}
		var scratch, most int64
		var largest composer.Operand
		for o, n := range held {
			scratch += n
			if n > most {
				most, largest = n, o
			}
		}
		t.Logf("%s: %d codes bind %d bytes of scratch at 512 rows over %d keys, the largest %s's %d", arm.name, len(codes), scratch, arm.keys, largest.Name, most)
		if len(codes) == 0 {
			t.Fatalf("%s: no code formed", arm.name)
		}
		if scratch > 2<<30 {
			t.Errorf("%s: a prompt's block of 512 rows over %d keys binds %d bytes of scratch, %s %d of them: past 2 GiB of a 16 GB card",
				arm.name, arm.keys, scratch, largest.Name, most)
		}
	}
}

func attentionOnly() *graph.Graph {
	b := graph.New()
	w := 2 * 256
	k, v := b.In("k", w), b.In("v", w)
	h := b.KVAppend(k, v, 0)
	q := b.In("q", 24*256)
	b.Out(b.Attend(q, h, graph.Attrs{NHead: 24, NKVHead: 2, HeadDim: 256, Scale: 0.0625}))
	return b.G
}

func pooledSelection() *graph.Graph {
	h, kvh, dk, hi, di := 24, 2, 256, 4, 128
	w := kvh*dk + 256
	b := graph.New()
	k, v := b.In("k", w), b.In("v", w)
	hist := graph.StateRef{State: graph.StateKV, Version: b.KVAppend(k, v, 0)}
	sa := graph.Attrs{NHead: hi, NKVHead: 1, HeadDim: di, Offset: kvh * dk, Width: w, Span: 4, TopK: 512,
		Fn: graph.MapMax, Eps: 1e-6, NRot: 64, Base: 10000, Layout: graph.RopeNeox}
	iq := b.In("iq", hi*di)
	sel := b.SelectPooled(iq, hist, sa, jlm.RoleIdxKNorm)
	q := b.In("q", h*dk)
	b.Out(b.AttendSelected(q, hist, sel, graph.Attrs{NHead: h, NKVHead: kvh, HeadDim: dk, Scale: 0.0625, Width: w}))
	return b.G
}

func positionSelection() *graph.Graph {
	h, kvh, dk, hi, di := 16, 1, 128, 64, 128
	w := kvh*dk + di
	b := graph.New()
	k, v := b.In("k", w), b.In("v", w)
	hist := graph.StateRef{State: graph.StateKV, Version: b.KVAppend(k, v, 0)}
	sa := graph.Attrs{NHead: hi, NKVHead: 1, HeadDim: di, Offset: kvh * dk, Width: w, Span: 1, TopK: 2048, Fn: graph.MapMax}
	iq := b.In("iq", hi*di)
	sel := b.Select(iq, hist, sa, b.In("iw", hi))
	q := b.In("q", h*dk)
	b.Out(b.AttendSelected(q, hist, sel, graph.Attrs{NHead: h, NKVHead: kvh, HeadDim: dk, Scale: 0.0884, Width: w}))
	return b.G
}
