package composer_test

import (
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestPromptScratchFollowsTheLiveHistory forms a prompt's block of 512
// rows on a device of a V100's CUDA statement at a model's whole context,
// and holds the scratch its kernels bind within 2 GiB of the card's 16 GB:
// an attention over its history (the control: the flash form keeps no
// row's scores), a pooled selection with the attention over what it keeps
// at Qwen3.8-Flash-Next's geometry (24 heads over 2, 256 wide, 4 indexer
// heads of 128, blocks of 4, 512 kept, 262144 positions), its pooled keys
// a history of their own, and a selection of single positions at DeepSeek
// V3.2's indexer (64 heads of 128, 2048 kept, 163840 positions). Each is
// formed for rows of one sequence, for rows each of a sequence of its own
// (Seqs 0), and over a history read in passes as the tier reads one (a
// pass's dots a 64 MiB plane), where the running block scores' two sides
// (sel.in, sel.out) count beside the scratch. A
// scratch sized by the formed bound rather than the live history -- a
// row's pooled keys of every block the context could hold, a row's dots
// with every position -- is a block the card refuses at the default
// context, whatever the prompt.
func TestPromptScratchFollowsTheLiveHistory(t *testing.T) {
	v100 := composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, ExactDiv: true, Regs: 32,
		Matrix: [3]int{16, 16, 16}, Fragment: ir.MMAVolta(), HalfPairs: true, VectorLoads: true, Shared: 96 << 10, GroupShared: 96 << 10, Buffers: 32}
	for _, arm := range []struct {
		name        string
		g           *graph.Graph
		keys        int
		more        []composer.History
		span, group int
	}{
		{"attention", attentionOnly(), 262144, nil, 0, 0},
		{"pooled-selection", pooledSelection(), 262144, []composer.History{{ValuesInKeys: true, Period: 4}}, 4, 1},
		{"position-selection", positionSelection(), 163840, nil, 1, 1},
	} {
		for _, step := range []struct {
			name   string
			seqs   int
			passes bool
		}{{"one-sequence", 1, false}, {"sequences", 0, false}, {"passes", 1, true}} {
			reg, st := composer.Default(), composer.Step{Rows: 512, Page: 64, Keys: arm.keys, Seqs: step.seqs}
			if step.passes {
				heads := 0
				for _, o := range arm.g.Ops {
					if o.Kind == graph.OpAttend {
						heads = max(heads, o.Attr.NHead)
					}
				}
				reg, st.Keys, st.Context = reg.ForPasses(composer.DeviceGPU), max((64<<20)/4/(st.Rows*heads)/st.Page, 1)*st.Page, arm.keys
			}
			hist := composer.History{Keys: composer.Pool{ByDim: true}, Values: composer.Pool{Half: true}, Passes: step.passes}
			_, codes, err := reg.Form(composer.Request{Graph: arm.g, History: hist, More: arm.more, Step: st, Device: v100})
			if err != nil {
				t.Fatalf("%s/%s: %v", arm.name, step.name, err)
			}
			// A selection read in passes folds into running block scores the
			// tier holds two sides of (selBufs), each as wide as the form
			// binds it.
			held, sel := map[composer.Operand]int64{}, int64(0)
			for _, c := range codes {
				for _, b := range c.Binds {
					switch o := b.Operand; {
					case o.Kind == composer.OperandScratch:
						held[o] = max(held[o], b.Bytes)
					case o.Kind == composer.OperandTable && o.Table == composer.TableSelOut:
						sel = max(sel, b.Bytes)
					}
				}
			}
			scratch, most := 2*sel, int64(0)
			var largest composer.Operand
			for o, n := range held {
				scratch += n
				if n > most {
					most, largest = n, o
				}
			}
			t.Logf("%s/%s: %d codes bind %d bytes of scratch at 512 rows over %d keys (%d of running scores), the largest %s's %d",
				arm.name, step.name, len(codes), scratch, arm.keys, 2*sel, largest.Name, most)
			// Every scratch operand by size, so a reader can see which buffer
			// the bound is spent on rather than only the largest one.
			type ob struct {
				n int64
				o composer.Operand
			}
			obs := make([]ob, 0, len(held))
			for o, n := range held {
				obs = append(obs, ob{n, o})
			}
			slices.SortFunc(obs, func(a, b ob) int { return int(b.n - a.n) })
			for i, x := range obs {
				if i >= 6 {
					break
				}
				t.Logf("    %-28s %12d bytes", x.o.Name, x.n)
			}
			// What an arena that shared scratch by liveness would hold: the
			// card gives every distinct scratch operand a buffer of its own
			// for the life of the form (gpu/served.go, "Sized by the widest
			// binding of the operand"), so the sum above is what a form
			// costs. An operand's live range is the first code that binds
			// it to the last, and the arena's bound is the most bytes live
			// at any one code. Reported, not bounded: a bound would assert
			// today's code order.
			type span struct{ first, last int }
			at := map[composer.Operand]span{}
			for i, c := range codes {
				for _, b := range c.Binds {
					if b.Operand.Kind != composer.OperandScratch {
						continue
					}
					if sp, ok := at[b.Operand]; ok {
						at[b.Operand] = span{sp.first, i}
					} else {
						at[b.Operand] = span{i, i}
					}
				}
			}
			arena := int64(0)
			for i := range codes {
				n := int64(0)
				for o, sp := range at {
					if sp.first <= i && i <= sp.last {
						n += held[o]
					}
				}
				arena = max(arena, n)
			}
			if scratch > 0 {
				t.Logf("    %-28s %12d bytes live at once, %.0f%% of the %d bound",
					"[liveness arena]", arena, 100*float64(arena)/float64(scratch), scratch)
			}
			// Every buffer a selection binds holds an element a BLOCK of its
			// span, never one an attended position. The keep verdict an
			// attention reads is one a block and nothing expands it: at a
			// 1,048,576 context a 512-row prompt bound 2 GiB for the
			// expansion where the verdict is 512 MiB, 44% of the
			// selection's whole scratch for a buffer holding the same
			// answer. The attention reads the verdict at the key's own
			// position instead (decompose_attend.go, keptOf). A span of one
			// keeps a verdict a position, so this says nothing there.
			if arm.span > 0 {
				blocks := int64((arm.keys + arm.span - 1) / arm.span)
				want, seen := int64(st.Rows)*int64(arm.group)*blocks*4, int64(-1)
				for o, n := range held {
					if strings.HasSuffix(o.Name, ".mask") {
						t.Errorf("%s/%s: the selection binds %s at %d bytes, one element an attended position, "+
							"where the verdict it repeats is one a block of %d", arm.name, step.name, o.Name, n, arm.span)
					}
					if strings.HasSuffix(o.Name, ".kept") {
						seen = n
					}
				}
				if seen != want {
					t.Errorf("%s/%s: the keep verdict binds %d bytes, not the %d of one element a block of %d over %d keys",
						arm.name, step.name, seen, want, arm.span, arm.keys)
				}
			}
			if len(codes) == 0 {
				t.Fatalf("%s/%s: no code formed", arm.name, step.name)
			}
			if scratch > 2<<30 {
				t.Errorf("%s/%s: a prompt's block of 512 rows over %d keys binds %d bytes of scratch, %s %d of them: past 2 GiB of a 16 GB card",
					arm.name, step.name, arm.keys, scratch, largest.Name, most)
			}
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
	sa := graph.Attrs{NHead: hi, NKVHead: 1, HeadDim: di, Offset: kvh * dk, Width: w, Span: 4, TopK: 512, Fn: graph.MapMax}
	pa := sa
	pa.Eps, pa.NRot, pa.Base, pa.Layout = 1e-6, 64, 10000, graph.RopeNeox
	ents := b.PoolKeys(hist, 1, 0, pa, jlm.RoleIdxKNorm)
	iq := b.In("iq", hi*di)
	sel := b.SelectPooled(iq, hist, ents, sa)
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
