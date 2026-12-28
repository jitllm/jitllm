package composer_test

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
)

// TestExpertGroupingIsShared forms a mixture's two projections a selection
// routes over a step of rows the matrix unit runs, and holds the grouping
// of the selection's pairs by expert to one: one kernel writes its counts,
// and both projections' kernels read them.
func TestExpertGroupingIsShared(t *testing.T) {
	const E, P, K, rows, R = 8, 2, 256, 96, 128
	b := graph.New()
	x := b.In("x", P*K)
	sel := b.In("sel", P)
	b.G.Values[sel].Elem = graph.ElemU32
	var outs []graph.ValueID
	for _, role := range []jlm.Role{jlm.RoleExpGateBank, jlm.RoleExpUpBank} {
		y := b.Emit(graph.OpExpertMatVec, []graph.ValueID{x, sel}, []graph.Result{{Name: role.String(), Width: P * rows}},
			[]graph.Binding{{Role: role, K: K, Rows: rows, Sheets: E}}, graph.Attrs{}, nil, nil)
		outs = append(outs, y[0])
	}
	b.Out(outs...)
	jt, _ := jlm.TypeOf(quant.Q4_K)
	dev := composer.Device{Kind: composer.DeviceGPU, Slots: 163840, Lanes: 32, Units: 80, Shared: 98304, GroupShared: 98304, ExactDiv: true, Matrix: [3]int{16, 16, 16}}
	_, codes, err := composer.Default().Form(composer.Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleExpGateBank: jt, jlm.RoleExpUpBank: jt},
		Step: composer.Step{Rows: R, Page: 64, Keys: 1, ActWindow: 32}, Device: dev})
	if err != nil {
		t.Fatal(err)
	}
	writes, reads := 0, 0
	for _, c := range codes {
		for _, bd := range c.Binds {
			if !strings.HasSuffix(bd.Operand.Name, ".count") {
				continue
			}
			if bd.Writes {
				writes++
			} else {
				reads++
			}
		}
	}
	if writes != 1 || reads < 2 {
		t.Fatalf("the selection's counts are written by %d kernels and read by %d: want one grouping both projections read", writes, reads)
	}
}

// TestExpertRunsFollowThePairs forms a mixture's expert matvec at a
// prompt chunk's rows over many experts -- 512 of them, ten pairs a row,
// at 512 rows, ten pairs an expert -- and holds the grouped rows it
// reserves to a few times the pairs: each expert's run is padded to the
// power of two at or above the pairs an expert averages, not to the
// widest block, which padded every run to 64 rows and multiplied six rows
// of padding on the matrix unit for every pair. The grouped rows must
// still run on the matrix unit. A bank of few experts at the same rows
// keeps runs of 64.
func TestExpertRunsFollowThePairs(t *testing.T) {
	jt, _ := jlm.TypeOf(quant.Q4_K)
	dev := composer.Device{Kind: composer.DeviceGPU, Slots: 163840, Lanes: 32, Units: 80, Shared: 98304, GroupShared: 98304, ExactDiv: true, Matrix: [3]int{16, 16, 16}}
	for _, c := range []struct{ E, P, R, most int }{{512, 10, 512, 3}, {8, 2, 512, 2}} {
		const K, rows = 2048, 512
		b := graph.New()
		x := b.In("x", c.P*K)
		sel := b.In("sel", c.P)
		b.G.Values[sel].Elem = graph.ElemU32
		y := b.Emit(graph.OpExpertMatVec, []graph.ValueID{x, sel}, []graph.Result{{Name: "y", Width: c.P * rows}},
			[]graph.Binding{{Role: jlm.RoleExpGateBank, K: K, Rows: rows, Sheets: c.E}}, graph.Attrs{}, nil, nil)
		b.Out(y[0])
		_, codes, err := composer.Default().Form(composer.Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleExpGateBank: jt},
			Step: composer.Step{Rows: c.R, Page: 64, Keys: 1, ActWindow: 32}, Device: dev})
		if err != nil {
			t.Fatal(err)
		}
		grouped, tiles := int64(0), 0
		for _, cd := range codes {
			for _, bd := range cd.Binds {
				if bd.Writes && strings.HasSuffix(bd.Operand.Name, ".grouped") {
					grouped = max(grouped, bd.Bytes)
				}
			}
			for _, o := range cd.GPU.Ops {
				if o.Kind == ir.OpTileMMA || o.Kind == ir.OpMMA {
					tiles++
				}
			}
		}
		pairs := int64(c.R * c.P)
		got := grouped / (4 * rows)
		t.Logf("%d experts, %d pairs a row, %d rows: %d grouped rows for %d pairs", c.E, c.P, c.R, got, pairs)
		if got == 0 || tiles == 0 {
			t.Fatalf("%d experts at %d rows: no grouped rows on the matrix unit (%d grouped rows, %d tile ops)", c.E, c.R, got, tiles)
		}
		if got > int64(c.most)*pairs {
			t.Fatalf("%d experts, %d pairs a row, %d rows: %d grouped rows reserved for %d pairs, more than %d a pair",
				c.E, c.P, c.R, got, pairs, c.most)
		}
	}
}
