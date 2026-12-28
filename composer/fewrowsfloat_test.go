package composer_test

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestAFewRowsCallFillsTheCard forms a mixture's router (512 float outputs
// over 2048) and its shared expert's gate (one float output) beside a Q4
// projection at a joint step's capacity of 512 rows on a V100's statement.
// The capacity's form runs the router as float tiles of rows, which at a
// call of a few rows are a handful of workgroups reading the whole weight,
// and the gate's sum over a row as one thread's. Each band of the vector
// form is sized for its own rows: at a call of 1 to 8 rows the router
// spreads over at least half the card's units and the gate's sum is cut
// over threads, while a call of 32 rows and more runs the router's float
// tiles, which hold its weight's reads once for many rows. At
// every call each projection runs once: a band's own band of fewer rows
// stays its own.
func TestAFewRowsCallFillsTheCard(t *testing.T) {
	d := composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, ExactDiv: true, Regs: 32,
		Matrix: [3]int{16, 16, 16}, Fragment: ir.MMAVolta(), HalfPairs: true, VectorLoads: true, Shared: 96 << 10, GroupShared: 96 << 10, Buffers: 32}
	const embd, experts = 2048, 512
	b := graph.New()
	x := b.In("x", embd)
	b.Out(b.MatVec(x, jlm.RoleAttnQ, 4096))
	b.Out(b.MatVec(x, jlm.RoleExpGate, experts))
	b.Out(b.MatVec(x, jlm.RoleShExpGate, 1))
	formats := map[jlm.Role]jlm.Type{jlm.RoleAttnQ: jlm.TypeQ4S, jlm.RoleExpGate: jlm.TypeF32, jlm.RoleShExpGate: jlm.TypeF32}
	_, codes, err := composer.Default().Form(composer.Request{Graph: b.G, Formats: formats,
		Step: composer.Step{Rows: 512, Page: 64, Keys: 1, ActWindow: 32}, Device: d})
	if err != nil {
		t.Fatal(err)
	}
	running := func(r jlm.Role, rows int) (cs []composer.Code) {
		for _, c := range codes {
			if c.Runs(rows, 0) && bindsRole(c, r) {
				cs = append(cs, c)
			}
		}
		return cs
	}
	for rows := 1; rows <= 512; rows++ {
		for _, r := range []jlm.Role{jlm.RoleAttnQ, jlm.RoleExpGate, jlm.RoleShExpGate} {
			if cs := running(r, rows); len(cs) != 1 {
				t.Fatalf("a call of %d rows runs %d codes of %s's projection", rows, len(cs), r)
			}
		}
		if rows > 8 {
			continue
		}
		router, gate := running(jlm.RoleExpGate, rows)[0], running(jlm.RoleShExpGate, rows)[0]
		t.Logf("%d rows: the router runs as %s in %d workgroups, the gate as %s by %v", rows, router.Name,
			router.LiveGroups(rows), gate.Name, gate.Passes)
		if g := router.LiveGroups(rows); g < d.Units/2 {
			t.Errorf("a call of %d rows launches the router's %d outputs over %d in %d workgroups on a card of %d units",
				rows, experts, embd, g, d.Units)
		}
		if !slices.Contains(gate.Passes, composer.Split{}.Name()) {
			t.Errorf("a call of %d rows sums the gate's %d words a row uncut: %s by %v", rows, embd, gate.Name, gate.Passes)
		}
	}
	for _, rows := range []int{32, 64, 512} {
		if c := running(jlm.RoleExpGate, rows)[0]; c.Name != "reduce.tiles" {
			t.Errorf("a call of %d rows runs the router as %s, not float tiles", rows, c.Name)
		}
	}
}

// TestAFewOutputsFillTheCard forms a projection of a few outputs over a long
// row -- a hyper-connection's mixing weights, four float outputs over four
// streams of 2560 -- at a capacity of 512 rows on a V100's statement. Its
// rows are tiled two a thread and its four outputs are fewer than a
// subgroup, so a workgroup's segments hold the unit's four outputs, each sum
// cut over the workgroup: a call of 128 rows and more spreads over half the card's
// units. Formed at a subgroup of outputs a segment, as wider units are, the
// split does not divide the unit and the form ran uncut: 1024 threads, eight
// workgroups, 0.7 ms a call of 512 rows on a V100.
func TestAFewOutputsFillTheCard(t *testing.T) {
	d := composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, ExactDiv: true, Regs: 32,
		Matrix: [3]int{16, 16, 16}, Fragment: ir.MMAVolta(), HalfPairs: true, VectorLoads: true, Shared: 96 << 10, GroupShared: 96 << 10, Buffers: 32}
	for _, n := range []int{1, 2, 4, 8} {
		b := graph.New()
		x := b.In("x", 4*2560)
		b.Out(b.MatVec(x, jlm.RoleAttnQ, n))
		_, codes, err := composer.Default().Form(composer.Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleAttnQ: jlm.TypeF32},
			Step: composer.Step{Rows: 512, Page: 64, Keys: 1, ActWindow: 32}, Device: d})
		if err != nil {
			t.Fatal(err)
		}
		for _, rows := range []int{128, 171, 512} {
			var cs []composer.Code
			for _, c := range codes {
				if c.Runs(rows, 0) && bindsRole(c, jlm.RoleAttnQ) {
					cs = append(cs, c)
				}
			}
			if len(cs) != 1 {
				t.Fatalf("%d outputs: a call of %d rows runs %d codes of the projection", n, rows, len(cs))
			}
			c := cs[0]
			t.Logf("%d outputs, %d rows: %s by %v in %d workgroups of %d", n, rows, c.Name, c.Passes, c.LiveGroups(rows), c.GPU.Group[0])
			if g := c.LiveGroups(rows); g < d.Units/2 || !slices.Contains(c.Passes, composer.Split{}.Name()) {
				t.Errorf("%d outputs over %d: a call of %d rows runs %s by %v in %d workgroups on a card of %d units",
					n, 4*2560, rows, c.Name, c.Passes, g, d.Units)
			}
		}
	}
}
