package gpu

import (
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestMMATileForcesTheFormedKernel holds WithMMATile to what it states: each
// form shape the profile weighs, asked for, is the tile the placement forms its
// projection at (the formed kernel's rows a workgroup and its threads are that
// form's), two shapes form different kernels, and a shape the profile has no
// form of fails naming the shapes it has instead of being ignored.
func TestMMATileForcesTheFormedKernel(t *testing.T) {
	r := composer.Default()
	base := composer.Device{Kind: composer.DeviceGPU, Slots: 46 * 1536, Lanes: 32, Units: 46, Regs: 40, ThreadRegs: 255,
		Shared: 100 << 10, GroupShared: 100 << 10, ExactDiv: true, HalfPairs: true, VectorLoads: true, Matrix: [3]int{16, 16, 16}}
	var forms []composer.MatrixTile
	for _, p := range r.Profile(composer.DeviceGPU).Passes {
		if m, ok := p.(composer.Matrix); ok {
			forms = m.Forms(base)
		}
	}
	if len(forms) < 2 {
		t.Fatalf("the profile weighs %d matrix forms; the knob has nothing to choose between", len(forms))
	}
	t.Logf("the profile weighs %+v", forms)
	open := func(opts ...Option) *devTier {
		g, err := New([]Slot{{Dev: &fakeDev{name: "fake"}, Bytes: 1 << 30}}, append(opts, WithDeviceTune(TuneOff))...)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(g.Close)
		return g.devs[0]
	}
	formed := func(tile composer.MatrixTile) (rows, threads int) {
		dev := base
		dev.Tile = tile
		b := graph.New()
		b.Out(b.MatVec(b.In("x", 4096), jlm.RoleFFNUp, 4096))
		_, codes, err := r.Form(composer.Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleFFNUp: jlm.TypeF16},
			Step: composer.Step{Rows: 512, Page: 64, Keys: 1, ActWindow: 32}, Device: dev})
		if err != nil {
			t.Fatal(err)
		}
		for _, c := range codes {
			if slices.Contains(c.Passes, "matrix") && c.Matrix != [2]int{} {
				return c.LiveTile, c.GPU.Group[0]
			}
		}
		t.Fatalf("no matrix kernel formed at %+v", tile)
		return 0, 0
	}
	seen := map[[2]int]bool{}
	for _, want := range forms {
		g := open(WithMMATile(want.Rows, want.Cols))
		got, err := g.matrixTile(r, base, 512)
		if err != nil {
			t.Fatalf("%dx%d: %v", want.Rows, want.Cols, err)
		}
		if got.Rows != want.Rows || got.Cols != want.Cols {
			t.Fatalf("asked for %dx%d, the placement forms %dx%d", want.Rows, want.Cols, got.Rows, got.Cols)
		}
		rows, threads := formed(got)
		if rows != want.Rows || threads != 32*got.Warps[0]*got.Warps[1] {
			t.Fatalf("%dx%d: the formed kernel holds %d rows a workgroup of %d threads, the tile's %d and %d",
				want.Rows, want.Cols, rows, threads, want.Rows, 32*got.Warps[0]*got.Warps[1])
		}
		seen[[2]int{rows, threads}] = true
	}
	if len(seen) < 2 {
		t.Fatalf("every form formed the same kernel: %v", seen)
	}
	if got, err := open().matrixTile(r, base, 512); err != nil || got.Rows != 0 {
		t.Fatalf("with no pin the model chooses, and the placement forced %+v (%v)", got, err)
	}
	if _, err := open(WithMMATile(33, 33)).matrixTile(r, base, 512); err == nil || !strings.Contains(err.Error(), "33x33") {
		t.Fatalf("a shape of no form: %v", err)
	}
}
