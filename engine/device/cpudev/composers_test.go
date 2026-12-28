package cpudev

import (
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestComposersShareFormsBetweenDevices: a form one CPU device's model
// formed is found by another device's model given the same composition, and
// by a model loaded after the first let it go, while the bytes kept allow;
// past them it is forgotten and formed again. A device given none forms it
// itself.
func TestComposersShareFormsBetweenDevices(t *testing.T) {
	b := graph.New()
	b.Out(b.Norm(b.In("x", 256), jlm.RoleAttnNorm, 1e-5))
	g := b.G
	open := func(c *Composers) *CPU {
		t.Helper()
		d, err := Open(nil)
		if err != nil {
			t.Fatal(err)
		}
		d.Composers = c
		t.Cleanup(d.Close)
		return d
	}
	formed := func(d *CPU, model uint64) int64 {
		t.Helper()
		fs := d.Forms(model)
		req := composer.Request{Graph: g, Formats: map[jlm.Role]jlm.Type{jlm.RoleAttnNorm: jlm.TypeF32},
			Step: composer.Step{Rows: 1, Page: 64, Keys: 1}, Device: Target(d.Target.ISA(), 1), Apart: true}
		if _, err := fs.Of(req, g, 1, true, false, false, false); err != nil {
			t.Fatal(err)
		}
		return fs.FormedHere()
	}

	for _, keep := range []uint64{1 << 30, 0} {
		c := NewComposers(keep)
		a, b := open(c), open(c)
		if n := formed(a, 1); n != 1 {
			t.Fatalf("the first device formed %d forms, want 1", n)
		}
		if n := formed(b, 2); n != 0 {
			t.Fatalf("keeping %d bytes: a second device given the same composition formed %d forms, want 0", keep, n)
		}
		if n := formed(open(nil), 3); n != 1 {
			t.Fatalf("a device given no composition formed %d forms, want 1", n)
		}
		a.ReleaseModel(1)
		b.ReleaseModel(2)
		want := int64(0)
		if keep == 0 {
			want = 1
		}
		if n := formed(open(c), 4); n != want {
			t.Fatalf("keeping %d bytes: a model loaded after the others let the form go formed %d forms, want %d", keep, n, want)
		}
	}
}
