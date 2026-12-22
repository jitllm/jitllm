package convert

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/tok/jinja"
)

// TestAStatementSaysARotarysPairMap holds that a statement can set an
// attribute that is a list of small whole numbers -- a rotary's pair map,
// which says the axis each pair of a row turns by. The op that reads it is
// lowered to a device already (composer's decomposeRopeTable reads
// Attrs.Axes), so what was missing was only a statement's way to say it: a
// picture's blocks turn by a grid's axes and could not be stated at all.
func TestAStatementSaysARotarysPairMap(t *testing.T) {
	list := func(xs ...int64) jinja.Value {
		vs := make([]jinja.Value, len(xs))
		for i, x := range xs {
			vs[i] = jinja.NewInt(x)
		}
		return jinja.NewList(vs)
	}

	t.Run("a pair map is set", func(t *testing.T) {
		var a graph.Attrs
		if err := setAttr(&a, "Axes", list(0, 1, 0, 1)); err != nil {
			t.Fatal(err)
		}
		if got, want := len(a.Axes), 4; got != want {
			t.Fatalf("VIOLATION: the pair map holds %d axes, wants %d", got, want)
		}
		for i, want := range []uint8{0, 1, 0, 1} {
			if a.Axes[i] != want {
				t.Errorf("VIOLATION: pair %d turns by axis %d, wants %d", i, a.Axes[i], want)
			}
		}
	})

	t.Run("an empty map is no axes", func(t *testing.T) {
		var a graph.Attrs
		if err := setAttr(&a, "Axes", list()); err != nil {
			t.Fatal(err)
		}
		if len(a.Axes) != 0 {
			t.Errorf("VIOLATION: an empty list made %v", a.Axes)
		}
	})

	for _, c := range []struct {
		name, says string
		v          jinja.Value
	}{
		{"not a list", "not a list", jinja.NewInt(3)},
		{"a real number", "not a number of one byte", jinja.NewList([]jinja.Value{jinja.NewFloat(0.5)})},
		{"past one byte", "not a number of one byte", list(300)},
		{"below zero", "not a number of one byte", list(-1)},
	} {
		t.Run("refuses "+c.name, func(t *testing.T) {
			var a graph.Attrs
			err := setAttr(&a, "Axes", c.v)
			if err == nil {
				t.Fatalf("VIOLATION: %s was accepted as a pair map (%v)", c.name, a.Axes)
			}
			if !strings.Contains(err.Error(), c.says) {
				t.Errorf("VIOLATION: %s is refused as %q, which does not say %q", c.name, err, c.says)
			}
		})
	}

	// An attribute that is a list of anything else is still no attribute a
	// statement sets: the one list it may say is a pair map. Attrs.Words is
	// a list of wide words, and a statement does not write those.
	t.Run("a list of other than bytes is not settable", func(t *testing.T) {
		var a graph.Attrs
		err := setAttr(&a, "Words", list(1))
		if err == nil {
			t.Fatalf("VIOLATION: a list of wide words was accepted as an attribute (%v)", a.Words)
		}
		if !strings.Contains(err.Error(), "not an attribute a stated op sets") {
			t.Errorf("VIOLATION: it is refused as %q, which does not say it is no such attribute", err)
		}
	})
}
