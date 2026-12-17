package main

import (
	"strings"
	"testing"
)

// renamedEnv must not drop a knob whose name this repository changed: the old
// spelling still reaches the engine, and the run says which name to move to.
// A setting read as unset is a silent default, and the gate's violations are
// the two ways to get one -- honouring neither name, and honouring the old one
// without saying so.
func TestARenamedEnvNameStillReachesTheEngine(t *testing.T) {
	const name, old = "JITLLM_SEGMENT_GPU_LAYERS", "JITLLM_TOWER_GPU_LAYERS"
	t.Run("neither", func(t *testing.T) {
		var w strings.Builder
		if v := renamedEnv(&w, name, old); v != "" {
			t.Errorf("with neither name set the value is %q", v)
		}
		if w.Len() > 0 {
			t.Errorf("with neither name set the run said %q", w.String())
		}
	})
	t.Run("the new name", func(t *testing.T) {
		t.Setenv(name, "3")
		var w strings.Builder
		if v := renamedEnv(&w, name, old); v != "3" {
			t.Errorf("%s=3 reads as %q", name, v)
		}
		if w.Len() > 0 {
			t.Errorf("%s=3 said %q; the new spelling needs no notice", name, w.String())
		}
	})
	t.Run("the old name alone", func(t *testing.T) {
		t.Setenv(old, "5")
		var w strings.Builder
		v := renamedEnv(&w, name, old)
		if v != "5" {
			t.Errorf("%s=5 reads as %q: the old spelling was dropped", old, v)
		}
		said := w.String()
		if !strings.Contains(said, name) || !strings.Contains(said, old) {
			t.Errorf("the notice is %q: it must name both %s and %s", said, old, name)
		}
	})
	t.Run("the new name wins", func(t *testing.T) {
		t.Setenv(name, "2")
		t.Setenv(old, "9")
		var w strings.Builder
		if v := renamedEnv(&w, name, old); v != "2" {
			t.Errorf("with both set the value is %q, want the new name's 2", v)
		}
	})
}
