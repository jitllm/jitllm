package model

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestHowAnInputBecomesRowsIsStated holds what the container is for: it says
// how a model reads something that is not text, and nothing in compose or
// inference adds to that. Two statements of it exist -- a geometry, which
// makes a grid of rows before a block runs, and a framing of the rows the
// input brought -- and an input program that states NEITHER turns its input
// into no rows at all, which reached the caller as a program writing zero of
// them instead of as a container that is short.
//
// It also holds that a geometry and blocks over rows a program of their own
// are not alternatives. Gemma 3n gives both: the geometry says how its
// picture becomes rows, the blocks' records how they run over them. A reader
// that treats them as two arms of one choice is deciding by the order of its
// cases. A video is read only by blocks that repeat.
func TestHowAnInputBecomesRowsIsStated(t *testing.T) {
	chain := make([]jlm.Geom, 3)
	pic := func(a graph.Input) graph.Input {
		a.Side, a.Geometry = 32, &jlm.PictureGeometry{}
		return a
	}
	video := &jlm.Video{MaxFrames: 4}
	for _, c := range []struct {
		name    string
		in      graph.Input
		chain   []jlm.Geom
		readout string
		refused string
	}{
		{"a geometry alone", pic(graph.Input{}), nil, "", ""},
		{"a geometry and blocks over rows of their own, as Gemma 3n states it", pic(graph.Input{}), chain, "", ""},
		{"a framing of the input's own rows", graph.Input{Hop: 160, MostSamples: 480000}, chain, "", ""},
		{"a stepped input whose request names its frames", graph.Input{Asks: &jlm.Asks{Steps: 50, DefaultSteps: 50}}, chain, "", ""},
		{"blocks of their own and no way to say how many rows", graph.Input{}, chain, "", "becomes no rows"},
		{"a framing that bounds nothing", graph.Input{Hop: 160}, chain, "", "bounds them at none"},
		{"a geometry and a readout, which are two answers", pic(graph.Input{}), nil, "x", "states both"},
		{"a video read by repeating blocks", pic(graph.Input{Video: video}), nil, "", ""},
		{"a video read by blocks of their own", pic(graph.Input{Video: video}), chain, "", "video"},
	} {
		t.Run(c.name, func(t *testing.T) {
			err := shortInput(&fed{in: c.in, chain: c.chain, readout: c.readout, first: 4})
			if c.refused != "" {
				switch {
				case err == nil:
					t.Errorf("VIOLATION: %s is accepted, wants a refusal naming %q", c.name, c.refused)
				case !strings.Contains(err.Error(), c.refused):
					t.Errorf("VIOLATION: %s is refused with %v, wants one naming %q", c.name, err, c.refused)
				}
				return
			}
			if err != nil {
				t.Errorf("VIOLATION: %s is refused: %v", c.name, err)
			}
		})
	}
}
