package model

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// TestHowAnInputBecomesRowsIsStated holds what the container is for: it says
// how a model reads something that is not text, and nothing in compose or
// inference adds to that. Two statements of it exist -- a geometry, which
// makes a grid of rows before a block runs, and a framing of the rows the
// input brought -- and a run that states NEITHER turns its input into no rows
// at all, which reached the caller as a run writing zero of them instead of
// as a container that is short.
//
// It also holds that a geometry and a chain are not alternatives. Gemma 3n's
// statement gives both: the geometry says how its picture becomes rows, the
// chain says how its blocks run over them. A reader that treats them as two
// arms of one choice is deciding by the order of its cases.
func TestHowAnInputBecomesRowsIsStated(t *testing.T) {
	chain := make([]jlm.ChainBlock, 3)
	for _, c := range []struct {
		name    string
		stated  *jlm.Statement
		refused string
		// runs states the programs the run runs, where the case needs one:
		// the readout is a program, not a statement.
		runs func(*jlm.BlockGraphs)
	}{
		{"a geometry alone", &jlm.Statement{Version: jlm.StatementVersion, Side: 32, Geometry: &jlm.PictureGeometry{}}, "", nil},
		{"a geometry and a chain, as Gemma 3n states it",
			&jlm.Statement{Version: jlm.StatementVersion, Side: 32, Geometry: &jlm.PictureGeometry{}, Chain: chain}, "", nil},
		{"a framing of the input's own rows",
			&jlm.Statement{Version: jlm.StatementVersion, Hop: 160, MostSamples: 480000, Chain: chain}, "", nil},
		{"a stepped run whose request names its frames",
			&jlm.Statement{Version: jlm.StatementVersion, Asks: &jlm.Asks{Steps: 50, DefaultSteps: 50}, Chain: chain}, "", nil},
		{"a chain and no way to say how many rows",
			&jlm.Statement{Version: jlm.StatementVersion, Chain: chain}, "becomes no rows", nil},
		{"a framing that bounds nothing",
			&jlm.Statement{Version: jlm.StatementVersion, Hop: 160, Chain: chain}, "bounds it at none", nil},
		{"a geometry and a readout, which are two answers",
			&jlm.Statement{Version: jlm.StatementVersion, Side: 32, Geometry: &jlm.PictureGeometry{}}, "states both",
			func(g *jlm.BlockGraphs) { g.SetReadout("x") }},
	} {
		t.Run(c.name, func(t *testing.T) {
			gs := &jlm.BlockGraphs{}
			if c.runs != nil {
				c.runs(gs)
			}
			err := shortStatement(c.stated, gs, 4, 0)
			if c.refused != "" {
				switch {
				case err == nil:
					t.Errorf("VIOLATION: %s is accepted, wants a refusal naming %q", c.name, c.refused)
				case !strings.Contains(err.Error(), c.refused):
					t.Errorf("VIOLATION: %s is refused with %v, wants one naming %q", c.name, err, c.refused)
				}
				return
			}
			for _, bad := range refusalsHeldHere() {
				if err != nil && strings.Contains(err.Error(), bad) {
					t.Errorf("VIOLATION: %s is refused for %q: %v", c.name, bad, err)
				}
			}
		})
	}

	// The gate rests on a statement that gives BOTH a geometry and a chain
	// being accepted. If that stops being so the two have been made
	// alternatives again and this gate must be re-aimed, not left green.
	both := &jlm.Statement{Version: jlm.StatementVersion, Side: 32, Geometry: &jlm.PictureGeometry{}, Chain: chain}
	err := shortStatement(both, &jlm.BlockGraphs{}, 4, 0)
	for _, bad := range refusalsHeldHere() {
		if err != nil && strings.Contains(err.Error(), bad) {
			t.Fatalf("a geometry with a chain is refused for %q (%v): the two are alternatives again", bad, err)
		}
	}
}

// refusalsHeldHere are the refusals this gate is about, by the words each
// names itself with. A statement these let through may still be short for
// other reasons; those are not this gate's.
func refusalsHeldHere() []string {
	return []string{"states both", "bounds it at none", "becomes no rows"}
}
