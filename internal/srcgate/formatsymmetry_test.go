package srcgate

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestEveryGraphConvertsFromBothFormats is format symmetry, as a gate rather
// than a survey: every graph the library states converts from a GGUF and from
// safetensors, and a graph only one format reaches fails here unless the file
// states why.
//
// Which format a checkpoint ships in is the publisher's choice. A graph one
// format cannot reach is a model jitllm refuses for its packaging, and the
// absence looks exactly like a decision -- which is why the reason has to be
// data in the library file beside the lists (mjSymmetry), checkable in both
// directions, and not a line of prose in a describe.
//
// What a file may state, each resolved here rather than taken on trust:
//
//   - via: the same checkpoints reach that format through another file's
//     graph, which this gate resolves and holds to having that side.
//   - unpublished: no source of these models exists in that format, because
//     no publisher ships one or no converter writes the architecture.
//   - owed: a source does exist and this file does not state it yet. That is
//     a task, not a reason (RULE 11), so it names the architecture or class
//     the side is missing and what stating it needs, and the gate holds it to
//     naming a name no side of the library already reaches.
func TestEveryGraphConvertsFromBothFormats(t *testing.T) {
	testmodels.SourceTree(t)
	reach, err := convert.ReadReach()
	if err != nil {
		t.Fatal(err)
	}
	if len(reach) < 20 {
		t.Fatalf("the library states %d graphs -- this gate proved nothing", len(reach))
	}
	at := map[string]convert.GraphReach{}
	for _, r := range reach {
		at[r.Graph] = r
	}

	// reached is every name the library already converts, either side: a
	// side owed a name the library has is not owed it.
	reached := map[string]bool{}
	for _, r := range reach {
		for _, n := range append(slices.Clone(r.Architectures), r.Classes...) {
			reached[n] = true
		}
	}

	resolve := func(r convert.GraphReach, side string, a *convert.Absence) {
		t.Helper()
		if a.Owed != nil {
			if len(a.Owed.Needs) < 20 {
				t.Errorf("%s owes a %s statement and says %q is what it needs -- price it", r.Graph, side, a.Owed.Needs)
			}
			for _, n := range a.Owed.Names {
				if reached[n] {
					t.Errorf("%s owes the %s %q and the library already converts it -- state it in %s.json, or correct the name",
						r.Graph, side, n, r.Graph)
				}
			}
			return
		}
		if a.Via == "" {
			if len(a.Unpublished) < 20 {
				t.Errorf("%s states %q as why no %s reaches it -- say which publisher ships none, or which converter writes no such architecture",
					r.Graph, a.Unpublished, side)
			}
			return
		}
		v, ok := at[a.Via]
		if !ok {
			t.Errorf("%s states that a %s reaches its models through %q, which states no graph", r.Graph, side, a.Via)
			return
		}
		if a.Via == r.Graph {
			t.Errorf("%s states that a %s reaches its models through itself", r.Graph, side)
			return
		}
		// The via has to hold the side it is named for: a graph nothing of
		// that format reaches cannot be how that format reaches these models.
		there := len(v.Classes)
		if side == "GGUF architecture" {
			there = len(v.Architectures)
		}
		if there == 0 {
			t.Errorf("%s states that its models reach a %s through %q, and no %s reaches %q either",
				r.Graph, side, a.Via, side, a.Via)
		}
	}

	both, stated, owed, fragments := 0, 0, 0, 0
	for _, r := range reach {
		gg, cl := len(r.Architectures) > 0, len(r.Classes) > 0
		if r.Fragment {
			fragments++
			if r.GGUFAbsent != nil || r.ClassAbsent != nil {
				t.Errorf("%s is a graph another file's blocks use and states its own symmetry, which is its users'", r.Graph)
			}
			continue
		}
		switch {
		case gg && cl:
			both++
		case gg:
			if r.ClassAbsent == nil {
				t.Errorf("%s converts from a GGUF (%v) and from no safetensors class, and the file states no reason. "+
					"State the class, or state in %s.json's symmetry why no safetensors source of these models exists",
					r.Graph, r.Architectures, r.Graph)
				continue
			}
			stated++
			if r.ClassAbsent.Owed != nil {
				owed++
			}
			resolve(r, "safetensors class", r.ClassAbsent)
		case cl:
			if r.GGUFAbsent == nil {
				t.Errorf("%s converts from safetensors (%v) and from no GGUF architecture, and the file states no reason. "+
					"State the architecture, or state in %s.json's symmetry why no GGUF source of these models exists",
					r.Graph, r.Classes, r.Graph)
				continue
			}
			stated++
			if r.GGUFAbsent.Owed != nil {
				owed++
			}
			resolve(r, "GGUF architecture", r.GGUFAbsent)
		default:
			t.Errorf("%s states a graph nothing reaches and no file uses", r.Graph)
		}
		// A reason for a side that is reached outlived what it explained,
		// and a stale reason is how the next one gets waved through.
		if gg && r.GGUFAbsent != nil {
			t.Errorf("%s states why no GGUF reaches it and %v do -- drop the statement", r.Graph, r.Architectures)
		}
		if cl && r.ClassAbsent != nil {
			t.Errorf("%s states why no safetensors class reaches it and %v do -- drop the statement", r.Graph, r.Classes)
		}
	}
	if both == 0 || stated == 0 || owed == 0 {
		t.Fatalf("%d graphs convert from both formats, %d state why one side does not, %d owe a statement: an arm of this gate never ran",
			both, stated, owed)
	}
	t.Logf("%d graphs: %d from both formats, %d one-sided and stated (%d of them owed a statement), %d fragments another file uses",
		len(reach), both, stated, owed, fragments)
}
