package convert

import (
	"maps"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// TestTheProjectorLibraryReads: projectors.json parses, every expression
// compiles, a container's label names its entry, and each legacy code -- the
// number a container written before the label carries -- still names the
// entry it named (an "as" entry's, the one it names). A code outside the
// legacy numbers is refused: a new entry states none.
func TestTheProjectorLibraryReads(t *testing.T) {
	lib, err := projectorLibrary()
	if err != nil {
		t.Fatal(err)
	}
	if len(lib) == 0 || !slices.Equal(Projectors(), slices.Sorted(maps.Keys(lib))) {
		t.Fatalf("Projectors() %v is not the library's", Projectors())
	}
	if len(AudioProjectors()) == 0 {
		t.Fatal("the library lists no audio segment")
	}
	legacy := []uint16{1, 2, 3, 4, 5, 6, 32, 33, 48, 49, 50, 51, 65530, 65531, 65532, 65533, 65534, 65535}
	for _, c := range legacy {
		if NamedProjector(jlm.Projector{Code: c}).Name == "" {
			t.Errorf("legacy code %d names no entry: a container carrying it no longer reads", c)
		}
	}
	codeless := 0
	for name, p := range lib {
		if got := NamedProjector(jlm.Projector{Name: name}); got.Name != name {
			t.Errorf("%s's label reads as %v", name, got)
		}
		if p.Code == 0 {
			codeless++
			continue
		}
		if !slices.Contains(legacy, p.Code) {
			t.Errorf("%s states code %d, which no container written before the label carries", name, p.Code)
		}
		if got := NamedProjector(jlm.Projector{Code: p.Code}).Name; got != name && lib[got] != p {
			t.Errorf("%s states code %d, which names %s", name, p.Code, got)
		}
	}
	if codeless == 0 {
		t.Error("every entry states a code: the gate cannot see an entry that states none")
	}
}

// TestProjectorStatementsAreChecked: an entry that states what no reader
// reads is refused, and one that states no code is not.
func TestProjectorStatementsAreChecked(t *testing.T) {
	out := func(dim int) projOutput { return projOutput{"mm.2.weight", dim} }
	for _, c := range []struct {
		what string
		p    projStates
	}{
		{"no output", projStates{Code: 2}},
		{"an output dim past a matrix", projStates{Code: 2, Output: out(2)}},
		{"an unknown flag", projStates{Code: 2, Output: out(1), Flags: []string{"rope2d"}}},
		{"an unknown block count", projStates{Code: 2, Output: out(1), Blocks: "triples"}},
		{"an unknown activation", projStates{Code: 2, Output: out(1), Activation: "silu"}},
		{"pair-named blocks", projStates{Code: 2, Output: out(1), Blocks: "pairs"}},
		{"a text row of no role", projStates{Code: 2, Output: out(1),
			TextRows: []projTextRow{{Role: "v.token_embd.no_such_row", Token: "[IMG_BREAK]"}}}},
		{"a text row of a text role", projStates{Code: 2, Output: out(1),
			TextRows: []projTextRow{{Role: "token_embd", Token: "[IMG_BREAK]"}}}},
		{"a text row of no token", projStates{Code: 2, Output: out(1),
			TextRows: []projTextRow{{Role: "v.token_embd.img_break"}}}},
		{"a condition with no statement", projStates{Code: 2, Output: out(1), When: "true"}},
		{"an expression over a name", projStates{Code: 2, Output: out(1), Scale: "config['merge']"}},
		{"an expression that does not parse", projStates{Code: 2, Output: out(1), Scale: "src[["}},
	} {
		if err := c.p.check(nil); err == nil {
			t.Errorf("%s: accepted", c.what)
		}
	}
	ok := projStates{Output: out(1), Scale: "src['vision.projector.scale_factor'] | default(1)"}
	if err := ok.check(nil); err != nil {
		t.Errorf("a plain entry, which states no code: %v", err)
	}
}
