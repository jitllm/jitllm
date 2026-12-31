package graph

import (
	"reflect"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// programOf is a program of one value: input op in, if any, writing it to
// out's place; without an input op the value is the program's input.
func programOf(in *Op, out Attrs) *Graph {
	g := &Graph{Version: Version, Block: -1, Values: []Value{{Name: "x", Width: 4, Rows: 2}}}
	if in != nil {
		in.Out = []ValueID{0}
		g.Ops = append(g.Ops, *in)
	} else {
		g.In = []ValueID{0}
	}
	g.Ops = append(g.Ops, Op{Kind: OpWrite, In: []ValueID{0}, Attr: out})
	return g
}

// TestAProgramsStatementReadsBack stores each kind of program outside the
// blocks -- a picture's, a clip's, rows handed in, and one over blocks'
// rows -- and reads it back: its input op's and its output op's attributes
// are what was stored, it runs without them (Stripped), and every truncation
// of it is refused.
func TestAProgramsStatementReadsBack(t *testing.T) {
	steps := []jlm.PreStep{{Kind: jlm.PreNormalize, Floats: []float32{0.5, 0.5, 0.5, 0.25, 0.25, 0.25}}}
	for _, c := range []struct {
		name string
		in   *Op
		out  Attrs
	}{
		{"a picture's", &Op{Kind: OpPicture, Attr: Attrs{Input: &Input{Steps: steps, Side: 16}}},
			Attrs{Output: &Output{To: WriteBlock, Of: 3, Group: 4}}},
		{"a clip's", &Op{Kind: OpSound, Attr: Attrs{Input: &Input{Rate: 16000, Hop: 160, MostSamples: 480000, EntryDrop: 1}}},
			Attrs{Output: &Output{To: WriteBlock, Of: 9}}},
		{"rows handed in", &Op{Kind: OpRowsIn, Attr: Attrs{Input: &Input{Asks: &jlm.Asks{}, CondWidth: 8, CondRows: 2}}},
			Attrs{Output: &Output{To: WriteBlock, Of: 12}}},
		{"the rows over blocks'", nil, Attrs{Output: &Output{To: WritePrompt, From: []int32{7}, Prompt: &jlm.PromptSpan{Before: []int32{5}, Mark: "<image>", GridDiv: 2, Bidir: true}, Shape: &jlm.RowShape{Merge: 2, Marks: 1}}}},
		{"a readout", nil, Attrs{Output: &Output{To: WriteOut, Of: 7, From: []int32{7}, ReadoutRows: 3, RowParts: 2}}},
		{"a tap", nil, Attrs{Output: &Output{To: WriteAdd, Of: 1, From: []int32{5}}}},
	} {
		g := programOf(c.in, c.out)
		if err := ProgramValid(g); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		b, err := Encode(g)
		if err != nil {
			t.Fatal(err)
		}
		got, err := DecodeUnverified(b, -1)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if err := ProgramValid(got); err != nil {
			t.Errorf("%s read back is refused: %v", c.name, err)
		}
		switch in := got.InputOp(); {
		case (in == nil) != (c.in == nil):
			t.Errorf("VIOLATION: %s reads back with input op %v", c.name, in)
		case in != nil && (in.Kind != c.in.Kind || !reflect.DeepEqual(in.Attr, c.in.Attr)):
			t.Errorf("VIOLATION: %s's input op reads back as %v %+v, want %v %+v", c.name, in.Kind, in.Attr, c.in.Kind, c.in.Attr)
		}
		if w := got.WriteOp(); w == nil || !reflect.DeepEqual(w.Attr, c.out) {
			t.Errorf("VIOLATION: %s's output op reads back as %+v, want %+v", c.name, w, c.out)
		}
		run := got.Stripped()
		if len(run.Ops) != 0 || len(run.In) != 1 || len(run.Out) != 1 || run.In[0] != 0 || run.Out[0] != 0 {
			t.Errorf("VIOLATION: %s runs as %d ops from %v to %v, want none from its value to itself", c.name, len(run.Ops), run.In, run.Out)
		}
		if len(got.Ops) != len(g.Ops) {
			t.Errorf("VIOLATION: stripping %s changed the stored program", c.name)
		}
		for n := range len(b) {
			if _, err := DecodeUnverified(b[:n], -1); err == nil {
				t.Errorf("VIOLATION: %s cut to %d of %d bytes reads back", c.name, n, len(b))
				break
			}
		}
	}
}

// TestAStatementOpIsNeverComposed holds the statement kinds to what
// Statement claims, the claim the composer's TestEveryOpKindDecomposes
// excuses them on: Verify refuses a graph holding one, and the program it
// states (Stripped) holds none. A kind that computes is not a statement.
func TestAStatementOpIsNeverComposed(t *testing.T) {
	stated := 0
	for i := 1; i < int(numOps); i++ {
		if OpKind(i).Statement() {
			stated++
		}
	}
	if stated != 2 || !OpRowsIn.Statement() || !OpWrite.Statement() || OpAdd.Statement() || OpPicture.Statement() {
		t.Fatalf("%d statement kinds; rows_in %v, write %v, add %v, picture %v",
			stated, OpRowsIn.Statement(), OpWrite.Statement(), OpAdd.Statement(), OpPicture.Statement())
	}
	g := programOf(&Op{Kind: OpRowsIn, Attr: Attrs{Input: &Input{Asks: &jlm.Asks{}}}}, Attrs{Output: &Output{To: WriteBlock, Of: 3}})
	err := Verify(g, Facts{})
	if err == nil {
		t.Fatal("a graph holding rows_in and write verified")
	}
	if n := strings.Count(err.Error(), "statement of its input or output"); n != 2 {
		t.Errorf("Verify named %d of the graph's two statement ops: %v", n, err)
	}
	for _, o := range g.Stripped().Ops {
		if o.Kind.Statement() {
			t.Errorf("the stripped program holds %s", o.Kind)
		}
	}
}

// TestAProgramStatingWhatItCannotRunIsRefused holds ProgramValid to each
// statement no reader could run.
func TestAProgramStatingWhatItCannotRunIsRefused(t *testing.T) {
	pic := func() *Op { return &Op{Kind: OpPicture, Attr: Attrs{Input: &Input{Side: 16}}} }
	block := Attrs{Output: &Output{To: WriteBlock, Of: 3}}
	for _, c := range []struct {
		name, want string
		g          func() *Graph
	}{
		{"no output op", "no place its rows go", func() *Graph {
			g := programOf(pic(), block)
			g.Ops = g.Ops[:1]
			return g
		}},
		{"a place of no kind", "to place", func() *Graph { return programOf(pic(), Attrs{Output: &Output{Of: 3}}) }},
		{"a block before the first", "at block -1", func() *Graph { return programOf(pic(), Attrs{Output: &Output{To: WriteBlock, Of: -1}}) }},
		{"blocks' rows beside an input op", "names 1 blocks' rows", func() *Graph {
			return programOf(pic(), Attrs{Output: &Output{To: WriteBlock, Of: 3, From: []int32{2}}})
		}},
		{"a block past the bounds", "reads block", func() *Graph {
			return programOf(nil, Attrs{Output: &Output{To: WritePrompt, From: []int32{jlm.ChainBounds - 1}}})
		}},
		{"a negative grouping", "groups -1 rows", func() *Graph { return programOf(pic(), Attrs{Output: &Output{To: WriteBlock, Of: 3, Group: -1}}) }},
		{"a grid divided below none", "divided by -1", func() *Graph {
			return programOf(nil, Attrs{Output: &Output{To: WritePrompt, From: []int32{2}, Prompt: &jlm.PromptSpan{GridDiv: -1}}})
		}},
		{"a statement in the middle", "at op 1 of 3", func() *Graph {
			g := programOf(pic(), block)
			g.Ops = append(g.Ops[:1], append([]Op{{Kind: OpSound, In: []ValueID{0}, Out: []ValueID{0}, Attr: Attrs{Input: &Input{Rate: 16000}}}}, g.Ops[1:]...)...)
			return g
		}},
		{"rows handed in read as a value", "input op reads 1 values", func() *Graph {
			g := programOf(&Op{Kind: OpRowsIn}, block)
			g.Ops[0].In = []ValueID{0}
			return g
		}},
		{"a clip framed and bounded at none", "bounded at none", func() *Graph {
			return programOf(&Op{Kind: OpSound, Attr: Attrs{Input: &Input{Rate: 16000, Hop: 160}}}, block)
		}},
		{"a clip read at no rate", "read at 0 Hz", func() *Graph {
			return programOf(&Op{Kind: OpSound, Attr: Attrs{Input: &Input{Hop: 160, MostSamples: 100}}}, block)
		}},
		{"rows handed in conditioned below none", "conditioned by", func() *Graph {
			return programOf(&Op{Kind: OpRowsIn, Attr: Attrs{Input: &Input{CondWidth: -1}}}, block)
		}},
		{"a picture of no grid", "0 patches a side", func() *Graph {
			return programOf(&Op{Kind: OpPicture, Attr: Attrs{Input: &Input{Geometry: &jlm.PictureGeometry{}}}}, block)
		}},
	} {
		err := ProgramValid(c.g())
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want a refusal naming %q", c.name, err, c.want)
		}
	}
}
