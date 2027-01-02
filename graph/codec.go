package graph

import (
	"bytes"
	"encoding/gob"
	"errors"
	"fmt"
)

// A stored graph is the graph's own values, its op kinds by name: a kind
// added or moved in the list reads back as itself, and a name this build
// does not know is refused. The block's index is not stored, so blocks of
// one structure share one encoding.
type storedGraph struct {
	Version int
	Values  []Value
	Ops     []storedOp
	In, Out []ValueID
	Routed  Region
}

type storedOp struct {
	Kind   string
	In     []ValueID
	Out    []ValueID
	Weight []Binding
	Reads  []StateRef
	Writes []StateRef
	Attr   Attrs
}

// MaxStored is the most bytes a stored graph may hold: a decoder reads no
// more, whatever a corrupt container claims (RULE 9).
const MaxStored = 1 << 24

// Encode is g as a container stores a block's graph, read back by Decode.
func Encode(g *Graph) ([]byte, error) {
	s := storedGraph{Version: g.Version, Values: g.Values, In: g.In, Out: g.Out, Routed: g.Routed}
	for _, o := range g.Ops {
		if o.Kind <= OpInvalid || o.Kind >= numOps {
			return nil, fmt.Errorf("graph: block %d holds op kind %d", g.Block, o.Kind)
		}
		s.Ops = append(s.Ops, storedOp{Kind: o.Kind.String(), In: o.In, Out: o.Out, Weight: o.Weight,
			Reads: o.Reads, Writes: o.Writes, Attr: o.Attr})
	}
	var b bytes.Buffer
	if err := gob.NewEncoder(&b).Encode(&s); err != nil {
		return nil, fmt.Errorf("graph: encoding block %d: %w", g.Block, err)
	}
	if b.Len() > MaxStored {
		return nil, fmt.Errorf("graph: block %d encodes to %d bytes, past %d", g.Block, b.Len(), MaxStored)
	}
	return b.Bytes(), nil
}

// Decode is the graph Encode stored, as block li's, held to what the
// container stores for the block (Verify).
func Decode(b []byte, li int, f Facts) (*Graph, error) {
	g, err := DecodeUnverified(b, li)
	if err != nil {
		return nil, err
	}
	if err := Verify(g, f); err != nil {
		return nil, err
	}
	return g, nil
}

// DecodeUnverified is Decode not held to Verify: a graph an older writer
// stored, for a restatement, which verifies what it makes of it.
func DecodeUnverified(b []byte, li int) (*Graph, error) {
	if len(b) > MaxStored {
		return nil, fmt.Errorf("graph: block %d's stored graph is %d bytes, past %d", li, len(b), MaxStored)
	}
	var s storedGraph
	if err := gob.NewDecoder(bytes.NewReader(b)).Decode(&s); err != nil {
		return nil, fmt.Errorf("graph: block %d's stored graph: %w", li, err)
	}
	g := &Graph{Version: s.Version, Block: li, Values: s.Values, In: s.In, Out: s.Out, Routed: s.Routed}
	for _, o := range s.Ops {
		k := KindNamed(o.Kind)
		if k == OpInvalid {
			return nil, fmt.Errorf("graph: block %d's stored graph holds op %q, which this build does not know", li, o.Kind)
		}
		g.Ops = append(g.Ops, Op{Kind: k, In: o.In, Out: o.Out, Weight: o.Weight, Reads: o.Reads, Writes: o.Writes, Attr: o.Attr})
	}
	if r := g.Routed; r != (Region{}) && (r.Lo < 0 || r.Hi > len(g.Ops) || r.Lo >= r.Hi) {
		return nil, fmt.Errorf("graph: block %d's routed ops [%d, %d) are not its ops", li, r.Lo, r.Hi)
	}
	return g, nil
}

// KindNamed is the op kind named name (OpKind.String), OpInvalid for none.
func KindNamed(name string) OpKind {
	for k := OpInvalid + 1; k < numOps; k++ {
		if k.String() == name {
			return k
		}
	}
	return OpInvalid
}

// Append adds every op of g to b's graph over the inputs in -- one for each of
// g's own -- and is g's result, remapped.
//
// A stored graph runs after ops its reader built: an input's entry is stored as
// ops over a picture's rows, and what makes those rows is the picture op, whose
// attributes are the CLASS's and the pixel FORMAT's (its canvas, its resize's
// taps, its bytes) rather than anything the statement says. So the reader
// builds that op and the stored graph follows it.
//
// It is not a merge of two graphs: g's values are added to b's in order with
// its ids remapped, so what comes out is one graph the verifier reads whole.
// g itself is left as it is, and a graph still stating an extent is refused --
// a class is bound before its rows are anything a reader can allocate.
func (g *Graph) Append(b *Builder, in []ValueID) (ValueID, error) {
	if g == nil {
		return 0, errors.New("graph: no graph to append")
	}
	if len(in) != len(g.In) {
		return 0, fmt.Errorf("graph: a stored graph of %d inputs over %d", len(g.In), len(in))
	}
	if !g.Bound() {
		return 0, fmt.Errorf("graph: a stored graph still states an extent: bind a class before reading it")
	}
	if len(g.Out) != 1 {
		return 0, fmt.Errorf("graph: a stored graph of %d results, wants one", len(g.Out))
	}
	at := make([]ValueID, len(g.Values))
	for i := range at {
		at[i] = -1
	}
	for i, id := range g.In {
		if int(id) < 0 || int(id) >= len(g.Values) {
			return 0, fmt.Errorf("graph: a stored graph's input %d is not a value", i)
		}
		if w, want := b.G.Values[in[i]].Width, g.Values[id].Width; w != want {
			return 0, fmt.Errorf("graph: a stored graph reads input %d of %d and is given %d", i, want, w)
		}
		at[id] = in[i]
	}
	// Every other value is added as it stands, so its width, element, rows and
	// name come back exactly as they were stored.
	for i := range g.Values {
		if at[i] >= 0 {
			continue
		}
		v := g.Values[i]
		id := b.G.value(v.Name, v.Width)
		b.G.Values[id].Elem, b.G.Values[id].Rows = v.Elem, v.Rows
		at[i] = id
	}
	remap := func(ids []ValueID) ([]ValueID, error) {
		out := make([]ValueID, len(ids))
		for i, id := range ids {
			if int(id) < 0 || int(id) >= len(at) {
				return nil, fmt.Errorf("graph: a stored graph names value %d", id)
			}
			out[i] = at[id]
		}
		return out, nil
	}
	for i := range g.Ops {
		o := g.Ops[i]
		ins, err := remap(o.In)
		if err != nil {
			return 0, err
		}
		outs, err := remap(o.Out)
		if err != nil {
			return 0, err
		}
		o.In, o.Out = ins, outs
		b.G.Ops = append(b.G.Ops, o)
	}
	return at[g.Out[0]], nil
}
