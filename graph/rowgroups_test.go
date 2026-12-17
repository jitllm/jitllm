package graph

import (
	"bytes"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// rowGroupBlock is a block that pools its rows into groups the bounds state
// and spreads the pooled rows back over them.
func rowGroupBlock(d, groups int, mean bool) *Graph {
	b := New()
	x := b.In("x", d)
	bd := b.In("bounds", groups+1)
	b.G.Values[bd].Elem, b.G.Values[bd].Rows = ElemU32, 1
	b.Out(b.RowGroupSpread(b.RowGroupPool(x, bd, groups, 4, mean), bd, 4*groups))
	return b.G
}

// TestRowGroupsVerify verifies a grouping and then each violation of what
// the op states: the bounds are one index row of the groups and one past
// them, the coarse rows are stated, the rows are floats, and only a pool
// normalises or bounds its groups.
func TestRowGroupsVerify(t *testing.T) {
	if err := Verify(rowGroupBlock(8, 3, true), Facts{}); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name, want string
		breaks     func(*Graph)
	}{
		{"bounds that are not an index row", "groups bounded by", func(g *Graph) { g.Values[g.In[1]].Elem = ElemF32 }},
		{"bounds of rows of their own", "groups bounded by", func(g *Graph) { g.Values[g.In[1]].Rows = 2 }},
		{"a bound too short", "bounded by 3 elements, not 4", func(g *Graph) { g.Values[g.In[1]].Width = 3 }},
		{"coarse rows the step's", "state no group count", func(g *Graph) {
			for i := range g.Ops {
				if g.Ops[i].Kind == OpRowGroupPool {
					g.Values[g.Ops[i].Out[0]].Rows = 0
				}
			}
		}},
		{"a grouping of index rows", "not of floats", func(g *Graph) { g.Values[g.In[0]].Elem = ElemU32 }},
		{"a pool normalised by a readout", "which it does not state", func(g *Graph) {
			for i := range g.Ops {
				if g.Ops[i].Kind == OpRowGroupPool {
					g.Ops[i].Attr.Pooling = uint8(jlm.PoolLast)
				}
			}
		}},
		{"a spread that normalises", "only a pool states", func(g *Graph) {
			for i := range g.Ops {
				if g.Ops[i].Kind == OpRowGroupSpread {
					g.Ops[i].Attr.Pooling = uint8(jlm.PoolMean)
				}
			}
		}},
		{"a spread with a group bound", "a bound only a pool reads", func(g *Graph) {
			for i := range g.Ops {
				if g.Ops[i].Kind == OpRowGroupSpread {
					g.Ops[i].Attr.Span = 4
				}
			}
		}},
		{"a grouping of one operand", "a row grouping of 1 operands", func(g *Graph) {
			for i := range g.Ops {
				if g.Ops[i].Kind == OpRowGroupPool {
					g.Ops[i].In = g.Ops[i].In[:1]
				}
			}
		}},
		{"a pool that changes the width", "a row grouping of 2 operands", func(g *Graph) {
			for i := range g.Ops {
				if g.Ops[i].Kind == OpRowGroupPool {
					g.Values[g.Ops[i].Out[0]].Width = 4
				}
			}
		}},
	} {
		g := rowGroupBlock(8, 3, true)
		c.breaks(g)
		err := Verify(g, Facts{})
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want an error naming %q", c.name, err, c.want)
		}
	}
}

// TestRowGroupsReadBack stores a grouping's graph and reads it back: the
// same graph and the same bytes, the op kinds found by name.
func TestRowGroupsReadBack(t *testing.T) {
	for _, mean := range []bool{false, true} {
		g := rowGroupBlock(8, 3, mean)
		raw, err := Encode(g)
		if err != nil {
			t.Fatal(err)
		}
		got, err := Decode(raw, 0, Facts{})
		if err != nil {
			t.Fatal(err)
		}
		g.Block = 0
		if got.String() != g.String() {
			t.Fatalf("read back\n%s\nwant\n%s", got, g)
		}
		again, err := Encode(got)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(again, raw) {
			t.Fatal("a grouping read back encodes to other bytes")
		}
		for _, k := range []OpKind{OpRowGroupPool, OpRowGroupSpread} {
			if KindNamed(k.String()) != k {
				t.Fatalf("%s is not found by its name", k)
			}
		}
	}
}

// TestStatedRowGroupsLower lowers the stated row groupings (jlm's
// TOpRowGroupSum, TOpRowGroupMean and TOpRowGroupSpread) and holds each to
// the op and the shape it means, then refuses the bounds the statement does
// not state.
func TestStatedRowGroupsLower(t *testing.T) {
	const W, G, N = 6, 3, 10
	prog := func(ops ...jlm.TowerOp) *jlm.Program {
		return &jlm.Program{NIn: 2, Ops: ops, Out: uint16(1 + len(ops))}
	}
	ins := func(b *Builder, wide int) []ValueID {
		x := b.In("x", W)
		bd := b.In("bounds", wide)
		b.G.Values[bd].Elem, b.G.Values[bd].Rows = ElemU32, 1
		return []ValueID{x, bd}
	}
	for _, c := range []struct {
		name   string
		op     jlm.TowerOp
		kind   OpKind
		rows   int
		pool   uint8
		span   int
		wide   int
		coarse bool
	}{
		{name: "sum", op: jlm.TowerOp{Code: jlm.TOpRowGroupSum, In: []uint16{0, 1}, Span: 5}, kind: OpRowGroupPool,
			rows: G, pool: uint8(jlm.PoolNone), span: 5, wide: G + 1},
		{name: "mean", op: jlm.TowerOp{Code: jlm.TOpRowGroupMean, In: []uint16{0, 1}}, kind: OpRowGroupPool,
			rows: G, pool: uint8(jlm.PoolMean), wide: G + 1},
		{name: "spread", op: jlm.TowerOp{Code: jlm.TOpRowGroupSpread, In: []uint16{0, 1}, Width: N}, kind: OpRowGroupSpread,
			rows: N, pool: uint8(jlm.PoolNone), wide: G + 1, coarse: true},
	} {
		b := New()
		in := ins(b, c.wide)
		if c.coarse {
			b.G.Values[in[0]].Rows = G
		}
		out, err := LowerProgram(b, nil, prog(c.op), in, N, Facts{})
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		o := b.G.Ops[len(b.G.Ops)-1]
		switch {
		case o.Kind != c.kind:
			t.Errorf("%s lowers to %s, want %s", c.name, o.Kind, c.kind)
		case b.G.Values[out].Rows != c.rows || b.G.Values[out].Width != W:
			t.Errorf("%s lowers into %d rows of %d, want %d of %d", c.name, b.G.Values[out].Rows, b.G.Values[out].Width, c.rows, W)
		case o.Attr.Pooling != c.pool || o.Attr.Span != c.span:
			t.Errorf("%s lowers pooling %d bounded at %d, want %d at %d", c.name, o.Attr.Pooling, o.Attr.Span, c.pool, c.span)
		}
		b.Out(out)
		if err := Verify(b.G, Facts{}); err != nil {
			t.Errorf("%s: %v", c.name, err)
		}
	}
	// The statement's own refusals.
	for _, c := range []struct {
		name, want string
		op         jlm.TowerOp
		float      bool
		wide       int
	}{
		{name: "a pool over float bounds", want: "not by an index row", float: true, wide: G + 1,
			op: jlm.TowerOp{Code: jlm.TOpRowGroupSum, In: []uint16{0, 1}}},
		{name: "a pool bounded by one element", want: "bounded by 1 elements", wide: 1,
			op: jlm.TowerOp{Code: jlm.TOpRowGroupMean, In: []uint16{0, 1}}},
		{name: "a spread whose bounds miss the groups", want: "spreads 10 row groups", wide: G + 1,
			op: jlm.TowerOp{Code: jlm.TOpRowGroupSpread, In: []uint16{0, 1}, Width: N}},
	} {
		b := New()
		in := ins(b, c.wide)
		if c.float {
			b.G.Values[in[1]].Elem = ElemF32
		}
		if _, err := LowerProgram(b, nil, prog(c.op), in, N, Facts{}); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want an error naming %q", c.name, err, c.want)
		}
	}
}
