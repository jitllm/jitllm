package convert

import (
	"fmt"
	"maps"
	"slices"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/tok/jinja"
)

// towerDenseFacts is what the container stores for a tower OUTSIDE its blocks
// -- the tensors its entry and its head bind, which sit in the dense region at
// no block's index -- as a graph of them binds it.
//
// It is the load side's arithmetic (model.Model.TowerFacts of jlm.DenseBlock)
// and not a block's: a block's rows are its matrix's second dimension, and a
// tower's outside one are every trailing dimension's, because a stack of
// tables is its tables' rows back to back. A shape stated here that the load
// side reads otherwise is refused at load by Verify, naming the role.
func towerDenseFacts(s *jlm.Source, own jlm.Owner) graph.Facts {
	inv := map[jlm.Role]graph.Shape{}
	for i := range s.Tensors {
		t := &s.Tensors[i]
		if t.Block != jlm.DenseBlock || t.Owner != own || t.Index >= 0 {
			continue
		}
		sh := graph.Shape{K: int(t.Dims[0])}
		flat := true
		for d := 1; d < int(t.NDim); d++ {
			if t.Dims[d] != 1 {
				flat = false
			}
		}
		if t.NDim >= 2 && !flat {
			sh.Rows = 1
			for d := 1; d < int(t.NDim); d++ {
				sh.Rows *= int(t.Dims[d])
			}
		}
		inv[t.Role] = sh
	}
	return graph.Facts{Inventory: inv}
}

// towerGraphFacts is what a tower's entry or head statement reads: the tower
// namespace (towerFacts) and how a picture's rows are tiled, as the engine
// reads it off the record -- the merge the entry patches by, and the window a
// block attends over in merged rows. Both come from the record, so what the
// statement reads and what runs it cannot disagree.
func towerGraphFacts(s *jlm.Source, geom, src jinja.Value, t *jlm.Tower) map[string]jinja.Value {
	out := towerFacts(s, geom, src)
	merge, window := 1, 0
	if t != nil && t.Shape != nil {
		merge, window = int(t.Shape.Merge), int(t.Shape.Window)
	}
	out["tiles_merge"] = jinja.NewInt(int64(merge))
	out["tiles_window"] = jinja.NewInt(int64(window))
	return out
}

// towerFactNames are the names a tower's statement may read beside a block's,
// taken from the namespace itself so the two cannot drift: a name added there
// is a name a statement may read, with nothing else to update.
func towerFactNames(s *jlm.Source, geom, src jinja.Value, t *jlm.Tower) []string {
	out := slices.Collect(maps.Keys(towerGraphFacts(s, geom, src, t)))
	slices.Sort(out)
	return out
}

// towerGraphOf is the graph a tower's entry or head statement g builds: one
// graph for every picture class, its row counts expressions in the grid a
// class carries rather than numbers.
//
// It is no block's graph (graph.NewBlock(-1)): it binds the tower's tensors
// outside the blocks, keeps no history and takes no residual. Everything else
// is a block's path -- the same statement language, the same expressions, the
// same weights by name -- because an entry is ops over its own weights and the
// only thing that was ever special about it was that it had no way to be
// stated.
//
// probe is a grid the statement's own requirement guarantees, bound into a
// copy so a statement that cannot be bound at all is refused here, where there
// is a file and a person in front of it, rather than at load. What is returned
// is the UNBOUND graph: the engine binds it per class.
func towerGraphOf(rc *jlm.Config, s *jlm.Source, own jlm.Owner, g *mjGraph, used []*mjGraph,
	src jinja.Value, tower map[string]jinja.Value, names tensorNames, probe [2]int,
	taken map[string]bool) (*graph.Graph, error) {
	bf := blockFactsOf(rc, s, 0, own, names.forTower())
	bf.src, bf.tower = src, tower
	bf.facts = towerDenseFacts(s, own)
	uses, err := g.withFacts(bf.vars())
	if err != nil {
		return nil, err
	}
	for i, u := range g.Use {
		on, err := g.flag(u.If, uses)
		if err != nil {
			return nil, fmt.Errorf("use %d: %w", i, err)
		}
		if on {
			g = used[i]
			break
		}
	}
	b := graph.NewBlock(-1)
	if err := g.run(b, g.Block, bf, 0, 0, taken); err != nil {
		return nil, err
	}
	if err := verifiedAt(b.G, bf.facts, probe); err != nil {
		return nil, err
	}
	return b.G, nil
}

// verifiedAt holds g to what the container stores for it, over a grid probe
// wide and deep: a copy is bound to that grid and verified, and g itself is
// left as it is.
//
// The copy comes from the stored bytes rather than from the graph, so a
// statement whose extents the container drops is refused here too.
func verifiedAt(g *graph.Graph, f graph.Facts, probe [2]int) error {
	raw, err := graph.Encode(g)
	if err != nil {
		return err
	}
	at, err := graph.DecodeUnverified(raw, g.Block)
	if err != nil {
		return err
	}
	if err := at.Bind(probe[0], probe[1]); err != nil {
		return fmt.Errorf("over a grid of %d by %d: %w", probe[0], probe[1], err)
	}
	return graph.Verify(at, f)
}

// stateTowerGraphs writes t's entry and head as graphs, one for every picture
// class: the ops its programs lower to, with the rows each reshaping step
// writes stated as an expression in the grid rather than as a number.
//
// What the engine reads is the graph; the programs stay beside it for a
// container a reader of them still opens. A tower whose programs cannot be
// lowered for every class is refused HERE, naming the step -- at conversion,
// where there is a file and a person in front of it -- rather than at load.
func stateTowerGraphs(t *jlm.Tower, s *jlm.Source, own jlm.Owner, embd int) error {
	if t == nil || len(t.Entry.Ops) == 0 {
		return nil
	}
	// What a picture's rows are is STATED by the family (mjRowShape), not read
	// off these ops: every number of it was read off them by whoever needed it,
	// and the statement is what those readers read now. A chained tower states
	// its shape too -- its entry patches a picture and its head frames rows
	// like any other.
	//
	// While the opcode programs are still written beside it, the statement is
	// held to the derivation it replaces, which is the only thing that can
	// catch a family stating the wrong number for rows no gate counts.
	if t.Shape == nil {
		return fmt.Errorf("states nothing about what its picture's rows are")
	}
	if was := graph.TowerShapeOf(t); *t.Shape != was {
		return fmt.Errorf("states its picture's rows as %+v and its ops read as %+v", *t.Shape, was)
	}
	// A chained tower's blocks are each a program of their own and its entry
	// feeds them rather than one grid of rows; stating those is its own work.
	if len(t.Chain) != 0 {
		return nil
	}
	f := towerDenseFacts(s, own)
	P := int(t.Entry.Ops[0].Span)
	for _, part := range []struct {
		prog  *jlm.Program
		width int
		to    *string
	}{
		{&t.Entry, 3 * P * P, &t.EntryGraph},
		{&t.Head, embd, &t.HeadGraph},
	} {
		if len(part.prog.Ops) == 0 {
			continue
		}
		b := graph.NewBlock(-1)
		in := b.In("rows", part.width)
		out, err := graph.LowerClass(b, t, part.prog, []graph.ValueID{in}, f)
		if err != nil {
			return err
		}
		b.Out(out)
		raw, err := graph.Encode(b.G)
		if err != nil {
			return err
		}
		*part.to = string(raw)
	}
	return nil
}
