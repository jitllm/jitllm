package convert

import (
	"fmt"
	"maps"
	"reflect"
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
// class: the ops its FAMILY states, with the rows each reshaping step writes
// an expression in the grid rather than a number.
//
// The programs stay beside them for a container a reader of those still
// opens, and while they do, each stated graph is held to what its program
// lowers to -- op for op, over values of the same widths, binding the same
// weights, with the same attributes. That comparison runs here, on the model
// in front of a person, and not only on a fixture: a statement is a family's
// and the numbers in it are the model's, so a family can be right about every
// fixture and wrong about a checkpoint whose config takes another branch.
//
// A tower whose statement cannot be built, or cannot be bound for every
// class, is refused HERE, naming the step, rather than at load.
func stateTowerGraphs(t *jlm.Tower, lt *mjTower, s *jlm.Source, src jinja.Value, geom jinja.Value,
	own jlm.Owner, embd int) error {
	if t == nil || len(t.Entry.Ops) == 0 {
		return nil
	}
	// What a picture's rows are is STATED by the family (mjRowShape), not read
	// off these ops: every number of it was read off them by whoever needed it,
	// and the statement is what those readers read now. A chained tower states
	// its shape too -- its entry patches a picture and its head frames rows
	// like any other.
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
	names, err := readTensorNames()
	if err != nil {
		return err
	}
	f := towerDenseFacts(s, own)
	tower := towerGraphFacts(s, geom, src, t)
	P := int(t.Shape.Patch)
	gw, gh := probeGrid(t, 24, 16)
	// The rows a program is lowered over are the grid's and whatever the
	// entry puts around them -- a class row before the grid, one after -- as
	// the reader lowers them (towerEntry, towerHead over TowerGraphs.Rows).
	// A head that drops the class row again counts from that total, and a
	// grid alone would leave it one row short.
	rows := gw*gh + int(t.Shape.Lead) + int(t.Shape.Tail)
	parts := []struct {
		what  string
		said  *mjGraph
		prog  *jlm.Program
		width int
		ins   int
		to    *string
	}{
		{"entry", lt.EntryGraph, &t.Entry, 3 * P * P, 1, &t.EntryGraph},
		{"head", lt.HeadGraph, &t.Head, embd, 1, &t.HeadGraph},
	}
	// A video's entry reads a group of frames as the conv3d's planes rather
	// than one picture, so it is a statement of its own over as many inputs
	// as the group holds.
	if v := t.Video; v != nil && lt.Video != nil && len(v.Entry.Ops) > 0 {
		parts = append(parts, struct {
			what  string
			said  *mjGraph
			prog  *jlm.Program
			width int
			ins   int
			to    *string
		}{"video's entry", lt.Video.EntryGraph, &v.Entry, 3 * P * P, max(int(v.Entry.NIn), 1), &v.EntryGraph})
	}
	for _, part := range parts {
		if len(part.prog.Ops) == 0 {
			continue
		}
		if part.said == nil {
			return fmt.Errorf("states no graph for its %s", part.what)
		}
		if err := part.said.check(names.forTower(), towerFactNames(s, geom, src, t)...); err != nil {
			return fmt.Errorf("the %s's statement: %w", part.what, err)
		}
		used, err := usedGraphs(part.said)
		if err != nil {
			return err
		}
		g, err := towerGraphOf(runConfig(s.Vision), s, own, part.said, used, src, tower, names,
			[2]int{gw, gh}, nil)
		if err != nil {
			return fmt.Errorf("the %s's stated graph: %w", part.what, err)
		}
		ob := graph.NewBlock(-1)
		ins := make([]graph.ValueID, part.ins)
		for k := range ins {
			ins[k] = ob.In("rows", part.width)
		}
		out, err := graph.LowerProgram(ob, t, part.prog, ins, rows, f)
		if err != nil {
			return fmt.Errorf("lowering the %s's program: %w", part.what, err)
		}
		ob.Out(out)
		raw, err := graph.Encode(g)
		if err != nil {
			return err
		}
		at, err := graph.DecodeUnverified(raw, g.Block)
		if err != nil {
			return err
		}
		if err := at.Bind(gw, gh); err != nil {
			return fmt.Errorf("binding the %s to a grid of %d by %d: %w", part.what, gw, gh, err)
		}
		if err := sameTowerGraph("the "+part.what, at, ob.G); err != nil {
			return err
		}
		*part.to = string(raw)
	}
	return nil
}

// probeGrid is a grid at least w by h that every step dividing the grid
// divides exactly, read off the steps' own extents.
//
// A step counts its rows off the total where a count comes in (floor) and off
// each side of the grid where an extent does (two ceilings), and the two are
// the same number only where both sides divide. Every family's geometry
// forces that -- it is what makes its reference's reshape exact -- so a grid
// 16 rows down pooled by 3 is no picture any of them has, and holding one
// derivation to the other over it compares two answers to a question neither
// is asked.
func probeGrid(t *jlm.Tower, w, h int) (int, int) {
	gcd := func(a, b int) int {
		for b != 0 {
			a, b = b, a%b
		}
		return a
	}
	cw, ch := 1, 1
	for _, p := range []*jlm.Program{&t.Entry, &t.Head} {
		for i := range p.Ops {
			e := &p.Ops[i].Extent
			if d := int(e.WDiv); d > 1 {
				cw = cw / gcd(cw, d) * d
			}
			if d := int(e.HDiv); d > 1 {
				ch = ch / gcd(ch, d) * d
			}
		}
	}
	return (w + cw - 1) / cw * cw, (h + ch - 1) / ch * ch
}

// sameTowerGraph holds got to want op for op: the same ops in the same order,
// over values of the same widths and row counts, binding the same weights,
// with the same attributes.
//
// Rows is compared EXACTLY, because 0 and a number are not the same claim: 0
// is the call's live rows and a number is the capacity a class allocates. A
// comparison that let one stand for the other could not see a graph that
// turned every live count into a capacity, which is the defect this form is
// most able to introduce.
func sameTowerGraph(what string, got, want *graph.Graph) error {
	kinds := func(g *graph.Graph) []string {
		out := make([]string, len(g.Ops))
		for i := range g.Ops {
			o := &g.Ops[i]
			out[i] = o.Kind.String()
			if len(o.Out) > 0 {
				v := &g.Values[o.Out[0]]
				out[i] = fmt.Sprintf("%v(%dx%d)", o.Kind, v.Width, v.Rows)
			}
		}
		return out
	}
	if len(got.Ops) != len(want.Ops) {
		return fmt.Errorf("%s states %d ops and its program lowers to %d\n  stated: %v\n  lowered: %v",
			what, len(got.Ops), len(want.Ops), kinds(got), kinds(want))
	}
	for i := range got.Ops {
		a, b := &got.Ops[i], &want.Ops[i]
		if a.Kind != b.Kind {
			return fmt.Errorf("%s op %d is %v stated and %v lowered", what, i, a.Kind, b.Kind)
		}
		if len(a.Weight) != len(b.Weight) {
			return fmt.Errorf("%s op %d (%v) binds %d weights stated and %d lowered",
				what, i, a.Kind, len(a.Weight), len(b.Weight))
		}
		for k := range a.Weight {
			if a.Weight[k] != b.Weight[k] {
				return fmt.Errorf("%s op %d (%v) binds %+v stated and %+v lowered",
					what, i, a.Kind, a.Weight[k], b.Weight[k])
			}
		}
		ga, wa := a.Attr, b.Attr
		// No scaling is written either 0 or 1 across this tree; the two
		// spellings are the same rotary, not a difference. And a program
		// carries its epsilon as a float32, so a statement naming 1e-5 and a
		// program carrying 9.999999747378752e-06 are the same number at the
		// only precision the container has for it.
		one := func(x float64) float64 {
			if x == 0 {
				return 1
			}
			return x
		}
		ga.Mscale, wa.Mscale = one(ga.Mscale), one(wa.Mscale)
		ga.Eps, wa.Eps = float64(float32(ga.Eps)), float64(float32(wa.Eps))
		ga.Expr, wa.Expr = atF32(ga.Expr), atF32(wa.Expr)
		if !reflect.DeepEqual(ga, wa) {
			return fmt.Errorf("%s op %d (%v) states attributes\n  %+v\nand its program lowers to\n  %+v",
				what, i, a.Kind, ga, wa)
		}
		if len(a.In) != len(b.In) || len(a.Out) != len(b.Out) {
			return fmt.Errorf("%s op %d (%v) takes %d operands and writes %d stated, %d and %d lowered",
				what, i, a.Kind, len(a.In), len(a.Out), len(b.In), len(b.Out))
		}
		for k := range a.In {
			if x, y := got.Values[a.In[k]], want.Values[b.In[k]]; x.Width != y.Width || x.Rows != y.Rows {
				return fmt.Errorf("%s op %d (%v) operand %d is %d wide over %d rows stated, %d over %d lowered",
					what, i, a.Kind, k, x.Width, x.Rows, y.Width, y.Rows)
			}
		}
		for k := range a.Out {
			if x, y := got.Values[a.Out[k]], want.Values[b.Out[k]]; x.Width != y.Width || x.Rows != y.Rows {
				return fmt.Errorf("%s op %d (%v) writes %d wide over %d rows stated, %d over %d lowered",
					what, i, a.Kind, x.Width, x.Rows, y.Width, y.Rows)
			}
		}
	}
	return nil
}

// chainBlockGraphOf is the graph a chained tower's block STATES: the same
// statement language over the tensors stored at that block's own index, with
// the chain's own values beside a block's facts -- its grid, its stage, and
// whatever its kind named.
//
// A chained block's rows are a number when the graph is built, not an
// expression in a picture class's grid: the chain's first grid comes from the
// tower's own size and every block after it from the one before.
func chainBlockGraphOf(rc *jlm.Config, s *jlm.Source, li int, own jlm.Owner, g *mjGraph, used []*mjGraph,
	src jinja.Value, extra map[string]jinja.Value, names tensorNames) (*graph.Graph, error) {
	bf := blockFactsOf(rc, s, li, own, names.forTower())
	bf.src, bf.tower = src, extra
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
	b := graph.NewBlock(li)
	if err := g.run(b, g.Block, bf, li, 0, nil); err != nil {
		return nil, err
	}
	if err := graph.Verify(b.G, bf.facts); err != nil {
		return nil, err
	}
	return b.G, nil
}

// chainBlockGraph is block li's stated graph as the container stores it, held
// to what its program lowers to: the same ops in the same order, over values
// of the same widths and row counts, binding the same weights.
//
// Its inputs are the rows the block before it left and, past them, the rows of
// whichever earlier block its kind reads -- each as many rows as the chain
// carries at that point, which is a number here.
func chainBlockGraph(rc *jlm.Config, s *jlm.Source, li int, own jlm.Owner, said *mjGraph,
	src jinja.Value, extra map[string]jinja.Value, names tensorNames,
	cb *jlm.ChainBlock, p jlm.Program) (string, [2]int, error) {
	if err := said.check(names.forTower(), slices.Sorted(maps.Keys(extra))...); err != nil {
		return "", [2]int{}, fmt.Errorf("its statement: %w", err)
	}
	used, err := usedGraphs(said)
	if err != nil {
		return "", [2]int{}, err
	}
	g, err := chainBlockGraphOf(rc, s, li, own, said, used, src, extra, names)
	if err != nil {
		return "", [2]int{}, fmt.Errorf("its stated graph: %w", err)
	}
	f := blockFactsOf(rc, s, li, own, names).facts
	ob := graph.NewBlock(li)
	rows, width := int(cb.Rows), int(cb.Width)
	ins := []graph.ValueID{ob.In("x", width)}
	ob.G.Values[ins[0]].Rows = rows
	for range cb.From {
		v := ob.In("in", width)
		ob.G.Values[v].Rows = rows
		ins = append(ins, v)
	}
	out, err := graph.LowerProgram(ob, nil, &p, ins, rows, f)
	if err != nil {
		return "", [2]int{}, fmt.Errorf("lowering its program: %w", err)
	}
	ob.Out(out)
	if err := sameTowerGraph("the block", g, ob.G); err != nil {
		return "", [2]int{}, err
	}
	raw, err := graph.Encode(g)
	if err != nil {
		return "", [2]int{}, err
	}
	o := g.Values[g.Out[0]]
	n := o.Rows
	if n == 0 {
		n = rows
	}
	return string(raw), [2]int{n, o.Width}, nil
}

// chainTowerGraphs states a CHAINED tower's entry and head as graphs and
// holds each to what its program lowers to.
//
// They are stated here, where the chain's own values are still in hand --
// each block's grid and stage, the block the head reads past the last -- and
// not beside the other families', whose entry and head read nothing of the
// sort. A chained tower's rows are numbers throughout: its grid comes from
// the tower's own size rather than from a picture class.
func chainTowerGraphs(s *jlm.Source, lt *mjTower, out *jlm.Tower, rc *jlm.Config, src jinja.Value,
	facts map[string]jinja.Value, own jlm.Owner, shapes [][2]int, num func(string) (float64, error)) error {
	// A front whose entry states no graph yet keeps its programs; a motion
	// denoiser is one.
	if lt.EntryGraph == nil && lt.HeadGraph == nil || rc == nil {
		return nil
	}
	names, err := readTensorNames()
	if err != nil {
		return err
	}
	f := towerDenseFacts(s, own)
	// What the entry reads and over how many rows: whatever the chain states
	// where it reads something other than a picture, else the picture's
	// patches over its grid.
	var entry [][2]int
	var rows int
	switch ch := lt.Chain; {
	case ch != nil && ch.EntryRows != "":
		for k, g := range ch.EntryIn {
			w, err := num(g.W)
			if err != nil {
				return fmt.Errorf("the entry's input %d: %w", k, err)
			}
			r, err := num(g.H)
			if err != nil {
				return fmt.Errorf("the entry's input %d: %w", k, err)
			}
			entry = append(entry, [2]int{int(r), int(w)})
		}
		n, err := num(ch.EntryRows)
		if err != nil {
			return fmt.Errorf("the entry's rows: %w", err)
		}
		rows = int(n)
	case out.Shape == nil || out.Shape.Patch < 1:
		return fmt.Errorf("states nothing about what its picture's rows are cut from")
	default:
		side := int(s.Vision.ImageSize) / int(out.Shape.Patch)
		if side < 1 {
			return fmt.Errorf("a picture of %d pixels holds no patch of %d", s.Vision.ImageSize, out.Shape.Patch)
		}
		entry, rows = [][2]int{{0, 3 * int(out.Shape.Patch) * int(out.Shape.Patch)}}, side*side
	}
	// The head reads the last block's rows and, past them, each block its
	// statement names; the entry reads the picture's patches.
	head := [][2]int{{0, 0}}
	if n := len(shapes); n > 0 {
		head[0] = shapes[n-1]
	}
	for _, j := range out.HeadFrom {
		if j == jlm.ChainBounds {
			return fmt.Errorf("its head reads the chain's grouping bounds, which no statement writes yet")
		}
		if int(j) >= len(shapes) || shapes[j][0] == 0 {
			return fmt.Errorf("its head reads block %d's rows, which no block before it left", j)
		}
		head = append(head, shapes[j])
	}
	probe := [2]int{1, 1}
	if out.Shape != nil && out.Shape.Patch >= 1 && s.Vision != nil {
		if side := int(s.Vision.ImageSize) / int(out.Shape.Patch); side >= 1 {
			probe = [2]int{side, side}
		}
	}
	for _, part := range []struct {
		what string
		said *mjGraph
		prog *jlm.Program
		// ins is each input's rows and width, a row count of 0 meaning the
		// call's live rows, as the picture op's are; rows is the count the
		// program is lowered for, and clip says the program's frames read a
		// clip the reader hands them.
		ins  [][2]int
		rows int
		clip bool
		to   *string
	}{
		{"entry", lt.EntryGraph, &out.Entry, entry, rows, readsClip(&out.Entry), &out.EntryGraph},
		{"head", lt.HeadGraph, &out.Head, head, head[0][0], false, &out.HeadGraph},
	} {
		if len(part.prog.Ops) == 0 {
			continue
		}
		if part.said == nil {
			return fmt.Errorf("states no graph for its %s", part.what)
		}
		ob := graph.NewBlock(-1)
		ins := make([]graph.ValueID, len(part.ins))
		for k, sh := range part.ins {
			ins[k] = ob.In("rows", sh[1])
			ob.G.Values[ins[k]].Rows = sh[0]
		}
		prog := *part.prog
		if part.clip {
			// A clip's entry reads the sound the reader makes; the program
			// states its frames with no input at all.
			if prog, err = graph.ClipInput(prog); err != nil {
				return fmt.Errorf("the %s's program: %w", part.what, err)
			}
		}
		o, err := graph.LowerProgram(ob, out, &prog, ins, part.rows, f)
		if err != nil {
			return fmt.Errorf("lowering the %s's program: %w", part.what, err)
		}
		ob.Out(o)
		if err := part.said.check(names.forTower(), slices.Sorted(maps.Keys(facts))...); err != nil {
			return fmt.Errorf("the %s's statement: %w", part.what, err)
		}
		used, err := usedGraphs(part.said)
		if err != nil {
			return err
		}
		g, err := towerGraphOf(rc, s, own, part.said, used, src, facts, names, probe, nil)
		if err != nil {
			return fmt.Errorf("the %s's stated graph: %w", part.what, err)
		}
		if err := sameTowerGraph("the "+part.what, g, ob.G); err != nil {
			return err
		}
		raw, err := graph.Encode(g)
		if err != nil {
			return err
		}
		*part.to = string(raw)
	}
	return nil
}

// atF32 is terms with every constant at float32, which is the precision a
// program carries one at (jlm.Arg.Value): a statement naming 0.97 and a
// program carrying 0.9700000286102295 are the same number there, and the
// composer rounds both to the same float32 when it emits.
func atF32(ts []graph.Term) []graph.Term {
	if len(ts) == 0 {
		return ts
	}
	out := make([]graph.Term, len(ts))
	for i, t := range ts {
		for k, a := range t.Args {
			t.Args[k].Const = float64(float32(a.Const))
		}
		out[i] = t
	}
	return out
}

// towerTapFacts is what a tower's tap at index binds: the tensors stored
// beside the blocks at that index of the dense region, as the load side reads
// them (model.Model.towerTapFacts).
func towerTapFacts(s *jlm.Source, own jlm.Owner, index int32) graph.Facts {
	inv := map[jlm.Role]graph.Shape{}
	for i := range s.Tensors {
		t := &s.Tensors[i]
		if t.Block != jlm.DenseBlock || t.Index != index || t.Owner != own {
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

// towerTapGraph is tap index's stated graph as the container stores it, held
// to what its program lowers to. A tap reads the rows its block leaves and
// writes as many as the head does, so it is one graph for every class like
// the head's.
func towerTapGraph(rc *jlm.Config, s *jlm.Source, own jlm.Owner, said *mjGraph, src jinja.Value,
	tower map[string]jinja.Value, names tensorNames, index int32, probe [2]int, rows int,
	p jlm.Program) (string, error) {
	if err := said.check(names.forTower(), slices.Sorted(maps.Keys(tower))...); err != nil {
		return "", fmt.Errorf("its statement: %w", err)
	}
	used, err := usedGraphs(said)
	if err != nil {
		return "", err
	}
	f := towerTapFacts(s, own, index)
	bf := blockFactsOf(rc, s, 0, own, names.forTower())
	bf.src, bf.tower, bf.facts = src, tower, f
	uses, err := said.withFacts(bf.vars())
	if err != nil {
		return "", err
	}
	g := said
	for i, u := range g.Use {
		on, err := g.flag(u.If, uses)
		if err != nil {
			return "", fmt.Errorf("use %d: %w", i, err)
		}
		if on {
			g = used[i]
			break
		}
	}
	b := graph.NewBlock(-1)
	if err := g.run(b, g.Block, bf, 0, 0, nil); err != nil {
		return "", err
	}
	if err := verifiedAt(b.G, f, probe); err != nil {
		return "", err
	}
	ob := graph.NewBlock(-1)
	x := ob.In("rows", int(s.Vision.NEmbd))
	out, err := graph.LowerProgram(ob, nil, &p, []graph.ValueID{x}, rows, f)
	if err != nil {
		return "", fmt.Errorf("lowering its program: %w", err)
	}
	ob.Out(out)
	raw, err := graph.Encode(b.G)
	if err != nil {
		return "", err
	}
	at, err := graph.DecodeUnverified(raw, -1)
	if err != nil {
		return "", err
	}
	if err := at.Bind(probe[0], probe[1]); err != nil {
		return "", fmt.Errorf("binding it to a grid of %d by %d: %w", probe[0], probe[1], err)
	}
	if err := sameTowerGraph("the tap", at, ob.G); err != nil {
		return "", err
	}
	return string(raw), nil
}

// readsClip reports that p's frames read a clip the reader hands them: a
// frames op that names no input at all (graph.ClipInput).
func readsClip(p *jlm.Program) bool {
	for i := range p.Ops {
		if o := &p.Ops[i]; o.Code == jlm.TOpFrames && len(o.In) == 0 {
			return true
		}
	}
	return false
}

// towerReadoutGraph is a denoiser's readout as the container stores it, held
// to what its program lowers to. It reads nothing: its first step takes the
// step's own floats from the request's table.
func towerReadoutGraph(rc *jlm.Config, s *jlm.Source, own jlm.Owner, said *mjGraph, src jinja.Value,
	facts map[string]jinja.Value, names tensorNames, rows int, p jlm.Program) (string, error) {
	if err := said.check(names.forTower(), slices.Sorted(maps.Keys(facts))...); err != nil {
		return "", fmt.Errorf("its statement: %w", err)
	}
	used, err := usedGraphs(said)
	if err != nil {
		return "", err
	}
	g, err := towerGraphOf(rc, s, own, said, used, src, facts, names, [2]int{1, 1}, nil)
	if err != nil {
		return "", fmt.Errorf("its stated graph: %w", err)
	}
	ob := graph.NewBlock(-1)
	out, err := graph.LowerProgram(ob, nil, &p, nil, rows, towerDenseFacts(s, own))
	if err != nil {
		return "", fmt.Errorf("lowering its program: %w", err)
	}
	ob.Out(out)
	if err := sameTowerGraph("the readout", g, ob.G); err != nil {
		return "", err
	}
	raw, err := graph.Encode(g)
	if err != nil {
		return "", err
	}
	return string(raw), nil
}
