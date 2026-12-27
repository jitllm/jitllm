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
// It is the load side's arithmetic (model.Model.StatementFacts of jlm.DenseBlock)
// and not a block's: a block's rows are its matrix's second dimension, and a
// tower's outside one are every trailing dimension's, because a stack of
// tables is its tables' rows back to back. A shape stated here that the load
// side reads otherwise is refused at load by Verify, naming the role.
func towerDenseFacts(s *source, own jlm.Owner) graph.Facts {
	inv := map[jlm.Role]graph.Shape{}
	for i := range s.Tensors {
		st := &s.Tensors[i]
		if st.Block != jlm.DenseBlock || st.Owner != own || st.Index >= 0 {
			continue
		}
		sh := graph.Shape{K: int(st.Dims[0])}
		flat := true
		for d := 1; d < int(st.NDim); d++ {
			if st.Dims[d] != 1 {
				flat = false
			}
		}
		if st.NDim >= 2 && !flat {
			sh.Rows = 1
			for d := 1; d < int(st.NDim); d++ {
				sh.Rows *= int(st.Dims[d])
			}
		}
		inv[st.Role] = sh
	}
	return graph.Facts{Inventory: inv}
}

// towerGraphFacts is what a tower's entry or head statement reads: the tower
// namespace (towerFacts) and how a picture's rows are tiled, as the engine
// reads it off the record -- the merge the entry patches by, and the window a
// block attends over in merged rows. Both come from the record, so what the
// statement reads and what runs it cannot disagree.
func towerGraphFacts(s *source, geom, src jinja.Value, st *jlm.Statement) map[string]jinja.Value {
	out := towerFacts(s, geom, src)
	merge, window := 1, 0
	if st != nil && st.Shape != nil {
		merge, window = int(st.Shape.Merge), int(st.Shape.Window)
	}
	out["tiles_merge"] = jinja.NewInt(int64(merge))
	out["tiles_window"] = jinja.NewInt(int64(window))
	return out
}

// towerFactNames are the names a tower's statement may read beside a block's,
// taken from the namespace itself so the two cannot drift: a name added there
// is a name a statement may read, with nothing else to update.
func towerFactNames(s *source, geom, src jinja.Value, st *jlm.Statement) []string {
	out := slices.Collect(maps.Keys(towerGraphFacts(s, geom, src, st)))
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
func towerGraphOf(rc *jlm.Config, s *source, own jlm.Owner, g *mjGraph, used []*mjGraph,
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

// stateTowerGraphs writes st's entry and head as graphs, one for every picture
// class: the ops its FAMILY states, with the rows each reshaping step writes
// an expression in the grid rather than a number.
//
// A tower whose statement cannot be built, or cannot be bound for every
// class, is refused HERE, naming the step, rather than at load.
func stateTowerGraphs(st *jlm.Statement, lt *mjTower, s *source, src jinja.Value, geom jinja.Value,
	own jlm.Owner, embd int, taken map[string]bool) error {
	if st == nil || lt.EntryGraph == nil {
		return nil
	}
	// What a picture's rows are is STATED by the family (mjRowShape): every
	// number of it was read off a tower's opcodes by whoever needed it, and
	// the statement is what those readers read now.
	if st.Shape == nil {
		return fmt.Errorf("states nothing about what its picture's rows are")
	}
	// A chained tower's blocks are each a graph of their own and its entry
	// feeds them rather than one grid of rows; those are stated beside the
	// chain, where its own values are in hand.
	if len(st.Chain) != 0 {
		return nil
	}
	names, err := readTensorNames()
	if err != nil {
		return err
	}
	tower := towerGraphFacts(s, geom, src, st)
	P := int(st.Shape.Patch)
	for _, part := range []stateTowerGraphsRow{
		{"entry", lt.EntryGraph, 3 * P * P, true, "entry"},
		{"head", lt.HeadGraph, embd, true, "head"},
		{"video's entry", videoGraph(lt), 3 * P * P, wantsVideoEntry(lt, st), "video"},
	} {
		if !part.want {
			continue
		}
		if part.said == nil {
			return fmt.Errorf("states no graph for its %s", part.what)
		}
		if err := part.said.check(names.forTower(), towerFactNames(s, geom, src, st)...); err != nil {
			return fmt.Errorf("the %s's statement: %w", part.what, err)
		}
		used, err := usedGraphs(part.said)
		if err != nil {
			return err
		}
		g, err := towerGraphOf(runConfig(s.front), s, own, part.said, used, src, tower, names,
			[2]int{24, 16}, taken)
		if err != nil {
			return fmt.Errorf("the %s's stated graph: %w", part.what, err)
		}
		if err := gathersByTheShape(g, st.Shape); err != nil {
			return fmt.Errorf("the %s's stated graph: %w", part.what, err)
		}
		raw, err := graph.Encode(g)
		if err != nil {
			return err
		}
		runTable(s.front).Set(part.into, string(raw))
		// A video that states an entry of its OWN is a video whose frames are
		// read TOGETHER. That used to be read back off the entry graph's
		// emptiness; the graph is a program and lives in the table now, so
		// what the run reads is stated here, where the entry is written.
		if part.into == "video" {
			st.Video.Grouped = true
		}
	}
	return nil
}

// gathersByTheShape refuses a graph whose patch gather lays a picture's rows
// in other merge windows than the rows' shape states: the blocks' grid
// rotary and windows read the rows in the shape's order.
func gathersByTheShape(g *graph.Graph, sh *jlm.RowShape) error {
	want := max(int(sh.Merge), 1)
	for _, o := range g.Ops {
		if o.Kind != graph.OpPatchify && o.Kind != graph.OpPosResample {
			continue
		}
		if got := max(o.Attr.Width, 1); got != want {
			return fmt.Errorf("its %v lays the rows in merge windows of %d patches a side, and the rows' shape states %d",
				o.Kind, got, want)
		}
	}
	return nil
}

type stateTowerGraphsRow struct {
	what  string
	said  *mjGraph
	width int
	want  bool
	into  string
}

// runTable is the one table of graphs the picture run carries, made on
// demand. Every program the run runs goes in it -- its blocks' graphs are
// merged in later (jlm.WithRunGraphs) -- so a program stated twice is stored
// once and a reader has one place to look.
func runTable(v *vision) *jlm.BlockGraphs {
	if v == nil {
		return &jlm.BlockGraphs{}
	}
	if v.Blocks.Graphs == nil {
		v.Blocks.Graphs = &jlm.BlockGraphs{}
	}
	return v.Blocks.Graphs
}

// videoGraph is the entry a video's frames read, where the family states one.
func videoGraph(lt *mjTower) *mjGraph {
	if lt.Video == nil {
		return nil
	}
	return lt.Video.EntryGraph
}

// wantsVideoEntry says a video's frames read an entry of their OWN, which the
// run's table then holds beside the picture's.
//
// A video with no entry of its own reads its frames through the picture
// entry, one frame a picture (jlm.Video.AsPictures), and that absence is the
// family's statement rather than a gap: what takes a group of frames together
// is a video entry, and a family that wants one states it.
func wantsVideoEntry(lt *mjTower, st *jlm.Statement) bool {
	return st.Video != nil && videoGraph(lt) != nil
}

// chainBlockGraphOf is the graph a chained tower's block STATES: the same
// statement language over the tensors stored at that block's own index, with
// the chain's own values beside a block's facts -- its grid, its stage, and
// whatever its kind named.
//
// A chained block's rows are a number when the graph is built, not an
// expression in a picture class's grid: the chain's first grid comes from the
// tower's own size and every block after it from the one before.
func chainBlockGraphOf(rc *jlm.Config, s *source, li int, own jlm.Owner, g *mjGraph, used []*mjGraph,
	src jinja.Value, extra map[string]jinja.Value, names tensorNames,
	taken map[string]bool) (*graph.Graph, error) {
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
	if err := g.run(b, g.Block, bf, li, 0, taken); err != nil {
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
func chainBlockGraph(rc *jlm.Config, s *source, li int, own jlm.Owner, said *mjGraph,
	src jinja.Value, extra map[string]jinja.Value, names tensorNames, cb *jlm.ChainBlock,
	taken map[string]bool) (string, [2]int, error) {
	if err := said.check(names.forTower(), slices.Sorted(maps.Keys(extra))...); err != nil {
		return "", [2]int{}, fmt.Errorf("its statement: %w", err)
	}
	used, err := usedGraphs(said)
	if err != nil {
		return "", [2]int{}, err
	}
	g, err := chainBlockGraphOf(rc, s, li, own, said, used, src, extra, names, taken)
	if err != nil {
		return "", [2]int{}, fmt.Errorf("its stated graph: %w", err)
	}
	raw, err := graph.Encode(g)
	if err != nil {
		return "", [2]int{}, err
	}
	o := g.Values[g.Out[0]]
	n := o.Rows
	if n == 0 {
		n = int(cb.Rows)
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
func chainTowerGraphs(s *source, lt *mjTower, out *jlm.Statement, gs *jlm.BlockGraphs, rc *jlm.Config, src jinja.Value,
	facts map[string]jinja.Value, own jlm.Owner, shapes [][2]int, num func(string) (float64, error),
	taken map[string]bool) error {
	// A front whose entry states no graph yet keeps its programs; a motion
	// denoiser is one.
	if lt.EntryGraph == nil && lt.HeadGraph == nil || rc == nil {
		return nil
	}
	names, err := readTensorNames()
	if err != nil {
		return err
	}
	if lt.Chain == nil || lt.Chain.EntryRows == "" {
		// A tower over a PICTURE says what its rows are cut from; a front
		// that reads a clip's frames or a denoiser's own values states the
		// rows its entry works over instead (mjChain.EntryRows).
		if out.Shape == nil || out.Shape.Patch < 1 {
			return fmt.Errorf("states nothing about what its picture's rows are cut from")
		}
	}
	// The head reads the last block's rows and, past them, each block its
	// statement names, which its own in steps declare; that every one of
	// them left rows is checked here.
	for _, j := range out.HeadFrom {
		if j == jlm.ChainBounds {
			return fmt.Errorf("its head reads the chain's grouping bounds, which no statement writes yet")
		}
		if int(j) >= len(shapes) || shapes[j][0] == 0 {
			return fmt.Errorf("its head reads block %d's rows, which no block before it left", j)
		}
	}
	probe := [2]int{1, 1}
	if out.Shape != nil && out.Shape.Patch >= 1 && s.front != nil {
		if side := int(s.front.ImageSize) / int(out.Shape.Patch); side >= 1 {
			probe = [2]int{side, side}
		}
	}
	for _, part := range []chainTowerGraphsRow{
		{"entry", lt.EntryGraph, "entry"},
		{"head", lt.HeadGraph, "head"},
	} {
		if part.said == nil {
			return fmt.Errorf("states no graph for its %s", part.what)
		}
		if err := part.said.check(names.forTower(), slices.Sorted(maps.Keys(facts))...); err != nil {
			return fmt.Errorf("the %s's statement: %w", part.what, err)
		}
		used, err := usedGraphs(part.said)
		if err != nil {
			return err
		}
		g, err := towerGraphOf(rc, s, own, part.said, used, src, facts, names, probe, taken)
		if err != nil {
			return fmt.Errorf("the %s's stated graph: %w", part.what, err)
		}
		raw, err := graph.Encode(g)
		if err != nil {
			return err
		}
		gs.Set(part.into, string(raw))
	}
	return nil
}

type chainTowerGraphsRow struct {
	what string
	said *mjGraph
	into string
}

// towerTapFacts is what a tower's tap at index binds: the tensors stored
// beside the blocks at that index of the dense region, as the load side reads
// them (model.Model.towerTapFacts).
func towerTapFacts(s *source, own jlm.Owner, index int32) graph.Facts {
	inv := map[jlm.Role]graph.Shape{}
	for i := range s.Tensors {
		st := &s.Tensors[i]
		if st.Block != jlm.DenseBlock || st.Index != index || st.Owner != own {
			continue
		}
		sh := graph.Shape{K: int(st.Dims[0])}
		flat := true
		for d := 1; d < int(st.NDim); d++ {
			if st.Dims[d] != 1 {
				flat = false
			}
		}
		if st.NDim >= 2 && !flat {
			sh.Rows = 1
			for d := 1; d < int(st.NDim); d++ {
				sh.Rows *= int(st.Dims[d])
			}
		}
		inv[st.Role] = sh
	}
	return graph.Facts{Inventory: inv}
}

// towerTapGraph is tap index's stated graph as the container stores it, held
// to what its program lowers to. A tap reads the rows its block leaves and
// writes as many as the head does, so it is one graph for every class like
// the head's.
func towerTapGraph(rc *jlm.Config, s *source, own jlm.Owner, said *mjGraph, src jinja.Value,
	tower map[string]jinja.Value, names tensorNames, index int32, probe [2]int, rows int,
	taken map[string]bool) (string, error) {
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
	if err := g.run(b, g.Block, bf, 0, 0, taken); err != nil {
		return "", err
	}
	if err := verifiedAt(b.G, f, probe); err != nil {
		return "", err
	}
	raw, err := graph.Encode(b.G)
	if err != nil {
		return "", err
	}
	return string(raw), nil
}

// towerReadoutGraph is a denoiser's readout as the container stores it, held
// to what its program lowers to. It reads nothing: its first step takes the
// step's own floats from the request's table.
func towerReadoutGraph(rc *jlm.Config, s *source, own jlm.Owner, said *mjGraph, src jinja.Value,
	facts map[string]jinja.Value, names tensorNames, rows int,
	taken map[string]bool) (string, error) {
	if err := said.check(names.forTower(), slices.Sorted(maps.Keys(facts))...); err != nil {
		return "", fmt.Errorf("its statement: %w", err)
	}
	used, err := usedGraphs(said)
	if err != nil {
		return "", err
	}
	g, err := towerGraphOf(rc, s, own, said, used, src, facts, names, [2]int{1, 1}, taken)
	if err != nil {
		return "", fmt.Errorf("its stated graph: %w", err)
	}
	raw, err := graph.Encode(g)
	if err != nil {
		return "", err
	}
	return string(raw), nil
}
