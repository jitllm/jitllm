package convert

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"reflect"
	"slices"
	"strings"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/tok/jinja"
)

// A model.json's graph states its blocks' ops: each a step of the graph
// language, its operands values named by earlier ops, its weights tensors by
// their container names, its numbers expressions over the block's facts
// (blockFacts). The converter evaluates it for every block and the container
// carries each block's graph (jlm.BlockGraphs), which the engine decodes
// rather than builds.
type mjGraph struct {
	// Use are the blocks another file's graph states: a block takes the
	// first whose If holds, Block where none does.
	Use   []mjUse     `json:"use"`
	Block []mjBlockOp `json:"block"`
	// Streams is the residual's streams the blocks mix (streamstates.go).
	Streams *mjStreams `json:"streams"`
	// Facts are the graph's own facts of a block, each a name and an
	// expression over the block's facts and the facts before it, in order.
	Facts [][2]string `json:"facts"`
	// exprs are its expressions compiled, by their text (check).
	exprs map[string]*jinja.Expr
}

// mjUse is a block taking another library file's graph: If an expression
// over the block's facts, Graph the file by its name without .json.
type mjUse struct {
	If    string `json:"if"`
	Graph string `json:"graph"`
}

// blockExprSteps is the most steps one of a graph's expressions takes.
const blockExprSteps = 1 << 12

// mjBlockOp is one op of a block. Op names the step: in, norm, layer_norm,
// head_norm, matvec, add, rope, rope_table, kv_append, kv_from, history_pool,
// attend, act, stated, emit, split_sum, mark, routed, each, concat or out
// (graphSteps).
type mjBlockOp struct {
	Op string `json:"op"`
	// If, where set, is an expression: the op is the block's where it holds.
	If string `json:"if"`
	// In are the op's operands, values named by earlier ops' Out.
	In mjNames `json:"in"`
	// W are its weights by tensor name (attn_q, attn_q.bias); a name ending
	// in ? is bound where the block stores it.
	W mjNames `json:"w"`
	// Out names the op's value, or a kv_append's history; a later op may
	// name another so.
	Out string `json:"out"`
	// Name is the value's name in the graph, where the step does not name it.
	Name string `json:"name"`
	// Rows is a matvec's output width, Width an input's or an activation's,
	// Alpha an add's scale of its sum (0 and 1 are none), all expressions.
	Rows  string `json:"rows"`
	Width string `json:"width"`
	Alpha string `json:"alpha"`
	// Hist is the history an attend, a select or an emit reads, a
	// kv_append's or a kv_from's Out; an attend reads each it names in one
	// softmax.
	Hist mjNames `json:"hist"`
	// Kind is an emit's op, by the graph language's name of it; Outs its
	// results, Attr its attributes by graph.Attrs field name, each an
	// expression (a function by its name), and Bind its weights with their
	// shapes. On an attend or a rope, Attr sets attributes over the block's.
	Kind string            `json:"kind"`
	Outs []mjResult        `json:"outs"`
	Attr map[string]string `json:"attr"`
	Bind []mjBinding       `json:"bind"`
	// Gather is the row map a gather reads its input by, the attributes it
	// states underneath Attr's.
	Gather *mjRowMap `json:"gather"`
	// Extent is what a step makes of a class's rows where it reshapes them
	// and states no result of its own to carry it: a pool's one row per
	// block of the grid.
	Extent *mjExtent `json:"extent"`
	// Words are the op's word attributes (graph.Attrs.Words), each an
	// expression, where it states them.
	Words []string `json:"words"`
	// Of is the statement a stated op runs (statements).
	Of string `json:"of"`
	// Fn is a named op's function by name (towerFns), with Const its
	// constant where the function reads one: what an entry's or a head's
	// statement names where a block takes the model's own activation.
	Fn    string `json:"fn"`
	Const string `json:"const"`
	// Advances are the block states an emit reads at their version in force
	// and writes the next of (states).
	Advances []string `json:"advances"`
	// Terms are an expr's elementwise function, each term a function of
	// the operands, constants, the bound vectors' elements and earlier
	// terms (graph.Term).
	Terms []mjTerm `json:"terms"`
	// Expr, in place of Terms, is an expr's function written as an
	// expression in x, y and z -- its operands -- and With's values, read by
	// the same compiler a program's stated op is, so one function is written
	// one way.
	Expr string      `json:"expr"`
	With [][2]string `json:"with"`
	// Axes are a scan's operands' axes, one an operand, each an
	// expression naming them ("head", "group", "cycle", "row", "col", space
	// separated; graph.ScanAxis).
	Axes []string `json:"axes"`
	// Parts is how many equal slices a split_sum adds, an expression.
	Parts string `json:"parts"`
	// From is the mark a routed op's region starts at.
	From string `json:"from"`
	// Eps is a norm's epsilon where it is not the block's, an expression.
	Eps string `json:"eps"`
	// Int8, where it holds (an expression), has a matvec read its input's
	// int8 codes per row, the product scaled by the row's scale and the
	// biases added after; an input is quantized once for every matvec.
	Int8 string `json:"int8"`
	// Streams names a list of residual streams a stream step reads (a
	// streams_in's or a stream_writes' Out), Ex the list of values a
	// stream_read exported to the writes, At a stream_at's index, a
	// kv_append's history (the block's first where unset) or a kv_from's
	// block (an earlier block whose history this block reads and appends
	// nothing to), an expression. A stream step's Of is the sublayer whose
	// stated statement it lowers: pre, attn or ffn.
	Streams string `json:"streams"`
	Ex      string `json:"ex"`
	At      string `json:"at"`
	// Global, an expression, says a rotary op (rope, rope_table, an
	// indexer's or a pooled select's) turns by the model's rotary where the
	// block would turn by the sliding layers' own.
	Global string `json:"global"`
	// N is how many times an each runs its Steps (an expression), As the
	// name their expressions read the run by (0 first); Out names the runs'
	// last values joined in order (a concat named Name).
	N     string      `json:"n"`
	As    string      `json:"as"`
	Steps []mjBlockOp `json:"steps"`
	// runs are the each runs an unrolled step is inside, by name.
	runs map[string]int
}

// with is vars and the runs o is inside.
func (o mjBlockOp) with(vars map[string]jinja.Value) map[string]jinja.Value {
	if len(o.runs) == 0 {
		return vars
	}
	at := maps.Clone(vars)
	for k, j := range o.runs {
		at[k] = jinja.NewInt(int64(j))
	}
	return at
}

// mjTerm is one term of an expr: a function by name and up to three
// arguments.
type mjTerm struct {
	Fn   string  `json:"fn"`
	Args []mjArg `json:"args"`
}

// mjArg is an expr term's argument: operand In, earlier term Term, element
// Elem of bound vector W, the constant Const (an expression), and in a
// scan's terms the state before the row (State) or earlier term Sum summed
// over the state's row; exactly one.
type mjArg struct {
	In    *int   `json:"in"`
	Term  *int   `json:"term"`
	W     *int   `json:"w"`
	Elem  int    `json:"elem"`
	Const string `json:"const"`
	State bool   `json:"state"`
	Sum   *int   `json:"sum"`
}

// mjResult is one of an emit's results: its name in the graph, its width (an
// expression), its element (f32, u32 or i8) and the name later ops read it by.
type mjResult struct {
	Name  string `json:"name"`
	Width string `json:"width"`
	Elem  string `json:"elem"`
	As    string `json:"as"`
	// Rows, where stated, is the result's rows as a NUMBER: what a step
	// writes where the count is known when the graph is built, as a chained
	// tower's blocks are. Extent is the same thing where it is not.
	Rows string `json:"rows"`
	// Extent, where stated, is the result's rows as an expression in the grid
	// the class carries, for a graph stored once and bound per class.
	Extent *mjExtent `json:"extent"`
}

// mjExtent is a count of rows as an expression in the class's grid, W patches
// across and H down (graph.RowExpr):
//
//	(ceil(W/wdiv) * ceil(H/hdiv) * mul) / div + add
//
// each an expression, an absent divisor and an absent multiplier one, an
// absent addend none. It states what a step makes of a class's rows, which is
// not a number until a class is bound: the rows themselves, a merge's W/S by
// H/S, a convolution's ceilings, an appended row's R+1, a dropped class row's
// R-1, or a count of its own (mul 0, the count in add).
type mjExtent struct {
	WDiv string `json:"wdiv"`
	HDiv string `json:"hdiv"`
	Mul  string `json:"mul"`
	Div  string `json:"div"`
	Add  string `json:"add"`
}

// mjRowMap is a gather's row map: one of the graph language's forms by name
// and its parameters as expressions. A gather's index is an expression tree
// over the row names (graph.Index), which no attribute can spell, so the
// statement names the form the tree comes from rather than writing one.
type mjRowMap struct {
	Form string   `json:"form"`
	Args []string `json:"args"`
	// Expr, in place of Form, is the source row as an expression in the
	// gather's own operands (row, pos, step, col and the rest; none for a row
	// no source holds), read by the same compiler a program's gather is
	// (statedIndex), so one index is written one way.
	Expr string `json:"expr"`
}

// gatherForm is one of the maps a gather's rows may take: how many parameters
// it reads, and the attributes it makes of them.
type gatherForm struct {
	args int
	of   func([]int) graph.Attrs
}

// gatherForms are every row map a statement may name, each the graph
// language's own (graph/gatherrows.go). A form absent here is one no
// statement can ask for, and adding one adds a row map, never a family.
func gatherForms() map[string]gatherForm {
	return map[string]gatherForm{
		"lead_rows":      {1, func(a []int) graph.Attrs { return graph.LeadRows(a[0]) }},
		"tail_row":       {0, func([]int) graph.Attrs { return graph.TailRow() }},
		"drop_rows":      {1, func(a []int) graph.Attrs { return graph.DropRows(a[0]) }},
		"upsample_rows":  {2, func(a []int) graph.Attrs { return graph.UpsampleRows(a[0], a[1]) }},
		"append_row":     {1, func(a []int) graph.Attrs { return graph.AppendRow(a[0]) }},
		"table_rows":     {0, func([]int) graph.Attrs { return graph.TableRows() }},
		"row_break_rows": {2, func(a []int) graph.Attrs { return graph.RowBreakRows(a[0], a[1]) }},
		"wrap_rows":      {2, func(a []int) graph.Attrs { return graph.WrapRows(a[0], a[1]) }},
		"mark_rows":      {4, func(a []int) graph.Attrs { return graph.MarkRows(a[0], a[1], a[2], a[3]) }},
		"pos_buckets":    {2, func(a []int) graph.Attrs { return graph.PosBuckets(a[0], a[1]) }},
		"pos_axis":       {3, func(a []int) graph.Attrs { return graph.PosAxis(a[0], a[1], a[2]) }},
		"live_rows":      {1, func(a []int) graph.Attrs { return graph.LiveRows(a[0]) }},
		"keep_live_rows": {1, func(a []int) graph.Attrs { return graph.KeepLiveRows(a[0]) }},
		"first_row":      {0, func([]int) graph.Attrs { return graph.FirstRow() }},
		"frame_samples":  {3, func(a []int) graph.Attrs { return graph.FrameSamples(a[0], a[1], a[2]) }},
		"rel_rows":       {1, func(a []int) graph.Attrs { return graph.RelRows(a[0]) }},
		"untile":         {2, func(a []int) graph.Attrs { return graph.UntileRows(a[0], a[1]) }},
		"clip_mask":      {3, func(a []int) graph.Attrs { return graph.ClipMaskRows(a[0], a[1], a[2]) }},
	}
}

// rowExpr is e's five numbers over the statement's facts.
func rowExpr(e *mjExtent, num func(string) (float64, error)) (graph.RowExpr, error) {
	one := func(x string, missing int32) (int32, error) {
		if x == "" {
			return missing, nil
		}
		v, err := num(x)
		if err != nil {
			return 0, err
		}
		return int32(v), nil
	}
	var out graph.RowExpr
	var err error
	if out.WDiv, err = one(e.WDiv, 1); err != nil {
		return out, err
	}
	if out.HDiv, err = one(e.HDiv, 1); err != nil {
		return out, err
	}
	if out.Mul, err = one(e.Mul, 1); err != nil {
		return out, err
	}
	if out.Div, err = one(e.Div, 1); err != nil {
		return out, err
	}
	if out.Add, err = one(e.Add, 0); err != nil {
		return out, err
	}
	if !out.Set() {
		return out, errors.New("states an extent of no rows at all")
	}
	return out, nil
}

// gathered is the attributes form states over args, the base a gather's
// statement builds its index from.
func gathered(gt *mjRowMap, num func(string) (float64, error), list func(string) ([]float64, error)) (graph.Attrs, error) {
	if gt.Expr != "" {
		e, err := statedIndex(gt.Expr, num, list)
		if err != nil {
			return graph.Attrs{}, fmt.Errorf("gathers rows by %q: %w", gt.Expr, err)
		}
		return graph.StatedGather(&e, 0), nil
	}
	f, ok := gatherForms()[gt.Form]
	if !ok {
		return graph.Attrs{}, fmt.Errorf("gathers rows by %q, which is no row map of the graph language", gt.Form)
	}
	if len(gt.Args) != f.args {
		return graph.Attrs{}, fmt.Errorf("gathers rows by %q over %d parameters, which reads %d",
			gt.Form, len(gt.Args), f.args)
	}
	args := make([]int, len(gt.Args))
	for i, x := range gt.Args {
		v, err := num(x)
		if err != nil {
			return graph.Attrs{}, fmt.Errorf("gathers rows by %q: %w", gt.Form, err)
		}
		args[i] = int(v)
	}
	return f.of(args), nil
}

// mjBinding is one of an emit's weights: a tensor name (a trailing ? binds
// it where stored) and its shape as expressions, or the shape it is stored
// at where K is absent.
type mjBinding struct {
	W      string `json:"w"`
	K      string `json:"k"`
	Rows   string `json:"rows"`
	Sheets string `json:"sheets"`
}

// elems are the elements a result may hold.
func elems() map[string]graph.Elem {
	return map[string]graph.Elem{"": graph.ElemF32, "f32": graph.ElemF32, "u32": graph.ElemU32, "i8": graph.ElemI8}
}

// mjNames is one name or a list of them.
type mjNames []string

func (n *mjNames) UnmarshalJSON(b []byte) error {
	var one string
	if json.Unmarshal(b, &one) == nil {
		*n = mjNames{one}
		return nil
	}
	var many []string
	if err := json.Unmarshal(b, &many); err != nil {
		return fmt.Errorf("want a name or a list of names: %w", err)
	}
	*n = many
	return nil
}

// graphSteps are each step's operand and weight counts: the least, and the
// most (-1 for any).
func graphSteps() map[string][4]int {
	return map[string][4]int{
		"in":           {0, 0, 0, 0},
		"norm":         {1, 1, 1, 1},
		"layer_norm":   {1, 1, 1, -1},
		"head_norm":    {1, 1, 1, 1},
		"matvec":       {1, 1, 1, -1},
		"add":          {2, 2, 0, 0},
		"rope":         {1, 2, 0, 0},
		"rope_table":   {0, 0, 0, 0},
		"history_pool": {0, 0, 0, 0},
		"kv_append":    {2, 2, 0, 0},
		"kv_from":      {0, 0, 0, 0},
		"attend":       {1, 4, 0, -1},
		"indexer":      {2, 2, 0, 0},
		"select":       {1, 2, 0, 0},
		"act":          {1, -1, 0, 0},
		"fn":           {1, -1, 0, 0},
		"stated":       {1, -1, 0, 0},
		// emit binds what its op binds: a position table is read by an op
		// that takes no value at all, so a weight here does not imply an operand.
		"emit": {0, -1, 0, -1},
		// pool writes one row per block of a grid's rows, which is more ops
		// than a statement spells out one by one: a regroup, a slice per
		// slot, their sum and a scale. frames and feature_norm are the same
		// shape -- a clip's frames are two gathers and a preemphasis, and a
		// feature norm is ten ops over the live rows' mean and deviation.
		"pool":           {1, 1, 0, 0},
		"frames":         {1, 1, 0, 0},
		"feature_norm":   {1, 1, 0, 0},
		"split_sum":      {1, 1, 0, 0},
		"mark":           {0, 0, 0, 0},
		"routed":         {0, 0, 0, 0},
		"let":            {1, 1, 0, 0},
		"sigmoid_mul":    {2, 2, 0, 0},
		"silu":           {1, 1, 0, 0},
		"silu_gated":     {2, 2, 0, 0},
		"expr":           {0, -1, 0, 0},
		"out":            {1, -1, 0, 0},
		"streams_in":     {1, 1, 0, 0},
		"stream_read":    {2, 3, 0, 0},
		"stream_writes":  {1, 1, 0, 0},
		"stream_join":    {2, 2, 0, 0},
		"stream_at":      {0, 0, 0, 0},
		"out_streams":    {0, 1, 0, 0},
		"expand_streams": {1, 1, 0, 0},
		"stream_mix":     {0, 0, 0, 0},
		"each":           {0, 0, 0, 0},
		"concat":         {1, -1, 0, 0},
	}
}

// subStreams are the sublayers whose stated statements a stream step
// lowers, by name.
func subStreams() map[string]bool {
	return map[string]bool{"pre": true, "attn": true, "ffn": true}
}

// statements are what a stated op may run: the router's score of each
// expert and the row a pick's weight is read from (expressions), and the
// delta rule's decay and gate (programs).
func statements() map[string]bool {
	return map[string]bool{"router_score": true, "router_weight": true, "qkv_act": true, "delta_decay": true, "delta_gate": true}
}

// states are the block states an emit may advance, by name.
func states() map[string]graph.State {
	return map[string]graph.State{"kv": graph.StateKV, "rec.conv": graph.StateRecConv, "rec.state": graph.StateRecState}
}

// check refuses a graph naming a step this converter does not take, an op
// of the wrong arity, a value read before an op names it, an expression
// that does not parse or an op with no output it needs.
// extra are fact names the statement may read beside a block's, for a graph
// stated over a tower's own facts (its geometry, its tensors' shapes).
func (g *mjGraph) check(names tensorNames, extra ...string) error {
	if len(g.Block) == 0 {
		return fmt.Errorf("a graph states no block")
	}
	known := (&blockFacts{c: &jlm.Config{}}).vars()
	for i, f := range g.Facts {
		_, fact := known[f[0]]
		if f[0] == "" || fact || slices.ContainsFunc(g.Facts[:i], func(e [2]string) bool { return e[0] == f[0] }) {
			return fmt.Errorf("fact %d names %q, which is a block's fact already or no name", i, f[0])
		}
		if err := g.compile(f[1], extra...); err != nil {
			return fmt.Errorf("fact %s: %w", f[0], err)
		}
		if x := g.exprs[f[1]]; x != nil {
			for _, n := range x.Names() {
				if j := slices.IndexFunc(g.Facts, func(e [2]string) bool { return e[0] == n }); j >= i {
					return fmt.Errorf("fact %s reads %s, which is not stated before it", f[0], n)
				}
			}
		}
	}
	for i, u := range g.Use {
		if u.If == "" || u.Graph == "" {
			return fmt.Errorf("use %d names no condition or no graph", i)
		}
		if err := g.compile(u.If, extra...); err != nil {
			return fmt.Errorf("use %d: %w", i, err)
		}
	}
	if err := g.checkOps(g.Block, map[string]bool{}, extra, names); err != nil {
		return err
	}
	if last := g.Block[len(g.Block)-1].Op; last != "out" && last != "out_streams" {
		return fmt.Errorf("a block's graph ends in an out")
	}
	if g.Streams != nil {
		return g.Streams.check(g, names)
	}
	return nil
}

// checkOps checks ops in turn (check), named the values earlier ops name and
// runs the each runs they are inside.
func (g *mjGraph) checkOps(ops []mjBlockOp, named map[string]bool, runs []string, names tensorNames) error {
	for i, o := range ops {
		if o.Op == "each" {
			if err := g.checkEach(o, named, runs, names); err != nil {
				return fmt.Errorf("op %d (each): %w", i, err)
			}
			continue
		}
		n, ok := graphSteps()[o.Op]
		if !ok {
			return fmt.Errorf("op %d: %q is not a step of the graph language", i, o.Op)
		}
		if len(o.In) < n[0] || n[1] >= 0 && len(o.In) > n[1] || len(o.W) < n[2] || n[3] >= 0 && len(o.W) > n[3] {
			return fmt.Errorf("op %d (%s): %d operands and %d weights", i, o.Op, len(o.In), len(o.W))
		}
		for _, v := range o.In {
			if !named[v] {
				return fmt.Errorf("op %d (%s) reads %q before an op names it", i, o.Op, v)
			}
		}
		if (o.Op == "attend" || o.Op == "select" || o.Op == "history_pool") && len(o.Hist) == 0 {
			return fmt.Errorf("op %d (%s) names no history", i, o.Op)
		}
		for _, h := range o.Hist {
			if !named[h] {
				return fmt.Errorf("op %d reads history %q before an op names it", i, h)
			}
		}
		if o.Op == "routed" && !named[o.From] {
			return fmt.Errorf("op %d's routed region starts at %q, which no op marks before it", i, o.From)
		}
		xs := append([]string{o.If, o.Rows, o.Width, o.Alpha, o.Parts, o.Int8, o.Eps, o.At, o.Global}, o.Words...)
		for k, tm := range o.Terms {
			if fnNamed(tm.Fn) == 0 || len(tm.Args) == 0 || len(tm.Args) > 3 {
				return fmt.Errorf("op %d (%s): term %d is %q of %d arguments", i, o.Op, k, tm.Fn, len(tm.Args))
			}
			for _, a := range tm.Args {
				set := 0
				for _, p := range []bool{a.In != nil, a.Term != nil, a.W != nil, a.Const != "", a.State, a.Sum != nil} {
					if p {
						set++
					}
				}
				if set != 1 || a.Term != nil && *a.Term >= k || a.Sum != nil && *a.Sum >= k {
					return fmt.Errorf("op %d (%s): term %d's argument is not one operand, earlier term, vector, constant, state or sum", i, o.Op, k)
				}
				xs = append(xs, a.Const)
			}
		}
		xs = append(xs, o.Axes...)
		if o.Op == "expr" && (len(o.Terms) == 0 && o.Expr == "" || o.Width == "") {
			return fmt.Errorf("op %d's expr states no terms, no expression or no width", i)
		}
		if o.Expr != "" {
			if len(o.Terms) != 0 {
				return fmt.Errorf("op %d states its function as terms AND as %q", i, o.Expr)
			}
			bound := []string{"x", "y", "z"}
			for _, w := range append(slices.Clone(o.With), [2]string{"", o.Expr}) {
				x, err := parseExpr(w[1])
				if err != nil {
					return fmt.Errorf("op %d: %q: %w", i, w[1], err)
				}
				xs = append(xs, exprPaths(x, bound...)...)
				bound = append(bound, w[0])
			}
		}
		for _, r := range o.Outs {
			xs = append(xs, r.Width, r.Rows)
			if e := r.Extent; e != nil {
				xs = append(xs, e.WDiv, e.HDiv, e.Mul, e.Div, e.Add)
			}
		}
		if e := o.Extent; e != nil {
			xs = append(xs, e.WDiv, e.HDiv, e.Mul, e.Div, e.Add)
		}
		if o.Op == "fn" {
			if _, ok := towerFns()[o.Fn]; !ok {
				return fmt.Errorf("op %d runs %q, which is no function a stated op runs", i, o.Fn)
			}
			if o.Width == "" {
				return fmt.Errorf("op %d (%s) states no width", i, o.Fn)
			}
			xs = append(xs, o.Width, o.Const)
		}
		if gt := o.Gather; gt != nil && gt.Expr != "" {
			if o.Op != "emit" {
				return fmt.Errorf("op %d (%s) gathers rows, which only an emit does", i, o.Op)
			}
			if gt.Form != "" || len(gt.Args) != 0 {
				return fmt.Errorf("op %d gathers rows by an expression AND by %q over %d parameters", i, gt.Form, len(gt.Args))
			}
			x, err := parseExpr(gt.Expr)
			if err != nil {
				return fmt.Errorf("op %d gathers rows by %q: %w", i, gt.Expr, err)
			}
			// What the index reads of the model is compiled like any other
			// expression; what it reads of the gather itself (row, pos, step
			// and the rest) is bound when it runs.
			bound := append(slices.Collect(maps.Keys(gatherOperandNames())), "none")
			xs = append(xs, exprPaths(x, bound...)...)
		} else if gt := o.Gather; gt != nil {
			f, ok := gatherForms()[gt.Form]
			switch {
			case o.Op != "emit":
				return fmt.Errorf("op %d (%s) gathers rows, which only an emit does", i, o.Op)
			case !ok:
				return fmt.Errorf("op %d gathers rows by %q, which is no row map of the graph language", i, gt.Form)
			case len(gt.Args) != f.args:
				return fmt.Errorf("op %d gathers rows by %q over %d parameters, which reads %d",
					i, gt.Form, len(gt.Args), f.args)
			}
			xs = append(xs, gt.Args...)
		}
		for _, b := range o.Bind {
			xs = append(xs, b.K, b.Rows, b.Sheets)
		}
		for f, x := range o.Attr {
			if fl, ok := reflect.TypeOf(graph.Attrs{}).FieldByName(f); !ok || !attrSettable(fl.Type) {
				return fmt.Errorf("op %d (%s): %q is not an attribute a stated op sets", i, o.Op, f)
			}
			xs = append(xs, x)
		}
		for _, x := range xs {
			if err := g.compile(x, runs...); err != nil {
				return fmt.Errorf("op %d (%s): %w", i, o.Op, err)
			}
		}
		ws := slices.Clone(o.W)
		for _, b := range o.Bind {
			ws = append(ws, b.W)
		}
		for _, w := range ws {
			if xs := templated(w); len(xs) != 0 {
				for _, x := range xs {
					if err := g.compile(x, runs...); err != nil {
						return fmt.Errorf("op %d (%s): %q: %w", i, o.Op, w, err)
					}
				}
				continue
			}
			if _, ok := names.blockRole(strings.TrimSuffix(w, "?")); !ok {
				return fmt.Errorf("op %d (%s): %q is not a tensor name the container knows", i, o.Op, w)
			}
		}
		for _, st := range o.Advances {
			if _, ok := states()[st]; !ok || o.Op != "emit" {
				return fmt.Errorf("op %d (%s) advances %q, which is not a block state an emit advances", i, o.Op, st)
			}
		}
		switch {
		case o.Op == "out", o.Op == "routed":
		case o.Op == "emit":
			if graph.KindNamed(o.Kind) == graph.OpInvalid {
				return fmt.Errorf("op %d emits %q, which is not an op of the graph language", i, o.Kind)
			}
			if len(o.Outs) == 0 {
				return fmt.Errorf("op %d (%s) states no result", i, o.Kind)
			}
			for k, r := range o.Outs {
				if _, ok := elems()[r.Elem]; !ok || r.Width == "" || r.Name == "" {
					return fmt.Errorf("op %d (%s): result %d is %q of %q wide, element %q", i, o.Kind, k, r.Name, r.Width, r.Elem)
				}
				if as := r.As; as != "" {
					named[as] = true
				}
			}
			if o.Out != "" {
				named[o.Out] = true
			}
			continue
		case o.Op == "indexer" && o.Out != "":
			for _, part := range []string{".key", ".query", ".weight"} {
				named[o.Out+part] = true
			}
			continue
		case o.Op == "expand_streams":
			// It writes the streams it makes as the part's outputs.
			continue
		case o.Op == "stream_mix":
			if o.Out == "" {
				return fmt.Errorf("op %d (%s) names no output", i, o.Op)
			}
			named[o.Out] = true
			continue
		case strings.HasPrefix(o.Op, "stream") || o.Op == "out_streams":
			if o.Op != "streams_in" && o.Op != "stream_join" && !named[o.Streams] {
				return fmt.Errorf("op %d (%s) reads streams %q before an op names them", i, o.Op, o.Streams)
			}
			if o.Op == "stream_writes" && o.Ex != "" && !named[o.Ex] {
				return fmt.Errorf("op %d (stream_writes) reads exports %q before an op names them", i, o.Ex)
			}
			if (o.Op == "stream_read" || o.Op == "stream_writes" || o.Op == "stream_join") && !subStreams()[o.Of] {
				return fmt.Errorf("op %d (%s) lowers %q, which is not a sublayer's streams (pre, attn, ffn)", i, o.Op, o.Of)
			}
			if o.Op == "out_streams" {
				continue
			}
			if o.Out == "" {
				return fmt.Errorf("op %d (%s) names no output", i, o.Op)
			}
			named[o.Out] = true
			named[o.Out+".ex"] = o.Op == "stream_read"
			named[o.Out+".bank"] = o.Op == "streams_in"
			continue
		case o.Out == "":
			return fmt.Errorf("op %d (%s) names no output", i, o.Op)
		case o.Op == "kv_from" && o.At == "":
			return fmt.Errorf("op %d's kv_from names no block", i)
		case o.Op == "in" && o.Width == "", o.Op == "matvec" && o.Rows == "", o.Op == "act" && o.Width == "",
			o.Op == "stated" && (o.Of == "router_score" || o.Of == "router_weight") && o.Width == "":
			return fmt.Errorf("op %d (%s) states no width", i, o.Op)
		case o.Op == "stated" && !statements()[o.Of]:
			return fmt.Errorf("op %d states %q, which is not a statement a block runs", i, o.Of)
		case o.Op == "split_sum" && (o.Parts == "" || o.Name == ""):
			return fmt.Errorf("op %d's split_sum states no parts or no name", i)
		case o.Op == "concat" && o.Name == "":
			return fmt.Errorf("op %d's concat states no name", i)
		case o.Op == "frames" && (o.Width == "" || o.Attr["Stride"] == "" || o.Rows == ""):
			return fmt.Errorf("op %d's frames states no width, no stride or no count of frames", i)
		case o.Op == "feature_norm" && o.Width == "":
			return fmt.Errorf("op %d's feature norm states no count of live rows to read", i)
		case o.Op == "pool" && (o.Attr["Span"] == "" || o.Extent == nil && o.Rows == ""):
			return fmt.Errorf("op %d's pool states no Span over the grid, and no extent or count for the rows it writes", i)
		}
		named[o.Out] = true
	}
	return nil
}

// checkEach checks an each: a count, a run name no fact or enclosing run
// has, and steps that end in an op naming the run's value.
func (g *mjGraph) checkEach(o mjBlockOp, named map[string]bool, runs []string, names tensorNames) error {
	if _, fact := (&blockFacts{c: &jlm.Config{}}).vars()[o.As]; o.As == "" || fact || slices.Contains(runs, o.As) {
		return fmt.Errorf("its runs are named %q, which is empty, a fact or an enclosing run", o.As)
	}
	// An each that names no output runs its steps in turn, a run's values
	// the next run's; one that names one joins its runs' last values.
	seq := o.Out == "" && o.Name == ""
	if o.N == "" || !seq && (o.Out == "" || o.Name == "") || len(o.Steps) == 0 {
		return fmt.Errorf("an each states a count, its steps, and an output and its name or neither")
	}
	for _, x := range []string{o.If, o.N} {
		if err := g.compile(x, runs...); err != nil {
			return err
		}
	}
	if last := o.Steps[len(o.Steps)-1]; !seq && (last.Out == "" || last.Op == "each") {
		return fmt.Errorf("its last step names no value")
	}
	if err := g.checkOps(o.Steps, named, append(slices.Clone(runs), o.As), names); err != nil {
		return err
	}
	if !seq {
		named[o.Out] = true
	}
	return nil
}

// templated is the expressions a weight name holds between braces, none for
// a name that holds none.
func templated(name string) []string {
	var xs []string
	for {
		a := strings.IndexByte(name, '{')
		b := strings.IndexByte(name, '}')
		if a < 0 || b < a {
			return xs
		}
		xs = append(xs, name[a+1:b])
		name = name[b+1:]
	}
}

// named is o with each weight name's expressions between braces replaced by
// their values over vars (dec.blk.{k}.attn_q at k 1 is dec.blk.1.attn_q).
func (g *mjGraph) named(o mjBlockOp, vars map[string]jinja.Value) (mjBlockOp, error) {
	fill := func(name string) (string, error) {
		var out strings.Builder
		for {
			a := strings.IndexByte(name, '{')
			b := strings.IndexByte(name, '}')
			if a < 0 || b < a {
				out.WriteString(name)
				return out.String(), nil
			}
			v, err := g.value(name[a+1:b], vars)
			if err != nil {
				return "", err
			}
			out.WriteString(name[:a])
			out.WriteString(v.String())
			name = name[b+1:]
		}
	}
	if !slices.ContainsFunc(o.W, func(w string) bool { return len(templated(w)) != 0 }) &&
		!slices.ContainsFunc(o.Bind, func(b mjBinding) bool { return len(templated(b.W)) != 0 }) {
		return o, nil
	}
	o.W, o.Bind = slices.Clone(o.W), slices.Clone(o.Bind)
	for k, w := range o.W {
		var err error
		if o.W[k], err = fill(w); err != nil {
			return o, err
		}
	}
	for k := range o.Bind {
		var err error
		if o.Bind[k].W, err = fill(o.Bind[k].W); err != nil {
			return o, err
		}
	}
	return o, nil
}

// unrolled is ops with each each's steps in its place once a run, inside
// the runs given: a run's last value named apart and the runs' values
// joined in a concat after them.
func (g *mjGraph) unrolled(ops []mjBlockOp, vars map[string]jinja.Value, runs map[string]int) ([]mjBlockOp, error) {
	var out []mjBlockOp
	for _, o := range ops {
		o.runs = runs
		if o.Op != "each" {
			out = append(out, o)
			continue
		}
		at := o.with(vars)
		if o.If != "" {
			on, err := g.flag(o.If, at)
			if err != nil {
				return nil, err
			}
			if !on {
				continue
			}
		}
		n, err := g.num(o.N, at)
		if err != nil {
			return nil, err
		}
		if n < 1 || n != math.Trunc(n) {
			return nil, fmt.Errorf("an each of %v runs", n)
		}
		join := mjBlockOp{Op: "concat", Name: o.Name, Out: o.Out, runs: runs}
		for j := range int(n) {
			in := maps.Clone(runs)
			if in == nil {
				in = map[string]int{}
			}
			in[o.As] = j
			steps, err := g.unrolled(o.Steps, vars, in)
			if err != nil {
				return nil, err
			}
			if o.Out == "" {
				out = append(out, steps...)
				continue
			}
			v := fmt.Sprintf("%s#%d", o.Out, j)
			steps[len(steps)-1].Out = v
			join.In = append(join.In, v)
			out = append(out, steps...)
		}
		if o.Out != "" {
			out = append(out, join)
		}
	}
	return out, nil
}

// compile compiles one of the graph's expressions, refusing one that reads
// a name that is neither a block's fact nor one of the each runs given.
func (g *mjGraph) compile(src string, runs ...string) error {
	if src == "" {
		return nil
	}
	x := g.exprs[src]
	if x == nil {
		var err error
		if x, err = jinja.CompileExpr(src); err != nil {
			return err
		}
	}
	known := (&blockFacts{c: &jlm.Config{}}).vars()
	for _, n := range x.Names() {
		// range is the expression language's own.
		if _, ok := known[n]; !ok && !slices.Contains(runs, n) && n != "range" && !g.statesFact(n) {
			return fmt.Errorf("expression %q reads %q, which is not a fact of a block", src, n)
		}
	}
	if g.exprs == nil {
		g.exprs = map[string]*jinja.Expr{}
	}
	g.exprs[src] = x
	return nil
}

// statesFact reports whether the graph states a fact named n.
func (g *mjGraph) statesFact(n string) bool {
	return slices.ContainsFunc(g.Facts, func(f [2]string) bool { return f[0] == n })
}

// withFacts is vars with the graph's own facts added, each over the ones
// before it.
func (g *mjGraph) withFacts(vars map[string]jinja.Value) (map[string]jinja.Value, error) {
	for _, f := range g.Facts {
		v, err := g.value(f[1], vars)
		if err != nil {
			return nil, fmt.Errorf("fact %s: %w", f[0], err)
		}
		vars[f[0]] = v
	}
	return vars, nil
}

// value is expression src's value over a block's facts.
func (g *mjGraph) value(src string, vars map[string]jinja.Value) (jinja.Value, error) {
	x, ok := g.exprs[src]
	if !ok {
		return jinja.Undefined(), fmt.Errorf("expression %q was never checked", src)
	}
	v, err := x.Eval(vars, blockExprSteps)
	if err == nil && v.IsUndefined() {
		err = fmt.Errorf("expression %q is undefined", src)
	}
	return v, err
}

// num is expression src's value as a number.
func (g *mjGraph) num(src string, vars map[string]jinja.Value) (float64, error) {
	v, err := g.value(src, vars)
	switch {
	case err != nil:
		return 0, err
	case v.IsInt():
		return float64(v.AsInt()), nil
	case v.IsFloat():
		return v.AsFloat(), nil
	}
	return 0, fmt.Errorf("expression %q is %v, not a number", src, v)
}

// flag is expression src's value as true or false.
func (g *mjGraph) flag(src string, vars map[string]jinja.Value) (bool, error) {
	v, err := g.value(src, vars)
	if err != nil {
		return false, err
	}
	if !v.IsBool() {
		return false, fmt.Errorf("expression %q is %v, not true or false", src, v)
	}
	return v.AsBool(), nil
}

// blockRole is the role a graph's weight names, in the tensor names a
// model.json's tensors map onto: attn_q for attn_q.weight, attn_q.bias for
// itself.
func (v tensorNames) blockRole(name string) (jlm.Role, bool) {
	if v.tower {
		if r, ok := v.roles[name]; ok {
			return r, true
		}
	}
	if r, ok := v.roleOf(name + ".weight"); ok {
		return r, true
	}
	if r, ok := v.roleOf(name); ok {
		return r, true
	}
	// A decision head's block names its block (dec.blk.N.), as the source
	// does: its role is the one identify reads there.
	if strings.HasPrefix(name, "dec.blk.") {
		for _, n := range []string{name + ".weight", name} {
			if r, _, _, err := v.identify(n); err == nil {
				return r, true
			}
		}
	}
	// A tensor the converter makes, by splitting, folding or gathering, has
	// the container's name alone (ssm_x.dt of ssm_x, v.clamp of a block's
	// clipped linears' bounds). The token blocks' roles are the low codes and
	// a picture's blocks' the high ones, and a role no source names is
	// reachable only here.
	for _, rng := range [2][2]jlm.Role{{1, 2048}, {65024, 65535}} {
		for r := rng[0]; r <= rng[1]; r++ {
			if r.Valid() && r.String() == name {
				return r, true
			}
		}
	}
	return 0, false
}

// StateBlockGraphs states every block's graph in c from g, held to the
// tensors s stores for it: the trunk's, the head blocks' and the
// prediction blocks'. Each feature a block takes is added to taken where it
// is not nil (FeaturesOf).
func StateBlockGraphs(c *Config, from *jlm.Source, g *mjGraph, src jinja.Value, taken map[string]bool) error {
	return stateBlockGraphs(c, newSource(from), g, src, taken)
}

// stateBlockGraphs is StateBlockGraphs for a conversion in progress, which
// holds what it has staged about the prompt's runs beside the container's
// source.
func stateBlockGraphs(c *Config, s *source, g *mjGraph, src jinja.Value, taken map[string]bool) error {
	np := predictionBlocks(c.Config, s.Tensors)
	if c.HeadBlocks() != 0 && np != 0 {
		return fmt.Errorf("convert: %d head blocks beside %d prediction blocks, which both follow the trunk", c.HeadBlocks(), np)
	}
	// The rotary ops turn by the factors stated per pair.
	if err := StateRotary(c.Config, s.Source); err != nil {
		return err
	}
	names, err := readTensorNames()
	if err != nil {
		return err
	}
	used, err := usedGraphs(g)
	if err != nil {
		return err
	}
	n := int(c.NLayer + c.HeadBlocks() + np)
	var out jlm.BlockGraphs
	at := map[string]uint16{}
	// A page's tensors are bound by one of the blocks reading it: a looped
	// layer's later passes may read what its first does not.
	unbound := map[int][]jlm.Role{}
	for li := range n {
		bg, u, err := blockGraphOf(c.Config, s, li, li, jlm.OwnerTokens, g, used, src, names, taken)
		if err != nil {
			return fmt.Errorf("convert: block %d's stated graph: %w", li, err)
		}
		pg := c.PageOf(li)
		if prev, ok := unbound[pg]; ok {
			u = slices.DeleteFunc(u, func(r jlm.Role) bool { return !slices.Contains(prev, r) })
		}
		unbound[pg] = u
		b, err := graph.Encode(bg)
		if err != nil {
			return err
		}
		i, ok := at[string(b)]
		if !ok {
			if len(out.Graphs) > math.MaxUint16 {
				return fmt.Errorf("convert: more than %d distinct block graphs", math.MaxUint16)
			}
			i = uint16(len(out.Graphs))
			at[string(b)] = i
			out.Graphs = append(out.Graphs, string(b))
		}
		out.Of = append(out.Of, i)
	}
	for li := range n {
		if u := unbound[c.PageOf(li)]; len(u) != 0 {
			return fmt.Errorf("convert: block %d's stated graph: the block stores %v, which no graph of its page binds", li, u)
		}
	}
	c.Blocks = out
	return nil
}

// StateBlocksAs states the blocks' graphs of s, a source written by hand
// rather than read from a file, as FromGGUF states those of a file of the
// GGUF architecture arch whose keys past the architecture's prefix are keys:
// by arch's library graph, over each block's config and tensors. An
// architecture whose library file states no graph states none.
func StateBlocksAs(from *jlm.Source, arch string, keys map[string]int64) error {
	s := newSource(from)
	g, err := ggufGraph(arch)
	if err != nil || g == nil {
		return err
	}
	d := jinja.NewDict()
	for k, v := range keys {
		d.AsDict().Set(k, jinja.NewInt(v))
	}
	if err := stateBlockGraphs(&Config{Config: s.Config}, s, g, d, nil); err != nil {
		return err
	}
	return StateFront(s.Config, s.Source, nil)
}

// usedGraphs are the library's graphs g's uses name, in their order.
func usedGraphs(g *mjGraph) ([]*mjGraph, error) {
	if len(g.Use) == 0 {
		return nil, nil
	}
	files, err := libraryFiles()
	if err != nil {
		return nil, err
	}
	var out []*mjGraph
	for _, u := range g.Use {
		i := slices.IndexFunc(files, func(mj *modelJSON) bool { return mj.name == "convert/models/"+u.Graph+".json" })
		if i < 0 || files[i].Graph == nil || len(files[i].Graph.Use) != 0 {
			return nil, fmt.Errorf("convert: a graph uses %q, which states no graph of the library's own", u.Graph)
		}
		out = append(out, files[i].Graph)
	}
	return out, nil
}

// blockGraphOf is block li's graph as g states it, or as the first of used
// (g.Use's graphs) whose condition holds for it, each feature it takes added
// to taken where that is not nil.
// Two coordinates name the block and they are not the same number: local is
// its place in its own inventory, which indexes its configuration, names the
// recipe's layer and finds its weights; global is its place in the model's one
// block space, which is the graph's identity and the number a reference to
// another block's history is read by. They differ for every inventory but the
// token blocks', whose base is zero.
func blockGraphOf(c *jlm.Config, s *source, local, global int, own jlm.Owner, g *mjGraph, used []*mjGraph,
	src jinja.Value, names tensorNames, taken map[string]bool) (*graph.Graph, []jlm.Role, error) {
	bf := blockFactsOf(c, s, local, own, names)
	bf.src = src
	uses, err := g.withFacts(bf.vars())
	if err != nil {
		return nil, nil, err
	}
	for i, u := range g.Use {
		on, err := g.flag(u.If, uses)
		if err != nil {
			return nil, nil, fmt.Errorf("use %d: %w", i, err)
		}
		if on {
			g = used[i]
			break
		}
	}
	if taken != nil && g.Streams != nil {
		taken[streamsFeature] = true
	}
	b := graph.NewBlock(global)
	if err := g.run(b, g.Block, bf, local, global-local, taken); err != nil {
		return nil, nil, err
	}
	if err := graph.Verify(b.G, bf.facts); err != nil {
		return nil, nil, err
	}
	return b.G, graph.Unbound(b.G, bf.facts), nil
}

// run emits steps into b over bf's facts as block li's, each feature a step
// takes added to taken where that is not nil.
// base is where li's inventory begins in the model's one block space, which a
// reference to another block's history is read by: the statement names such a
// block by its place in its own inventory, and the reference carries its place
// in the model's. The token blocks begin at zero and the two are the same
// number there.
func (g *mjGraph) run(b *graph.Builder, steps []mjBlockOp, bf *blockFacts, li, base int, taken map[string]bool) error {
	vals := map[string]graph.ValueID{}
	hists := map[string]graph.StateRef{}
	marks := map[string]int{}
	lists := map[string][]graph.ValueID{}
	codes := map[graph.ValueID][2]graph.ValueID{}
	facts, err := g.withFacts(bf.vars())
	if err != nil {
		return err
	}
	vars := facts
	num := func(x string) (float64, error) { return g.num(x, vars) }
	ops, err := g.unrolled(steps, facts, nil)
	if err != nil {
		return err
	}
	for i, o := range ops {
		vars = o.with(facts)
		written := o
		var err error
		if o, err = g.named(o, vars); err != nil {
			return fmt.Errorf("op %d (%s): %w", i, o.Op, err)
		}
		if o.If != "" {
			on, err := g.flag(o.If, vars)
			if err != nil {
				return fmt.Errorf("op %d (%s): %w", i, o.Op, err)
			}
			if !on {
				continue
			}
		}
		if taken != nil {
			f, err := opFeature(written)
			if err != nil {
				return err
			}
			taken[f] = true
		}
		in := make([]graph.ValueID, len(o.In))
		for k, v := range o.In {
			id, ok := vals[v]
			if !ok {
				return fmt.Errorf("op %d (%s) reads %q, which no op this block runs names", i, o.Op, v)
			}
			in[k] = id
		}
		// An op whose OWN weight the model does not hold is not a step the
		// model takes: what would have been its output is its input. A norm
		// the model holds no weight for is no norm, and running it over no
		// weight at all would be a step the reference never takes. A later
		// weight left out is an op that runs without it -- a matvec with no
		// bias is still that matvec.
		own := ""
		if st, ok := graphSteps()[o.Op]; ok && st[2] >= 1 {
			// Only an op the language says NEEDS a weight is defined by it.
			// Attention takes sinks it may not hold and is still attention;
			// a norm with no weight is not a norm.
			switch {
			case len(o.W) != 0:
				own = o.W[0]
			case len(o.Bind) != 0:
				own = o.Bind[0].W
			}
		}
		// An emitted op states no weight count -- it is the generic emitter,
		// and what it binds is the statement's -- so the count cannot say
		// which weight defines it. One binding can: an emit over a single
		// weight IS that weight's op, and a statement that marks it with ?
		// has said so itself. This is the elementwise scale a family applies
		// where a reference folds it into the weight beside it, and whether
		// it is a step depends on which of the two a source carries.
		// An emitted op states no weight count -- it is the generic emitter,
		// and what it binds is the statement's -- so the count cannot say
		// which weight defines it. One binding can: an emit over a single
		// weight IS that weight's op, and a statement that marks it with ?
		// has said so itself. This is the elementwise scale a family applies
		// where a reference folds it into the weight beside it, and whether
		// it is a step depends on which of the two a source carries.
		if own == "" && o.Op == "emit" && len(o.Bind) == 1 {
			own = o.Bind[0].W
		}
		if strings.HasSuffix(own, "?") {
			r, _ := bf.names.blockRole(strings.TrimSuffix(own, "?"))
			if _, held := bf.facts.Inventory[r]; !held {
				if len(in) != 1 || o.Out == "" {
					return fmt.Errorf("op %d (%s) states its own weight %q as one the model may not hold, "+
						"and takes %d values and writes %q: an op that may be left out reads one value and writes one",
						i, o.Op, own, len(in), o.Out)
				}
				vals[o.Out] = in[0]
				continue
			}
		}
		var w []jlm.Role
		for _, name := range o.W {
			r, _ := bf.names.blockRole(strings.TrimSuffix(name, "?"))
			if _, ok := bf.facts.Inventory[r]; !ok && strings.HasSuffix(name, "?") {
				continue
			}
			w = append(w, r)
		}
		var reads []graph.StateRef
		for _, h := range o.Hist {
			r, ok := hists[h]
			if !ok {
				return fmt.Errorf("op %d (%s) reads history %q, which no op this block runs appends", i, o.Op, h)
			}
			reads = append(reads, r)
		}
		var y graph.ValueID
		switch o.Op {
		case "in":
			width, err := num(o.Width)
			if err != nil {
				return err
			}
			y = b.In(o.Out, int(width))
			// An input whose rows are known when the graph is built states
			// them: a chained tower's block reads the rows the block before
			// it left, and that is a number, not the call's live count.
			if o.Rows != "" {
				n, err := num(o.Rows)
				if err != nil {
					return err
				}
				b.G.Values[y].Rows = int(n)
			}
		case "norm":
			eps := bf.eps
			if o.Eps != "" {
				var err error
				if eps, err = num(o.Eps); err != nil {
					return err
				}
			}
			y = b.Norm(in[0], w[0], eps)
		case "layer_norm":
			eps := bf.eps
			if o.Eps != "" {
				var err error
				if eps, err = num(o.Eps); err != nil {
					return err
				}
			}
			y = b.LayerNorm(in[0], w[0], eps, w[1:]...)
		case "head_norm":
			hd := bf.headDim
			if o.Width != "" {
				n, err := num(o.Width)
				if err != nil {
					return err
				}
				hd = int(n)
			}
			y = b.HeadNorm(in[0], w[0], hd, bf.eps)
		case "matvec":
			rows, err := num(o.Rows)
			if err != nil {
				return err
			}
			q8 := false
			if o.Int8 != "" {
				if q8, err = g.flag(o.Int8, vars); err != nil {
					return fmt.Errorf("op %d (matvec): %w", i, err)
				}
			}
			if !q8 {
				y = b.MatVec(widened(b, in[0], w[0], bf.facts), w[0], int(rows), w[1:]...)
				break
			}
			q, ok := codes[in[0]]
			if !ok {
				q[0], q[1] = b.Int8Codes(in[0])
				codes[in[0]] = q
			}
			y = b.Map("scaled", graph.Attrs{Fn: graph.MapMul}, nil, int(rows), b.MatVec(q[0], w[0], int(rows)), q[1])
			for _, br := range w[1:] {
				y = b.Map("biased", graph.Attrs{Fn: graph.MapAdd}, []graph.Binding{{Role: br, K: int(rows)}}, int(rows), y)
			}
		case "add":
			alpha := 0.0
			if o.Alpha != "" {
				var err error
				if alpha, err = num(o.Alpha); err != nil {
					return err
				}
			}
			if alpha != 0 && alpha != 1 {
				y = b.Emit(graph.OpAdd, in, []graph.Result{{Name: "sum", Width: b.G.Values[in[0]].Width}}, nil,
					graph.Attrs{Alpha: alpha}, nil, nil)[0]
			} else {
				y = b.Add(in[0], in[1])
			}
		case "rope":
			a, err := bf.ropeOf(g, o, vars)
			if err != nil {
				return err
			}
			if a, err = overridden(a, g, o, vars); err != nil {
				return fmt.Errorf("op %d (rope): %w", i, err)
			}
			name := o.Name
			if name == "" {
				name = "rope"
			}
			y = b.Emit(graph.OpRope, in, []graph.Result{{Name: name, Width: b.G.Values[in[0]].Width}}, nil, a, nil, nil)[0]
		case "rope_table":
			a, err := bf.ropeOf(g, o, vars)
			if err != nil {
				return err
			}
			if a, err = overridden(a, g, o, vars); err != nil {
				return fmt.Errorf("op %d (rope_table): %w", i, err)
			}
			y = b.RopeTableAt(a, a.Span)
		case "kv_append":
			at := 0.0
			if o.At != "" {
				var err error
				if at, err = num(o.At); err != nil {
					return err
				}
			}
			a, err := overridden(graph.Attrs{}, g, o, vars)
			if err != nil {
				return fmt.Errorf("op %d (kv_append): %w", i, err)
			}
			if at < 0 || at != math.Trunc(at) || at > math.MaxUint8 {
				return fmt.Errorf("op %d appends to history %v, not a history's index", i, at)
			}
			h := uint8(at)
			hists[o.Out] = graph.StateRef{State: graph.StateKV, Hist: h, Version: b.KVAppendEvery(h, in[0], in[1], 0, a.Span)}
			continue
		case "kv_from":
			at, err := num(o.At)
			if err != nil {
				return err
			}
			if at != math.Trunc(at) || at < 0 || int(at) >= li {
				return fmt.Errorf("op %d reads block %v's history, which is not an earlier block's", i, at)
			}
			// Stated in its own inventory, carried in the model's: a run
			// based past the token blocks would otherwise name a token
			// block's history, which is a history of the same shape.
			hists[o.Out] = graph.SharedHistory(base + int(at))
			continue
		case "attend":
			a, err := overridden(bf.attend(), g, o, vars)
			if err != nil {
				return fmt.Errorf("op %d (attend): %w", i, err)
			}
			y = b.AttendWith(in[0], reads[0], a, in[1:], w...)
			at := &b.G.Ops[len(b.G.Ops)-1]
			if at.Kind != graph.OpAttend || len(at.Out) != 1 || at.Out[0] != y {
				return fmt.Errorf("op %d (attend): the attention is not the builder's last op", i)
			}
			at.Reads = append(at.Reads, reads[1:]...)
		case "indexer":
			ix, err := bf.indexer(b, g, o, vars, in[0], in[1])
			if err != nil {
				return fmt.Errorf("op %d (indexer): %w", i, err)
			}
			for part, v := range ix {
				vals[o.Out+"."+part] = v
			}
			continue
		case "select":
			var err error
			if y, err = bf.selected(b, g, o, vars, in, reads); err != nil {
				return fmt.Errorf("op %d (select): %w", i, err)
			}
		case "act":
			width, err := num(o.Width)
			if err != nil {
				return err
			}
			name := o.Name
			if name == "" {
				name = "act"
			}
			if y, err = b.Stated(name, bf.c.ActAt(li), in, int(width), bf.facts); err != nil {
				return fmt.Errorf("op %d's stated activation: %w", i, err)
			}
		case "fn":
			width, err := num(o.Width)
			if err != nil {
				return err
			}
			c := 0.0
			if o.Const != "" {
				if c, err = num(o.Const); err != nil {
					return err
				}
			}
			var e jlm.ExprBuilder
			towerFns()[o.Fn](&e, float32(c))
			name := o.Name
			if name == "" {
				name = o.Fn
			}
			if y, err = b.Stated(name, &jlm.Expr{Terms: e.T}, in, int(width), bf.facts); err != nil {
				return fmt.Errorf("op %d's %s: %w", i, o.Fn, err)
			}
		case "stated":
			var err error
			if y, err = stated(b, bf.c, o, in, bf, num); err != nil {
				return fmt.Errorf("op %d's stated %s: %w", i, o.Of, err)
			}
		case "emit":
			outs, err := emitted(b, g, o, in, reads, bf, vars)
			if err != nil {
				return fmt.Errorf("op %d (%s): %w", i, o.Kind, err)
			}
			for k, r := range o.Outs {
				if r.As != "" {
					vals[r.As] = outs[k]
				}
			}
			if o.Out != "" {
				vals[o.Out] = outs[0]
			}
			continue
		case "history_pool":
			if len(reads) != 1 || len(o.Bind) != 1 || len(o.Outs) != 1 {
				return fmt.Errorf("op %d's history pool reads %d histories through %d bias tables into %d results, not one of each",
					i, len(reads), len(o.Bind), len(o.Outs))
			}
			a, err := overridden(graph.Attrs{}, g, o, vars)
			if err != nil {
				return fmt.Errorf("op %d (history_pool): %w", i, err)
			}
			width, err := num(o.Outs[0].Width)
			if err != nil {
				return err
			}
			bias, _ := bf.names.blockRole(strings.TrimSuffix(o.Bind[0].W, "?"))
			if y, err = historyPool(b, reads[0], a, bias, int(width)); err != nil {
				return fmt.Errorf("op %d (history_pool): %w", i, err)
			}
		case "pool":
			a, err := overridden(graph.Attrs{}, g, o, vars)
			if err != nil {
				return fmt.Errorf("op %d (pool): %w", i, err)
			}
			var ex graph.RowExpr
			rows := 0
			if o.Extent != nil {
				if ex, err = rowExpr(o.Extent, num); err != nil {
					return fmt.Errorf("op %d (pool): %w", i, err)
				}
			} else {
				n, err := num(o.Rows)
				if err != nil {
					return fmt.Errorf("op %d (pool): %w", i, err)
				}
				rows = int(n)
			}
			if y, err = b.Pool(in[0], a.Span, a.GridW, rows, ex, bf.facts); err != nil {
				return fmt.Errorf("op %d (pool): %w", i, err)
			}
		case "frames":
			a, err := overridden(graph.Attrs{}, g, o, vars)
			if err != nil {
				return fmt.Errorf("op %d (frames): %w", i, err)
			}
			width, err := num(o.Width)
			if err != nil {
				return err
			}
			n, err := num(o.Rows)
			if err != nil {
				return err
			}
			eps := 0.0
			if o.Eps != "" {
				if eps, err = num(o.Eps); err != nil {
					return err
				}
			}
			y = graph.Frames(b, in[0], int(width), a.Stride, int(n), eps)
		case "feature_norm":
			drop, err := num(o.Width)
			if err != nil {
				return err
			}
			eps := bf.eps
			if o.Eps != "" {
				if eps, err = num(o.Eps); err != nil {
					return err
				}
			}
			y = graph.FeatureNorm(b, o.Name, in[0], int(drop), eps)
		case "split_sum":
			parts, err := num(o.Parts)
			if err != nil {
				return err
			}
			n, wd := int(parts), b.G.Values[in[0]].Width
			if n < 1 || wd%n != 0 {
				return fmt.Errorf("op %d splits %d into %v parts", i, wd, parts)
			}
			for j := range n {
				s := b.Emit(graph.OpSlice, in, []graph.Result{{Name: o.Name, Width: wd / n}}, nil,
					graph.Attrs{Offset: j * wd / n, Width: wd / n}, nil, nil)[0]
				if j == 0 {
					y = s
				} else {
					y = b.Add(y, s)
				}
			}
		case "let":
			y = in[0]
		case "concat":
			y = in[0]
			if len(in) > 1 {
				w := 0
				for _, v := range in {
					w += b.G.Values[v].Width
				}
				y = b.Emit(graph.OpConcat, in, []graph.Result{{Name: o.Name, Width: w}}, nil, graph.Attrs{}, nil, nil)[0]
			}
		case "expr":
			var err error
			if o.Expr != "" {
				// The same function the program's stated op states, compiled
				// by the same compiler and lowered the same way.
				e, err := statedExpr(o.Expr, o.With, map[string]uint32{"x": 0, "y": 1, "z": 2}, num)
				if err != nil {
					return fmt.Errorf("op %d (expr) %q: %w", i, o.Expr, err)
				}
				width, err := num(o.Width)
				if err != nil {
					return err
				}
				if y, err = b.Stated(o.Name, &e, in, int(width), bf.facts); err != nil {
					return fmt.Errorf("op %d (expr) %q: %w", i, o.Expr, err)
				}
				break
			}
			if y, err = exprOp(b, g, o, in, bf, vars); err != nil {
				return fmt.Errorf("op %d (expr): %w", i, err)
			}
		case "silu_gated":
			name := o.Name
			if name == "" {
				name = "gated"
			}
			y = b.Expr(name, b.G.Values[in[1]].Width, []graph.Term{
				{Fn: graph.MapSigmoid, Args: [3]graph.Arg{{Kind: graph.ArgIn, Index: 0}}},
				{Fn: graph.MapMul, Args: [3]graph.Arg{{Kind: graph.ArgIn, Index: 0}, {Kind: graph.ArgTerm, Index: 0}}},
				{Fn: graph.MapMul, Args: [3]graph.Arg{{Kind: graph.ArgTerm, Index: 1}, {Kind: graph.ArgIn, Index: 1}}},
			}, nil, in...)
		case "silu":
			name := o.Name
			if name == "" {
				name = "silu"
			}
			y = b.Expr(name, b.G.Values[in[0]].Width, []graph.Term{
				{Fn: graph.MapSigmoid, Args: [3]graph.Arg{{Kind: graph.ArgIn, Index: 0}}},
				{Fn: graph.MapMul, Args: [3]graph.Arg{{Kind: graph.ArgIn, Index: 0}, {Kind: graph.ArgTerm, Index: 0}}},
			}, nil, in[0])
		case "sigmoid_mul":
			name := o.Name
			if name == "" {
				name = "gated"
			}
			y = b.Expr(name, b.G.Values[in[1]].Width, []graph.Term{
				{Fn: graph.MapSigmoid, Args: [3]graph.Arg{{Kind: graph.ArgIn, Index: 0}}},
				{Fn: graph.MapMul, Args: [3]graph.Arg{{Kind: graph.ArgTerm, Index: 0}, {Kind: graph.ArgIn, Index: 1}}},
			}, nil, in...)
		case "mark":
			marks[o.Out] = len(b.G.Ops)
			continue
		case "routed":
			b.G.Routed = graph.Region{Lo: marks[o.From], Hi: len(b.G.Ops)}
			continue
		case "out":
			b.Out(in...)
			continue
		case "streams_in":
			xs, bank, err := bf.streamsIn(b, in[0])
			if err != nil {
				return fmt.Errorf("op %d (streams_in): %w", i, err)
			}
			lists[o.Out] = xs
			if bank != 0 {
				vals[o.Out+".bank"] = bank
			}
			continue
		case "stream_read":
			u, err := bf.sub(o.Of)
			if err != nil {
				return fmt.Errorf("op %d (stream_read): %w", i, err)
			}
			side := graph.ValueID(0)
			if len(in) == 3 {
				side = bf.pleOf(b, in[2])
			}
			var ex []graph.ValueID
			if y, ex, err = graph.StreamRead(b, bf.facts, u, lists[o.Streams], in[0], in[1], side, bf.ops(b, g, o, vars)); err != nil {
				return fmt.Errorf("op %d (stream_read): %w", i, err)
			}
			lists[o.Out+".ex"] = ex
		case "stream_writes":
			u, err := bf.sub(o.Of)
			if err != nil {
				return fmt.Errorf("op %d (stream_writes): %w", i, err)
			}
			out, err := graph.StreamWrites(b, bf.facts, u, lists[o.Streams], in[0], lists[o.Ex])
			if err != nil {
				return fmt.Errorf("op %d (stream_writes): %w", i, err)
			}
			unalias(b, out)
			lists[o.Out] = out
			continue
		case "stream_join":
			u, err := bf.sub(o.Of)
			if err != nil {
				return fmt.Errorf("op %d (stream_join): %w", i, err)
			}
			if y, err = graph.StreamJoin(b, bf.facts, u, in[0], in[1], bf.resid(b)); err != nil {
				return fmt.Errorf("op %d (stream_join): %w", i, err)
			}
		case "stream_at":
			k, err := num(o.At)
			if err != nil {
				return err
			}
			xs := lists[o.Streams]
			if int(k) < 0 || int(k) >= len(xs) {
				return fmt.Errorf("op %d reads stream %v of %d", i, k, len(xs))
			}
			y = xs[int(k)]
		case "stream_mix":
			// The head's stated read of every stream, an input a stream.
			n, d := statedStreams(bf.c), int(bf.c.NEmbd)
			xs := make([]graph.ValueID, n)
			xs[0] = b.In("x", d)
			for k := 1; k < n; k++ {
				xs[k] = b.In(fmt.Sprintf("x.%d", k), d)
			}
			var err error
			if y, _, err = graph.StreamRead(b, bf.facts, &bf.c.Streams.Head, xs, xs[0], xs[0], 0, nil); err != nil {
				return fmt.Errorf("op %d (stream_mix): %w", i, err)
			}
		case "expand_streams":
			// The input rows' streams past the first, each its stated
			// expansion of the row or a copy of it, written as they are made.
			for k, p := range bf.c.Streams.Expand {
				if p == nil {
					w := b.G.Values[in[0]].Width
					y = b.Emit(graph.OpSlice, in, []graph.Result{{Name: "stream", Width: w}}, nil, graph.Attrs{Width: w}, nil, nil)[0]
				} else {
					var err error
					if y, err = graph.LowerStated(b, p, in, bf.facts); err != nil {
						return fmt.Errorf("op %d's expansion of stream %d: %w", i, k+1, err)
					}
				}
				b.Out(y)
			}
			continue
		case "out_streams":
			out := slices.Clone(lists[o.Streams])
			if len(in) == 1 {
				out[0] = in[0]
			}
			if k := bf.streamsAt().Bank; k != 0 {
				bank, ok := vals[o.Streams+".bank"]
				if !ok || int(k) >= len(out) {
					return fmt.Errorf("op %d banks into stream %d of %d with no bank copy of %q", i, k, len(out), o.Streams)
				}
				out[k] = bank
			}
			unalias(b, out)
			b.Out(out...)
			continue
		}
		vals[o.Out] = y
	}
	return nil
}

// historyPool pools the history h (rows of a.Width) into width channels over
// windows of a.Span positions, the segments a.Words states four words each
// (windows back, then the offsets of its values and gates in a history row
// and of its biases in a row of the bias table): each channel the sum over
// every segment's positions of the value weighted by the softmax of gate
// plus bias, a position before the first or past the row's own no term.
func historyPool(b *graph.Builder, h graph.StateRef, a graph.Attrs, bias jlm.Role, width int) (graph.ValueID, error) {
	if len(a.Words) == 0 || len(a.Words)%4 != 0 || a.Span < 1 || width < 1 {
		return 0, fmt.Errorf("a pool of %d words over windows of %d into %d", len(a.Words), a.Span, width)
	}
	span := a.Span
	bw := 0
	for i := 0; i < len(a.Words); i += 4 {
		bw = max(bw, int(a.Words[i+3])+width)
	}
	var scores, values []graph.ValueID
	for i := 0; i < len(a.Words); i += 4 {
		back, vo, gate, bo := int(a.Words[i]), int(a.Words[i+1]), int(a.Words[i+2]), int(a.Words[i+3])
		g := b.HistoryRows(h, graph.Attrs{Span: span, Width: a.Width, Offset: gate, Local: back, Const: -math.MaxFloat32}, width)
		t := b.Emit(graph.OpSlice, nil, []graph.Result{{Name: "pool.bias", Width: span * width}}, []graph.Binding{{Role: bias, K: bw, Rows: span}},
			graph.Attrs{HeadDim: bw, Offset: bo, Width: width}, nil, nil)[0]
		scores = append(scores, b.Emit(graph.OpMap, []graph.ValueID{g, t}, []graph.Result{{Name: "pool.score", Width: span * width}}, nil,
			graph.Attrs{Fn: graph.MapAdd}, nil, nil)[0])
		values = append(values, b.HistoryRows(h, graph.Attrs{Span: span, Width: a.Width, Offset: vo, Local: back}, width))
	}
	return b.ColumnSoftmaxSum(scores, values, span, width), nil
}

// emitted is an emit's op on b over in, reading the histories hist: its
// results, weights and attributes evaluated over the block's facts.
func emitted(b *graph.Builder, g *mjGraph, o mjBlockOp, in []graph.ValueID, hist []graph.StateRef, bf *blockFacts,
	vars map[string]jinja.Value) ([]graph.ValueID, error) {
	num := func(x string) (float64, error) { return g.num(x, vars) }
	var outs []graph.Result
	for _, r := range o.Outs {
		w, err := num(r.Width)
		if err != nil {
			return nil, err
		}
		res := graph.Result{Name: r.Name, Width: int(w), Elem: elems()[r.Elem]}
		if r.Rows != "" {
			n, err := num(r.Rows)
			if err != nil {
				return nil, fmt.Errorf("result %q: %w", r.Name, err)
			}
			res.Rows = int(n)
		}
		if r.Extent != nil {
			if res.Extent, err = rowExpr(r.Extent, num); err != nil {
				return nil, fmt.Errorf("result %q: %w", r.Name, err)
			}
		}
		outs = append(outs, res)
	}
	ws, err := bindings(o, bf, num)
	if err != nil {
		return nil, err
	}
	base := graph.Attrs{}
	if o.Gather != nil {
		if base, err = gathered(o.Gather, num, func(x string) ([]float64, error) { return g.list(x, vars) }); err != nil {
			return nil, err
		}
	}
	a, err := overridden(base, g, o, vars)
	if err != nil {
		return nil, err
	}
	if len(o.Terms) > 0 {
		if a.Expr, err = termsOf(o, in, ws, num); err != nil {
			return nil, err
		}
	}
	for _, x := range o.Axes {
		v, err := g.value(x, vars)
		if err != nil {
			return nil, fmt.Errorf("axes: %w", err)
		}
		m, err := scanAxes(v)
		if err != nil {
			return nil, err
		}
		a.Words = append(a.Words, uint64(m))
	}
	reads := slices.Clone(hist)
	var writes []graph.StateRef
	for _, name := range o.Advances {
		st := states()[name]
		v := b.G.StateVersion(st)
		reads, writes = append(reads, graph.StateRef{State: st, Version: v}), append(writes, graph.StateRef{State: st, Version: v + 1})
	}
	return b.Emit(graph.KindNamed(o.Kind), in, outs, ws, a, reads, writes), nil
}

// indexer is the block's stated indexer (jlm.Selection) over its normed
// input n and the attention's query input qIn: its key padded with zeros to
// the width the row caches, its query, and its heads' weight, each where the
// container states it.
func (bf *blockFacts) indexer(b *graph.Builder, g *mjGraph, o mjBlockOp, vars map[string]jinja.Value, n, qIn graph.ValueID) (map[string]graph.ValueID, error) {
	s := bf.c.Selection
	if !s.At(bf.li) {
		return nil, fmt.Errorf("block %d states no selection", bf.li)
	}
	turn := bf.ops(b, g, o, vars)
	ix := map[string]graph.ValueID{}
	if s.Key != nil {
		key, err := graph.LowerValues(b, s.Key, []graph.ValueID{n}, 1, bf.facts, turn)
		if err != nil {
			return nil, fmt.Errorf("the indexer's key: %w", err)
		}
		k := key[s.Key.Out]
		if w, kw := b.G.Values[k].Width, int(s.KeyWidth); w < kw {
			cut := b.Emit(graph.OpSlice, []graph.ValueID{k}, []graph.Result{{Name: "idx.k.pad.cut", Width: kw - w}}, nil,
				graph.Attrs{HeadDim: w, Width: kw - w}, nil, nil)[0]
			pad := b.Map("idx.k.pad", graph.Attrs{Fn: graph.MapMul}, nil, kw-w, cut)
			k = b.Emit(graph.OpConcat, []graph.ValueID{k, pad}, []graph.Result{{Name: "idx.k.row", Width: kw}}, nil, graph.Attrs{}, nil, nil)[0]
		}
		ix["key"] = k
	}
	q, err := graph.LowerValues(b, s.Query, []graph.ValueID{n, qIn}, 1, bf.facts, turn)
	if err != nil {
		return nil, fmt.Errorf("the indexer's query: %w", err)
	}
	ix["query"] = q[s.Query.Out]
	if s.Weight != nil {
		w, err := graph.LowerValues(b, s.Weight, []graph.ValueID{n}, 1, bf.facts, turn)
		if err != nil {
			return nil, fmt.Errorf("the indexer's weight: %w", err)
		}
		ix["weight"] = w[s.Weight.Out]
	}
	return ix, nil
}

// selected is the positions the block's indexer query in[0] (weighted by
// in[1] where given) selects from h[0], whose rows carry its key where o's
// attributes say (Offset, Width); pooled, ranked by the entries of h[1].
func (bf *blockFacts) selected(b *graph.Builder, g *mjGraph, o mjBlockOp, vars map[string]jinja.Value, in []graph.ValueID, h []graph.StateRef) (graph.ValueID, error) {
	s := bf.c.Selection
	if !s.At(bf.li) {
		return 0, fmt.Errorf("block %d states no selection", bf.li)
	}
	a, err := overridden(graph.Attrs{NHead: int(s.Heads), NKVHead: int(s.Groups), HeadDim: int(s.HeadDim),
		Span: int(s.Block), TopK: int(s.Keep), Local: int(s.Local)}, g, o, vars)
	if err != nil {
		return 0, err
	}
	pooled := s.Rank == jlm.RankPooled
	if s.Rank == jlm.RankPooledAtStep || pooled != (len(h) == 2) || len(h) > 2 {
		return 0, fmt.Errorf("a selection ranked %d reading %d histories: a pooled one reads its history and its pooled keys'", s.Rank, len(h))
	}
	if pooled {
		a.Fn = graph.MapMax
		return b.SelectPooled(in[0], h[0], h[1], a), nil
	}
	if s.Relu {
		a.Fn = graph.MapMax
	}
	return b.Select(in[0], h[0], a, in[1:]...), nil
}

// ops lowers the stated ops only a block has: its rotary at the row's
// position in the stated layout from the element the op states, with the
// attributes the recipe's op o overrides, nothing on a block that turns
// none; and the ops over its recurrent state's tail, each at its place past
// the rule's state in the order they come.
func (bf *blockFacts) ops(b *graph.Builder, g *mjGraph, o mjBlockOp, vars map[string]jinja.Value) func([]graph.ValueID, *jlm.StatedOp) (graph.ValueID, error) {
	cursor := 0
	return func(ins []graph.ValueID, op *jlm.StatedOp) (graph.ValueID, error) {
		switch op.Code {
		case jlm.TOpRope:
		case jlm.TOpNGramRows, jlm.TOpTailConv:
			if bf.li >= len(bf.c.LayerKinds) || !bf.c.LayerKinds[bf.li].Recurrent() {
				return 0, fmt.Errorf("block %d keeps a recurrent tail and is no recurrent block", bf.li)
			}
			base := int(bf.c.SSM.NHeadV) * bf.vDim() * int(bf.c.SSM.StateSize)
			v, kept, err := graph.TailOp(b, ins, op, base+cursor, bf.stateSpan())
			cursor += kept
			return v, err
		default:
			return 0, fmt.Errorf("a stated graph's block op %d: %w", op.Code, ErrNotImplemented)
		}
		v := ins[0]
		if !bf.ropeAt() {
			return v, nil
		}
		a, err := bf.ropeOf(g, o, vars)
		if err != nil {
			return 0, err
		}
		switch op.Chain {
		case jlm.RopeNormal:
			a.Layout = graph.RopeNorm
		case jlm.RopeNeox:
			a.Layout = graph.RopeNeox
		}
		a.HeadDim, a.Offset = int(op.Span), int(op.Offset)
		if a, err = overridden(a, g, o, vars); err != nil {
			return 0, err
		}
		return b.Emit(graph.OpRope, []graph.ValueID{v}, []graph.Result{{Name: "rope", Width: b.G.Values[v].Width}}, nil, a, nil, nil)[0], nil
	}
}

// srcKeys is the source's keys as a recipe reads them, none where the
// conversion supplies none.
func (bf *blockFacts) srcKeys() jinja.Value {
	if bf.src.IsDict() {
		return bf.src
	}
	return jinja.NewDict()
}

// statedStreams is the residual streams the container states, where they
// are the model's every stream (no hyper-connection multiple beyond them);
// 0 for a model of one.
func statedStreams(c *jlm.Config) int {
	n := int(c.Streams.N)
	if n < 2 || int(c.HCMult) > n {
		return 0
	}
	return n
}

// streamsAt is the block's stated streams (jlm.Streams), zero where the
// container states none for it.
func (bf *blockFacts) streamsAt() jlm.BlockStreams {
	if bf.li < len(bf.c.Streams.Blocks) {
		return bf.c.Streams.Blocks[bf.li]
	}
	return jlm.BlockStreams{}
}

// streamsIn is the block's residual streams as its graph reads them: x as
// stream 0, an input a stream past it, and, where the block banks its input
// into a stream, a copy of x for it.
func (bf *blockFacts) streamsIn(b *graph.Builder, x graph.ValueID) ([]graph.ValueID, graph.ValueID, error) {
	n := int(bf.c.Streams.N)
	if n < 2 || bf.li >= len(bf.c.Streams.Blocks) {
		return nil, 0, fmt.Errorf("block %d: the container states %d streams for %d blocks", bf.li, n, len(bf.c.Streams.Blocks))
	}
	w := b.G.Values[x].Width
	xs := []graph.ValueID{x}
	for k := 1; k < n; k++ {
		xs = append(xs, b.In(fmt.Sprintf("x.%d", k), w))
	}
	var bank graph.ValueID
	if bf.streamsAt().Bank != 0 {
		bank = b.Emit(graph.OpSlice, []graph.ValueID{x}, []graph.Result{{Name: "stream", Width: w}}, nil, graph.Attrs{Width: w}, nil, nil)[0]
	}
	return xs, bank, nil
}

// sub is the block's stated statement for sublayer name (pre, attn, ffn).
func (bf *blockFacts) sub(name string) (*jlm.SubStreams, error) {
	if bf.li >= len(bf.c.Streams.Blocks) {
		return nil, fmt.Errorf("block %d: the container states no streams for it", bf.li)
	}
	s := &bf.c.Streams.Blocks[bf.li]
	switch name {
	case "pre":
		return &s.Pre, nil
	case "attn":
		return &s.Attn, nil
	case "ffn":
		return &s.FFN, nil
	}
	return nil, fmt.Errorf("%q is not a sublayer's streams", name)
}

// pleOf is the part of the side input a stream read takes: its per-layer
// inputs, past the taps' rows where the side carries both.
func (bf *blockFacts) pleOf(b *graph.Builder, side graph.ValueID) graph.ValueID {
	c := bf.c
	taps, ple := bf.taps*int(c.NEmbd), int(c.NLayer)*int(c.PLEDim)
	if taps == 0 || ple == 0 {
		return side
	}
	return b.Emit(graph.OpSlice, []graph.ValueID{side}, []graph.Result{{Name: "side.ple", Width: ple}}, nil,
		graph.Attrs{Offset: taps, Width: ple}, nil, nil)[0]
}

// resid is the block's residual sum: scaled where the model scales it.
func (bf *blockFacts) resid(b *graph.Builder) func(x, y graph.ValueID) graph.ValueID {
	return func(x, y graph.ValueID) graph.ValueID {
		if s := float64(bf.c.ResidualScale); s != 0 && s != 1 {
			return b.Emit(graph.OpAdd, []graph.ValueID{x, y}, []graph.Result{{Name: "sum", Width: b.G.Values[x].Width}}, nil,
				graph.Attrs{Alpha: s}, nil, nil)[0]
		}
		return b.Add(x, y)
	}
}

// keyWidth is the width a selection's key takes in the row, 0 for none.
func keyWidth(s *jlm.Selection) uint32 {
	if s == nil {
		return 0
	}
	return s.KeyWidth
}

// selectDim is the width of a selection's key and query heads, 0 for none.
func selectDim(s *jlm.Selection) uint32 {
	if s == nil {
		return 0
	}
	return s.HeadDim
}

// selectBlock is the positions a selection ranks as a block, 0 for none.
func selectBlock(s *jlm.Selection) uint32 {
	if s == nil {
		return 0
	}
	return s.Block
}

// overridden is a with each attribute o states set over it.
func overridden(a graph.Attrs, g *mjGraph, o mjBlockOp, vars map[string]jinja.Value) (graph.Attrs, error) {
	for f, x := range o.Attr {
		v, err := g.value(x, vars)
		if err != nil {
			return a, fmt.Errorf("attribute %s: %w", f, err)
		}
		if err := setAttr(&a, f, v); err != nil {
			return a, err
		}
	}
	if len(o.Words) == 0 {
		return a, nil
	}
	a.Words = make([]uint64, len(o.Words))
	for k, x := range o.Words {
		n, err := g.num(x, vars)
		if err != nil {
			return a, fmt.Errorf("word %d: %w", k, err)
		}
		if n < 0 || n != math.Trunc(n) || n > math.MaxUint32 {
			return a, fmt.Errorf("word %d is %v, not a count", k, n)
		}
		a.Words[k] = uint64(n)
	}
	return a, nil
}

// exprOp is an expr's op on b over in: its terms with their constants
// evaluated over the block's facts, and its bound vectors.
func exprOp(b *graph.Builder, g *mjGraph, o mjBlockOp, in []graph.ValueID, bf *blockFacts, vars map[string]jinja.Value) (graph.ValueID, error) {
	num := func(x string) (float64, error) { return g.num(x, vars) }
	width, err := num(o.Width)
	if err != nil {
		return 0, err
	}
	ws, err := bindings(o, bf, num)
	if err != nil {
		return 0, err
	}
	terms, err := termsOf(o, in, ws, num)
	if err != nil {
		return 0, err
	}
	name := o.Name
	if name == "" {
		name = "expr"
	}
	return b.Expr(name, int(width), terms, ws, in...), nil
}

// termsOf is o's stated terms over operands in and bound vectors ws.
func termsOf(o mjBlockOp, in []graph.ValueID, ws []graph.Binding, num func(string) (float64, error)) ([]graph.Term, error) {
	var terms []graph.Term
	for _, tm := range o.Terms {
		t := graph.Term{Fn: fnNamed(tm.Fn)}
		for k, a := range tm.Args {
			switch {
			case a.In != nil:
				if *a.In >= len(in) {
					return nil, fmt.Errorf("a term reads operand %d of %d", *a.In, len(in))
				}
				t.Args[k] = graph.Arg{Kind: graph.ArgIn, Index: *a.In}
			case a.Term != nil:
				t.Args[k] = graph.Arg{Kind: graph.ArgTerm, Index: *a.Term}
			case a.W != nil:
				if *a.W >= len(ws) {
					return nil, fmt.Errorf("a term reads vector %d of %d bound", *a.W, len(ws))
				}
				t.Args[k] = graph.Arg{Kind: graph.ArgWeight, Index: *a.W, Elem: a.Elem}
			case a.State:
				t.Args[k] = graph.Arg{Kind: graph.ArgState}
			case a.Sum != nil:
				t.Args[k] = graph.Arg{Kind: graph.ArgSum, Index: *a.Sum}
			default:
				c, err := num(a.Const)
				if err != nil {
					return nil, err
				}
				t.Args[k] = graph.Arg{Kind: graph.ArgConst, Const: c}
			}
		}
		terms = append(terms, t)
	}
	return terms, nil
}

// scanAxes is the axes v names, space separated (graph.ScanAxis).
func scanAxes(v jinja.Value) (graph.ScanAxis, error) {
	if !v.IsString() {
		return 0, fmt.Errorf("axes %v are not names", v)
	}
	var m graph.ScanAxis
	for _, n := range strings.Fields(v.AsString()) {
		ax, ok := map[string]graph.ScanAxis{"head": graph.ScanHead, "group": graph.ScanGroup, "cycle": graph.ScanCycle, "row": graph.ScanRow, "col": graph.ScanCol}[n]
		if !ok || m&ax != 0 {
			return 0, fmt.Errorf("axes %q: %q is not an axis or names one twice", v.AsString(), n)
		}
		m |= ax
	}
	return m, nil
}

// bindings are an op's stated weights: each tensor at the shape stated, or
// at the shape it is stored at where none is; a ? name where stored.
func bindings(o mjBlockOp, bf *blockFacts, num func(string) (float64, error)) ([]graph.Binding, error) {
	var ws []graph.Binding
	for _, bd := range o.Bind {
		r, _ := bf.names.blockRole(strings.TrimSuffix(bd.W, "?"))
		sh, held := bf.facts.Inventory[r]
		if !held && strings.HasSuffix(bd.W, "?") {
			continue
		}
		if bd.K == "" {
			ws = append(ws, graph.Binding{Role: r, K: sh.K, Rows: sh.Rows})
			continue
		}
		bn := graph.Binding{Role: r}
		for _, f := range []bindingsRow{{bd.K, &bn.K}, {bd.Rows, &bn.Rows}, {bd.Sheets, &bn.Sheets}} {
			if f.x == "" {
				continue
			}
			v, err := num(f.x)
			if err != nil {
				return nil, err
			}
			*f.to = int(v)
		}
		ws = append(ws, bn)
	}
	return ws, nil
}

type bindingsRow struct {
	x  string
	to *int
}

// stated is a stated op's value: the router's score, an expression over
// the logits, or the delta rule's decay or gate, programs lowered as the
// graph's ops (one of no op is the input it names).
func stated(b *graph.Builder, c *jlm.Config, o mjBlockOp, in []graph.ValueID, bf *blockFacts,
	num func(string) (float64, error)) (graph.ValueID, error) {
	name := o.Name
	if name == "" {
		name = o.Of
	}
	var p *jlm.Program
	switch o.Of {
	case "router_score", "router_weight":
		width, err := num(o.Width)
		if err != nil {
			return 0, err
		}
		e := &c.RouterScore
		if o.Of == "router_weight" {
			e = &c.RouterWeight
		}
		return b.Stated(name, e, in, int(width), bf.facts)
	case "qkv_act":
		return b.Stated(name, c.QKVAct(), in, b.G.Values[in[0]].Width, bf.facts)
	case "delta_decay":
		p = c.DeltaDecay
	case "delta_gate":
		p = c.DeltaGate
	}
	if p == nil {
		return 0, fmt.Errorf("the container states no %s", o.Of)
	}
	if len(p.Ops) == 0 {
		if int(p.Out) >= len(in) {
			return 0, fmt.Errorf("a program of no op naming input %d of %d", p.Out, len(in))
		}
		return in[p.Out], nil
	}
	return graph.LowerProgram(b, p, in, 1, bf.facts)
}

// attrSettable says a stated op may set an attribute of type t: a number, a
// flag, or a function by its name.
func attrSettable(t reflect.Type) bool {
	switch t.Kind() {
	case reflect.Int, reflect.Float64, reflect.Bool, reflect.Uint8:
		return true
	case reflect.Slice:
		// A list of small whole numbers: a rotary's pair map (Attrs.Axes),
		// which says the axis each pair turns by. The op that reads it is
		// lowered already; what was missing was a statement's way to say it.
		return t.Elem().Kind() == reflect.Uint8
	}
	return false
}

// setAttr sets a's field f to v, an expression's value: an integer field
// an integral number, a function its name.
func setAttr(a *graph.Attrs, f string, v jinja.Value) error {
	fv := reflect.ValueOf(a).Elem().FieldByName(f)
	if !fv.IsValid() || !attrSettable(fv.Type()) {
		return fmt.Errorf("%q is not an attribute a stated op sets", f)
	}
	if fv.Kind() == reflect.Slice {
		if !v.IsList() {
			return fmt.Errorf("attribute %s is %v, not a list", f, v)
		}
		l := v.AsList()
		out := reflect.MakeSlice(fv.Type(), l.Len(), l.Len())
		for i := range l.Len() {
			x := l.Get(i)
			if !x.IsInt() || x.AsInt() < 0 || x.AsInt() > 255 {
				return fmt.Errorf("attribute %s element %d is %v, not a number of one byte", f, i, x)
			}
			out.Index(i).SetUint(uint64(x.AsInt()))
		}
		fv.Set(out)
		return nil
	}
	if fv.Type() == reflect.TypeOf(jlm.Fn(0)) {
		var fn jlm.Fn
		if v.IsString() {
			fn = fnNamed(v.AsString())
		}
		if fn == 0 {
			return fmt.Errorf("attribute %s is %v, not a function's name", f, v)
		}
		fv.SetUint(uint64(fn))
		return nil
	}
	if fv.Kind() == reflect.Bool {
		if !v.IsBool() {
			return fmt.Errorf("attribute %s is %v, not a flag", f, v)
		}
		fv.SetBool(v.AsBool())
		return nil
	}
	var n float64
	switch {
	case v.IsInt():
		n = float64(v.AsInt())
	case v.IsFloat():
		n = v.AsFloat()
	default:
		return fmt.Errorf("attribute %s is %v, not a number", f, v)
	}
	switch fv.Kind() {
	case reflect.Float64:
		fv.SetFloat(n)
	case reflect.Int:
		if n != math.Trunc(n) || math.IsInf(n, 0) {
			return fmt.Errorf("attribute %s is %v, not an integer", f, n)
		}
		fv.SetInt(int64(n))
	case reflect.Uint8:
		if n != math.Trunc(n) || n < 0 || n > math.MaxUint8 {
			return fmt.Errorf("attribute %s is %v, not a small integer", f, n)
		}
		fv.SetUint(uint64(n))
	}
	return nil
}

// fnNamed is the function named name, 0 for none.
func fnNamed(name string) jlm.Fn {
	for f := jlm.Fn(1); f < math.MaxUint8; f++ {
		if s := f.String(); s == name {
			return f
		} else if strings.HasPrefix(s, "fn") {
			return 0
		}
	}
	return 0
}

// unalias writes a copy into each stream of xs, a block's streams, that
// holds another stream's input or a value an earlier stream holds: a
// stream's input and output are one buffer, so a value two streams hold
// would be written to one of them alone. A copy taken where the streams are
// written reads the input before any output is written over it.
func unalias(b *graph.Builder, xs []graph.ValueID) {
	for k, v := range xs {
		j := slices.Index(b.G.In, v)
		if (j < 0 || j == k || j >= len(xs)) && slices.Index(xs, v) == k {
			continue
		}
		w := b.G.Values[v].Width
		xs[k] = b.Emit(graph.OpSlice, []graph.ValueID{v}, []graph.Result{{Name: "stream", Width: w}}, nil, graph.Attrs{Width: w}, nil, nil)[0]
	}
}

// blockFacts are what a block's graph is stated over: the block's tensors
// and its geometry, attention and rotary as the container's config states
// them, as the engine read them before the converter stated its graphs
// (model.Config).
type blockFacts struct {
	c       *jlm.Config
	li      int
	facts   graph.Facts
	dense   map[jlm.Role]bool
	headDim int
	eps     float64
	// taps is how many blocks add a picture's tap rows: the tower's taps.
	taps int
	// src is the source's own keys (a GGUF's architecture keys, a
	// config.json's), which a recipe reads where the model states a value.
	src jinja.Value
	// names is the tensor-name vocabulary a recipe's weights are read in.
	names tensorNames
	// part is a part outside the blocks the facts state (frontFacts), nil
	// for a block's.
	part *frontPart
	// tower is the tower's own facts, for a picture's entry and head: its
	// geometry, its tensors' shapes and the markers its statement reads. A
	// block's is empty.
	tower map[string]jinja.Value
	// own is the inventory these facts are of: a window over rows that each
	// read every other means one thing to the blocks something other than a
	// token runs and another to a token's.
	own jlm.Owner
}

// blockFactsOf is what the container stores for block li of the inventory
// own, as a graph of that block binds it. Which inventory is the caller's to
// say: two inventories hold a block li, and a graph built from the other
// one's tensors binds the same roles at the same shapes.
func blockFactsOf(c *jlm.Config, s *source, li int, own jlm.Owner, names tensorNames) *blockFacts {
	bf := &blockFacts{c: c, li: li, facts: graph.Facts{Inventory: map[jlm.Role]graph.Shape{}}, dense: map[jlm.Role]bool{},
		headDim: int(c.HeadDimAt(li)), eps: float64(c.RMSEps), names: names, own: own}
	if s.front != nil && s.front.Statement != nil {
		bf.taps = len(s.front.Statement.Taps)
	}
	tables := map[jlm.Role]graph.Shape{}
	for _, t := range s.Tensors {
		if t.Block == jlm.DenseBlock {
			// A run reads the tensors of its OWN inventory, the ones beside
			// its blocks among them. A picture's blocks that saw the token
			// model's would turn by its rope frequencies -- a table of the
			// wrong model, read because both are dense.
			if t.Owner == own {
				bf.dense[t.Role] = true
				if t.RowTable && t.NDim >= 2 {
					tables[t.Role] = graph.Shape{K: int(t.Dims[0]), Rows: int(t.Dims[1])}
				}
			}
			continue
		}
		if int(t.Block) != pageIn(c, li, own) || t.Owner != own || predictRole(t.Role) || t.Index >= 0 {
			continue
		}
		sh := graph.Shape{K: int(t.Dims[0])}
		if t.NDim >= 2 {
			sh.Rows = int(t.Dims[1])
		}
		if t.NDim >= 3 {
			sh.Sheets = int(t.Dims[2])
		}
		bf.facts.Inventory[t.Role] = sh
	}
	// A row table is the model's, read by the block whose stated streams
	// bind it.
	st := bf.streamsAt()
	for _, u := range []*jlm.SubStreams{&st.Pre, &st.Attn, &st.FFN} {
		if u.Read == nil {
			continue
		}
		for _, op := range u.Read.Ops {
			for _, r := range op.Bind {
				if sh, ok := tables[r]; ok {
					bf.facts.Inventory[r] = sh
				}
			}
		}
	}
	// A prediction block's own head mix is its collapse graph's, not its
	// body's.
	if li >= int(c.NLayer) {
		for _, r := range []jlm.Role{jlm.RoleHCHeadNorm, jlm.RoleHCHeadDown, jlm.RoleHCHeadUp} {
			delete(bf.facts.Inventory, r)
		}
	}
	return bf
}

// vars are the facts as a graph's expressions read them: the block's index,
// its geometry, attention, mixture and numbers, stored(name) whether it
// stores a tensor and rows(name) a stored one's rows.
func (bf *blockFacts) vars() map[string]jinja.Value {
	c, li := bf.c, bf.li
	i := func(n uint32) jinja.Value { return jinja.NewInt(int64(n)) }
	counts := func(xs []uint64) jinja.Value {
		out := make([]jinja.Value, len(xs))
		for k, x := range xs {
			out[k] = jinja.NewInt(int64(x))
		}
		return jinja.NewList(out)
	}
	tensor := func(name string, args []jinja.Value) (jlm.Role, graph.Shape, bool, error) {
		if len(args) != 1 || !args[0].IsString() {
			return 0, graph.Shape{}, false, fmt.Errorf("%s takes one tensor name", name)
		}
		r, ok := bf.names.blockRole(args[0].AsString())
		if !ok {
			return 0, graph.Shape{}, false, fmt.Errorf("%s(%q): not a tensor name the container knows", name, args[0].AsString())
		}
		sh, held := bf.facts.Inventory[r]
		return r, sh, held, nil
	}
	out := map[string]jinja.Value{
		"layer":                  jinja.NewInt(int64(li)),
		"page":                   jinja.NewInt(int64(c.PageOf(li))),
		"trunk":                  i(c.NLayer),
		"head_blocks":            i(c.HeadBlocks()),
		"decision_heads":         i(c.DecisionHeads),
		"decision_eps":           jinja.NewFloat(float64(c.DecisionEps)),
		"src":                    bf.srcKeys(),
		"embd":                   i(c.NEmbd),
		"heads":                  i(c.NHead),
		"kv_heads":               i(c.NKVHeadAt(li)),
		"head_dim":               jinja.NewInt(int64(bf.headDim)),
		"ffn":                    i(c.NFFNAt(li)),
		"eps":                    jinja.NewFloat(bf.eps),
		"residual_scale":         jinja.NewFloat(float64(c.ResidualScale)),
		"rope_at":                jinja.NewBool(bf.ropeAt()),
		"sliding":                jinja.NewBool(bf.c.Sliding(bf.li)),
		"inf":                    jinja.NewFloat(math.Inf(1)),
		"experts":                i(c.NExpert),
		"experts_used":           i(c.NExpertUsed),
		"expert_groups":          i(c.NExpertGroup),
		"expert_groups_used":     i(c.NExpertGroupUsed),
		"expert_scale":           jinja.NewFloat(float64(c.ExpertScale)),
		"expert_norm":            jinja.NewBool(!c.Flags.Has(jlm.FlagNoExpertNorm)),
		"expert_weight_in":       jinja.NewBool(c.Flags.Has(jlm.FlagExpertWeightIn)),
		"moe":                    jinja.NewBool(bf.moe()),
		"linear":                 jinja.NewBool(li < len(c.LayerKinds) && c.LayerKinds[li] == jlm.LayerLinearAttn),
		"parallel":               jinja.NewBool(c.Flags.Has(jlm.FlagParallel)),
		"qk_l2":                  jinja.NewBool(c.Flags.Has(jlm.FlagQKL2Norm)),
		"qk_norm":                jinja.NewBool(c.QKNormAt(li)),
		"router_weight":          jinja.NewBool(len(c.RouterWeight.Terms) != 0),
		"token_act":              jinja.NewBool(c.ActQuant == jlm.ActQuantRowInt8),
		"selects":                jinja.NewBool(c.Selection.At(li)),
		"key_width":              jinja.NewInt(int64(keyWidth(c.Selection))),
		"select_weighted":        jinja.NewBool(c.Selection.At(li) && c.Selection.Weight != nil),
		"select_pooled":          jinja.NewBool(c.Selection.At(li) && c.Selection.Rank == jlm.RankPooled),
		"select_dim":             jinja.NewInt(int64(selectDim(c.Selection))),
		"select_block":           jinja.NewInt(int64(selectBlock(c.Selection))),
		"kv_lora":                i(c.KVLoraRank),
		"rot":                    i(c.NRot),
		"v_head_dim":             jinja.NewInt(int64(cmp.Or(c.HeadDimV, c.HeadDim))),
		"latent_eps":             jinja.NewFloat(cmp.Or(float64(c.LatentNormEps), bf.eps)),
		"qk_norm_wide":           jinja.NewBool(c.Flags.Has(jlm.FlagQKNormWide)),
		"qk_norm_post":           jinja.NewBool(c.Flags.Has(jlm.FlagQKNormPostRope)),
		"rope_keeps_rms":         jinja.NewBool(2*len(c.RopeTable) <= int(c.NRot)),
		"non_causal":             jinja.NewBool(c.Flags.Has(jlm.FlagNonCausal)),
		"streams":                jinja.NewInt(int64(statedStreams(c))),
		"stream_pre":             jinja.NewBool(bf.streamsAt().Pre.Read != nil),
		"attn_writes":            jinja.NewBool(len(bf.streamsAt().Attn.Writes) != 0),
		"attn_join":              jinja.NewBool(bf.streamsAt().Attn.Join != nil),
		"ffn_writes":             jinja.NewBool(len(bf.streamsAt().FFN.Writes) != 0),
		"ple_dim":                i(c.PLEDim),
		"hc_streams":             i(c.HCMult),
		"hc_rank":                i(c.HCLowRank),
		"hc_iters":               i(c.HCIters),
		"hc_eps":                 jinja.NewFloat(float64(c.HCEps)),
		"attn_res_block":         i(c.AttnResBlock),
		"ngram":                  i(c.NGram),
		"ngram_block":            i(c.NGramBlock),
		"ngram_heads":            i(c.NGramHeadsPer),
		"ngram_row":              i(c.NGramRowDim),
		"ngram_conv":             i(c.NGramConv),
		"ngram_eos":              i(c.NGramEOS),
		"ngram_image":            i(c.NGramImage),
		"ngram_mul":              counts(c.NGramMul),
		"ngram_off":              counts(c.NGramOff),
		"ngram_voc":              counts(c.NGramVoc),
		"kv_shared":              jinja.NewBool(c.KVShared(li)),
		"kv_source":              jinja.NewInt(int64(c.KVSource(li))),
		"row_windowed":           jinja.NewBool(c.Flags2.Has(jlm.Flag2MediaPrefix)),
		"nope_global":            jinja.NewBool(c.Flags.Has(jlm.FlagNoPEGlobal)),
		"temp_scale":             jinja.NewFloat(float64(c.AttnTempScale)),
		"temp_offset":            jinja.NewFloat(float64(c.AttnTempOffset)),
		"temp_floor":             i(c.AttnTempFloor),
		"layer_norm":             jinja.NewBool(c.Flags.Has(jlm.FlagLayerNorm)),
		"qkv_act":                jinja.NewBool(c.QKVAct() != nil),
		"v_heads":                i(c.SSM.NHeadV),
		"k_heads":                i(c.SSM.Groups),
		"k_dim":                  i(c.SSM.StateSize),
		"v_dim":                  jinja.NewInt(int64(bf.vDim())),
		"conv":                   i(c.SSM.ConvKernel),
		"chans":                  jinja.NewInt(int64(c.SSM.Inner) + 2*int64(c.SSM.Groups)*int64(c.SSM.StateSize)),
		"delta_scale":            jinja.NewFloat(bf.deltaScale()),
		"tiled":                  jinja.NewBool(c.Flags.Has(jlm.FlagDeltaKeyTiled)),
		"state_span":             jinja.NewInt(int64(bf.stateSpan())),
		"norm_groups":            jinja.NewInt(int64(max(c.SSM.Groups, 1))),
		"kind":                   jinja.NewString(bf.kind()),
		"deep_taps":              jinja.NewInt(int64(bf.taps)),
		"side_width":             jinja.NewInt(int64(bf.taps)*int64(c.NEmbd) + int64(c.NLayer)*int64(c.PLEDim)),
		"vocab":                  i(c.NVocab),
		"final_softcap":          jinja.NewFloat(float64(c.FinalSoftcap)),
		"logit_scale":            jinja.NewFloat(cmp.Or(float64(c.LogitScale), 1)),
		"embd_scale":             jinja.NewFloat(cmp.Or(float64(c.EmbdScale), 1)),
		"hidden":                 jinja.NewBool(bf.part != nil && bf.part.hidden),
		"pooling":                jinja.NewInt(int64(c.Flags.Pooling())),
		"pool_last":              jinja.NewInt(int64(jlm.PoolLast)),
		"pool_from":              i(c.PoolFrom),
		"expands":                jinja.NewBool(len(c.Streams.Expand) != 0),
		"collapsed":              jinja.NewBool(bf.part != nil && bf.part.collapsed),
		"marker_eps":             jinja.NewFloat(bf.markerEps()),
		"decision_routing":       i(c.DecisionRouting),
		"decision_blocks":        i(c.DecisionBlocks),
		"joint_question_spans":   jinja.NewInt(jlm.JointQuestionSpans),
		"joint_option_spans":     jinja.NewInt(jlm.JointOptionSpans),
		"joint_option_question":  jinja.NewInt(jlm.JointOptionQuestion),
		"joint_question_types":   jinja.NewInt(jlm.JointQuestionTypes),
		"joint_question_options": jinja.NewInt(jlm.JointQuestionOptions),
		"joint_fields":           jinja.NewInt(jlm.JointFields),
		"joint_tokens":           jinja.NewInt(jlm.JointTokens),
		"residual_streams":       jinja.NewInt(int64(max(int(c.HCMult), statedStreams(c), 1))),
		"states_streams":         jinja.NewBool(statedStreams(c) > 1 && max(int(c.HCMult), statedStreams(c), 1) == statedStreams(c)),
		"ple_width":              jinja.NewInt(int64(c.NLayer) * int64(c.PLEDim)),
		"stored": jinja.NewCallable("stored", func(args []jinja.Value, _ map[string]jinja.Value) (jinja.Value, error) {
			_, _, held, err := tensor("stored", args)
			return jinja.NewBool(held), err
		}),
		"dense": jinja.NewCallable("dense", func(args []jinja.Value, _ map[string]jinja.Value) (jinja.Value, error) {
			r, _, _, err := tensor("dense", args)
			return jinja.NewBool(bf.dense[r]), err
		}),
		"k": jinja.NewCallable("k", func(args []jinja.Value, _ map[string]jinja.Value) (jinja.Value, error) {
			_, sh, held, err := tensor("k", args)
			if err == nil && !held {
				err = fmt.Errorf("k(%q): the block stores no such tensor", args[0].AsString())
			}
			return jinja.NewInt(int64(sh.K)), err
		}),
		"rows": jinja.NewCallable("rows", func(args []jinja.Value, _ map[string]jinja.Value) (jinja.Value, error) {
			_, sh, held, err := tensor("rows", args)
			if err == nil && !held {
				err = fmt.Errorf("rows(%q): the block stores no such tensor", args[0].AsString())
			}
			return jinja.NewInt(int64(sh.Rows)), err
		}),
	}
	// The graph language's own enumerations, for a statement that builds an
	// op taking one: a resample names what it resamples by rather than a
	// number nobody can read.
	ir := jinja.NewDict()
	for n, m := range map[string]map[string]uint8{"chain": graph.Chains(), "filter": graph.Filters()} {
		d := jinja.NewDict()
		for k, v := range m {
			d.AsDict().Set(k, jinja.NewInt(int64(v)))
		}
		ir.AsDict().Set(n, d)
	}
	out["ir"] = ir
	// A picture's entry and head are stated over the tower's own facts beside
	// the run's -- its patches, its grid, its merge -- which a block never had
	// to name because a block reads rows that are already rows. A fact the
	// tower states does not displace one of the run's: a statement reading
	// "embd" reads the run's width either way.
	for k, v := range bf.tower {
		if _, taken := out[k]; !taken {
			out[k] = v
		}
	}
	return out
}

// kind is the block's kind as the container states it (jlm.LayerKind's
// name): attention where it states none.
func (bf *blockFacts) kind() string {
	if bf.li < len(bf.c.LayerKinds) {
		return bf.c.LayerKinds[bf.li].String()
	}
	return jlm.LayerFullAttn.String()
}

// vDim is a delta rule's value head width.
func (bf *blockFacts) vDim() int {
	if bf.c.SSM.NHeadV == 0 {
		return 0
	}
	return int(bf.c.SSM.Inner / bf.c.SSM.NHeadV)
}

// deltaScale is the delta rule's 1/sqrt of its key width, in binary32.
func (bf *blockFacts) deltaScale() float64 {
	if bf.c.SSM.StateSize == 0 {
		return 0
	}
	return float64(float32(1 / math.Sqrt(float64(bf.c.SSM.StateSize))))
}

// stateSpan is a delta rule's state floats a sequence where the block's
// state carries a stated stream's tail past the rule's, 0 where it is the
// rule's alone.
func (bf *blockFacts) stateSpan() int {
	t := 0
	for i := range bf.c.Streams.Blocks {
		t = max(t, bf.c.Streams.Blocks[i].Pre.Read.Tail())
	}
	if t == 0 {
		return 0
	}
	return int(bf.c.SSM.NHeadV)*bf.vDim()*int(bf.c.SSM.StateSize) + t
}

// moe says the block's feed-forward is the mixture: the model's is, the
// block is past the leading dense run, on the mixture's step, and stores a
// router.
func (bf *blockFacts) moe() bool {
	c, li := bf.c, bf.li
	if c.NExpert == 0 || li < int(c.NDenseLead) {
		return false
	}
	if _, ok := bf.facts.Inventory[jlm.RoleRouter]; !ok {
		return false
	}
	return c.MoEStep <= 1 || (li+1)%int(c.MoEStep) == 0
}

// ropeAt says the block turns q and k: not where the model encodes no
// position, nor on a period's global layer where those skip the rotary.
func (bf *blockFacts) ropeAt() bool {
	c, li := bf.c, bf.li
	if c.Flags.Has(jlm.FlagNoPosEnc) {
		return false
	}
	p := int(c.SWAPeriod)
	return !(c.Flags.Has(jlm.FlagNoPEGlobal) && !(p > 0 && li%p < p-1))
}

// attend is the block's attention: its heads, the score's scale (YaRN's
// correction squared where the config states one), softcap and window, and
// both ways where the model attends so.
func (bf *blockFacts) attend() graph.Attrs {
	c := bf.c
	scale := 1 / math.Sqrt(float64(bf.headDim))
	if c.AttnScale != 0 {
		scale = float64(c.AttnScale)
	}
	if c.YarnLogMul != 0 && c.YarnFactor > 1 {
		m := float64(c.YarnLogMul)*math.Log(float64(c.YarnFactor)) + 1
		scale *= m * m
	}
	bidir := c.Flags.Has(jlm.FlagNonCausal)
	a := graph.Attrs{NHead: int(c.NHead), NKVHead: int(c.NKVHeadAt(bf.li)), HeadDim: bf.headDim, Scale: scale,
		Softcap: float64(c.AttnSoftcap), Bidir: bidir, RowWindows: bidir && c.Flags2.Has(jlm.Flag2MediaPrefix),
		NoRuns: bf.li < len(c.BidirLayers) && !c.BidirLayers[bf.li]}
	if w := bf.c.WindowAt(bf.li); w != 0 {
		if bidir && bf.own == jlm.OwnerOther {
			// Over a PICTURE's rows, which each read every other, a window is
			// the ROW's own -- the rows it attends within, read from the
			// step's window table -- and not a count of positions behind it.
			// An encoder's rows read every other too and its window is still
			// a count of rows either side: nothing fills a table for it, and
			// reading one would leave every block attending over everything.
			a.RowWindows = true
		} else {
			a.Window, a.Chunked = int(w), c.Flags.Has(jlm.FlagSWAChunked)
		}
	}
	return a
}

// ropeOf is the rotary the recipe's op o turns by: the block's, or the
// model's where o's Global holds.
func (bf *blockFacts) ropeOf(g *mjGraph, o mjBlockOp, vars map[string]jinja.Value) (graph.Attrs, error) {
	global := false
	if o.Global != "" {
		v, err := g.value(o.Global, vars)
		if err != nil {
			return graph.Attrs{}, err
		}
		if !v.IsBool() {
			return graph.Attrs{}, fmt.Errorf("global is %v, not a flag", v)
		}
		global = v.AsBool()
	}
	return bf.rope(global)
}

// rope is the rotary the block turns by: the sliding layers' where the
// model trains them their own base or width and global does not ask for
// the model's, the model's otherwise, with its per-pair factors where it
// stores them (StateRotary states a scaled rotary's).
func (bf *blockFacts) rope(global bool) (graph.Attrs, error) {
	c := bf.c
	nrot, base, scale := int(c.NRot), float64(c.RopeBase), float64(c.AttnFactor)
	if scale == 0 {
		scale = 1
	}
	freqs := bf.dense[jlm.RoleRopeFreqs] || bf.dense[jlm.RoleRopeFactorsShort]
	local := 0
	for i := range c.Geoms {
		if c.Sliding(i) {
			local = max(local, int(c.NRotAt(i)))
		}
	}
	if local == 0 {
		local = nrot
	}
	if (c.RopeBaseSWA != 0 || local != nrot) && bf.c.Sliding(bf.li) && !global {
		if c.RopeBaseSWA != 0 {
			base = float64(c.RopeBaseSWA)
		}
		nrot, freqs = local, false
		if c.RopeScaleSWA != 0 {
			scale = float64(c.RopeScaleSWA)
		}
	}
	layout := graph.RopeNorm
	if c.Flags.Has(jlm.FlagRopeNeox) {
		layout = graph.RopeNeox
	}
	a := graph.Attrs{HeadDim: bf.headDim, NRot: nrot, Base: base, Layout: layout, Freqs: freqs, Mscale: scale}
	if sec := c.RopeSections; sec != [4]uint32{} {
		if nrot != int(c.NRot) || base != float64(c.RopeBase) {
			return graph.Attrs{}, fmt.Errorf("rotary sections on the sliding layers' own rotary")
		}
		// A table of more entries than pairs holds an entry an element of a
		// pair, so a pair's halves turn apart.
		if 2*len(c.RopeTable) > nrot {
			a.Layout = graph.RopeSplit
		}
	}
	return a, nil
}

// widened is x read as wide as the matrix r is stored. A matrix whose k was
// padded to whole blocks at conversion is wider than the row it reads, and
// the padding is zeros, so the row is widened with zeros to meet it. A
// matrix stored at the row's width is read as it is.
func widened(b *graph.Builder, x graph.ValueID, r jlm.Role, f graph.Facts) graph.ValueID {
	k := int(f.Inventory[r].K)
	if k <= b.G.Values[x].Width {
		return x
	}
	return b.Pad(x, k)
}

// list is expression src's value as a list of numbers, which a gather's
// index reads through pick.
func (g *mjGraph) list(src string, vars map[string]jinja.Value) ([]float64, error) {
	v, err := g.value(src, vars)
	if err != nil {
		return nil, err
	}
	if !v.IsList() {
		return nil, fmt.Errorf("expression %q is %v, not a list", src, v)
	}
	var out []float64
	for _, x := range v.AsList().Items {
		switch {
		case x.IsInt():
			out = append(out, float64(x.AsInt()))
		case x.IsFloat():
			out = append(out, x.AsFloat())
		default:
			return nil, fmt.Errorf("expression %q holds %v, which is not a number", src, x)
		}
	}
	return out, nil
}
