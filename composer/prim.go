package composer

import (
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

type PrimKind uint8

const (
	PrimMap PrimKind = iota
	PrimReduce
	PrimContract
	PrimGather
	PrimScatter
	PrimScan
	PrimLayout
	// PrimMatrix is a reduction formed on the device's matrix unit (Matrix):
	// tiles staged in workgroup memory, its sums in collective tiles.
	PrimMatrix
	// PrimIterate is a map whose element carries values through a loop of
	// trips taken in order (Iterate).
	PrimIterate
)

type OperandKind uint8

const (
	OperandValue OperandKind = iota
	// OperandWeight is a matrix's payload, words whatever its format.
	OperandWeight
	// OperandVector is a vector weight, floats.
	OperandVector
	OperandScratch
	// OperandTable is one of the step's tables.
	OperandTable
	// OperandConsts is a kernel's block of constants.
	OperandConsts
)

// Operand is a tensor a primitive reads or writes: a graph value, a weight
// by role, a table of the step or the composer's own scratch, its elements
// of Elem (floats where unset).
type Operand struct {
	Kind   OperandKind
	Value  graph.ValueID
	Role   jlm.Role
	Format jlm.Type
	Name   string
	Elem   ir.Type
	// Temp is a value a decomposition passes between its own primitives,
	// read by nothing past them.
	Temp bool
	// Out is a value its graph hands back: read past every kernel, so no
	// kernel is its one reader and its store is never dropped.
	Out bool
	// Stream, in a block of several residual streams (a graph of several
	// outputs), is 1 + the stream a value is the input or the output of: the
	// call site binds stream k's input and output as one buffer.
	Stream int
	// Of is the model's part the operand belongs to; a table of the step
	// belongs to none unless it is a part's own state (PerPart).
	Of      int
	PerPart bool
	// Copy, where a pairing set it, is the head of a pair whose rows these
	// are, 0 for the first.
	Copy int
	// Region is which of a weight's stored regions it is, in
	// jlm.File.Span's order: its quants (an unquantized weight's values),
	// its scales, its sub-scales.
	Region int
	// Table and Instance are which of the step's tables an OperandTable is
	// (Table.of): what it is matched and bound by. Its Name is a label. A
	// weight's Instance is the first stored row it binds (graph.Binding.From).
	Table    Table
	Instance int
	// Past is a history table of a history past its block's rows' (its
	// index past 0), the block's own or another's it reads: one whose
	// values are its own every device keeps at f32 (Halves).
	Past bool
	// Rows is a weight held as a row table (Request.Tables).
	Rows bool
}

// Expr is one node of a primitive's scalar function: an operation on earlier
// nodes, or a leaf.
type Expr struct {
	Op      Op
	Type    ir.Type
	A, B, C int
	In      int
	Imm     int64
	Ax, Ext []int
}

// The leaves: ExprCoord is coordinate A of the primitive's Shape; ExprAt
// reads operand In at the coordinates Ax of a space of extents Ext; ExprLoad
// reads it at the flat index node A; ExprLive is the first position past
// the attended range; ExprPos is the position at the range's coordinate.
const (
	ExprCoord Op = 255 - iota
	ExprAt
	ExprLoad
	ExprLive
	ExprPos
	// ExprState is a scan's state component before the row its step runs.
	ExprState
	// ExprRunSum is node A summed over an iteration's run (Iterate.Run),
	// its element coordinate 2 of the primitive's.
	ExprRunSum
)

// PrimStore is one store a map's element makes: operand Out at the
// coordinates Ax of a space of extents Ext, or at the flat index node Index
// where Ax is nil.
type PrimStore struct {
	Out          Operand
	Ax, Ext      []int
	Index, Value int
	// Extent is how many elements Index reaches, where Ax is not set.
	Extent int
}

// Prim is one primitive over the coordinates of Shape:
//   - Map: an element of Shape is Expr, stored to Out at its coordinates or
//     by Stores.
//   - Reduce: the last axis of Shape is combined by Combine from Init, the
//     rest is the output.
//   - Contract: a Reduce of products, each term's product summed.
//   - Scan: Shape is state rows then their components; each row of state
//     steps through the rows of every run the step's run descriptor lists
//     (Scan), in order. Expr is one row's step at coordinates (the state
//     row's, the component, the step's row, the run): ExprState the
//     component before the row, OpGroupSum a sum over the state row's
//     components. Stores are what a row stores.
//
// A reduction begins from Init, or from its first term where Start says;
// it stores at Index, an expression of its output's coordinates, where set.
type Prim struct {
	Kind    PrimKind
	Shape   []int
	In      []Operand
	Out     Operand
	Expr    []Expr
	Combine Op
	Init    int64
	Start   Start
	Type    ir.Type
	Stores  []PrimStore
	Index   []Expr
	// Carry is, for a reduction by OpMax, a value carried with the result:
	// a term above the result so far brings its own, an equal one does not,
	// and the first term's starts it. CarryOut is where it is stored.
	Carry    []Expr
	CarryOut Operand
	Facts    Facts
	// Scan is a scan's state, where Kind is PrimScan.
	Scan *Scan
	// Iterate is an iteration's loop, where Kind is PrimIterate.
	Iterate *Iterate
	// Sweep is a primitive a form over a history read in passes runs once a
	// pass (History.Passes): what reads a pass's keys and what folds it into
	// a running partial.
	Sweep bool
	// Op is the kind of the graph op the primitive decomposes, which a
	// profile splits a step's time by.
	Op graph.OpKind
}

// Scan is a scan's descriptor and state. The descriptor is input Desc, in
// RunDescWords' layout: the row count, each run's slot read and
// slot written, each run's first entry of the order list and its rows, the
// order list (the step's rows, run after run), each row's entry and run.
// Init is the node of a component at its run's start, Next the node of it
// after a row; the state after a run's last row is stored to Final at the
// node Index (a component's place, of Extent elements), every component of
// the state row. Where Keep is set the state after every row is stored to
// it too, at slot e of Stride elements for the row at entry e of the order
// list, the component at the node KeepIx of its slot (graph.Attrs.Keeps).
type Scan struct {
	Desc          int
	Init, Next    int
	Final         Operand
	Index, Extent int
	Keep          Operand
	KeepIx        int
	Stride        int
	// Loops is the device's form of it (Profile.ScanLoops): the state read
	// where it is written, a run's start at the node From of that table.
	Loops bool
	From  int
}

// Iterate is an iteration's loop of Trips trips: Init[j] the node of value
// j before the first trip, Next[j] the node of it after a trip, ExprState
// In j the value carried into the trip. Run, where set, is the elements of
// the run each element owns, which a trip's ExprRunSum sums over.
type Iterate struct {
	Trips      int
	Init, Next []int
	Run        int
}

type Start uint8

const (
	StartConst Start = iota
	StartFirst
)

// WordAt is word At of Operand.
type WordAt struct {
	Operand Operand
	At      int
}

// Facts are what a decomposition knows that a pass needs, carried as data.
type Facts struct {
	// Range is an axis of attended positions.
	Range *Range
	// Heads is the primitive's space as attention's.
	Heads *Heads
	// Rows is how many of the leading axis's rows are live, an expression
	// the step's tables give at run time.
	Rows []Expr
	// RowsAt, where set, is the word of a buffer an earlier kernel of the
	// step writes that counts the leading axis's live rows: the axis is
	// rows of the form's capacity (Kernel.Capacity), and a device that runs
	// a call at a time runs the units the word reaches (Code.RowsAt).
	RowsAt *WordAt
	// Words are the contents of inputs whose words are fixed, by input.
	Words map[int][]uint32
	// Extents are how many elements the flat loads of an input reach, by
	// input, where no shaped load states it; OutExtent is how many a
	// reduction stored at Index reaches.
	Extents   map[int]int
	OutExtent int
	// Quarter is a reduction the expression makes of an angle to quarter
	// turns.
	Quarter *Quarter
	// Least, where set, is a value every element the primitive stores is at
	// least.
	Least float32
	// Pick, where set, says the primitive's elements are rows a selection
	// names of a matrix's: its sums are cut as the form over every row's.
	Pick *Pick
	// Whole says the leading axis is not the step's rows, whatever its
	// extent (a bank's experts, a grouping's blocks): every element is
	// computed at any count of the call's rows.
	Whole bool
	// Jam, where set, is the most of the step's rows a call runs jammed
	// (RowJam).
	Jam int
	// From are the values whose rows the leading axis is, for a primitive
	// whose operands are scratch made from them (a value's int8 stages).
	From []graph.ValueID
}

// Pick is a selection of Rows of a matrix's Of rows, along an element axis.
type Pick struct {
	Rows, Of int
}

// Quarter is an angle Sum + Rest in quarter turns reduced: Turn its nearest
// whole quarter turn, of which only the two low bits are read and either
// neighbour may be taken at a tie, and Part the angle's Sum mod 4 less Turn.
// Sum is at most Bound in magnitude; the four are expressions.
type Quarter struct {
	Sum, Rest, Turn, Part int
	Bound                 float64
}

// Range is axis Axis of the primitive's Shape as positions: coordinate k at
// First plus k, attended from First up to End, both expressions of the
// coordinates.
type Range struct {
	Axis       int
	First, End []Expr
	// Period, past 1, counts the range in entries of that many positions
	// each (History.Period).
	Period int
	// Blocks is a range of a selection's blocks, not of positions a page
	// holds: no pass pages it.
	Blocks bool
}

// Heads is attention's geometry: rows, query heads, key heads, head width.
type Heads struct {
	Rows, Query, Key, Dim int
	// Seqs is the step's sequences the rows are of (Step.Seqs): 1 where
	// every row is one sequence's.
	Seqs int
}

// outShape is a primitive's output space.
func (p *Prim) outShape() []int {
	if p.Kind == PrimReduce || p.Kind == PrimContract {
		return p.Shape[:len(p.Shape)-1]
	}
	return p.Shape
}
