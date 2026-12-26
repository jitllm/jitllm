package graph

// SampleMaxK bounds a device sampler's k (Head.SampleK): its candidates'
// form is made for it once, and a larger k reads the logits back.
const SampleMaxK = 256

// InfillMaxK is the most candidates an infill draw reads (graph.SampleWalk's
// Infill), whose sampler runs a step a candidate: a draw with no top-k, or
// one past this, draws as though its top-k were this.
const InfillMaxK = 64

// InfillTables are what an infill draw reads of the vocabulary (tok.Infill),
// over the logits' row: each token's class and each class's parent, the
// depth of their chains, the end-of-generation ids and the end-of-turn
// token.
type InfillTables struct {
	Class, Parent []uint32
	Depth         int
	EOG           []float32
	EOT           uint32
}

// DecisionOptions is the most options a label readout weighs, and
// DecisionGroup the most token ids one option is read at (a label, its spaced
// form and a case's forms): the readout's form (graph.DecisionScores) is made
// for them once, a question's own count masked within it.
const (
	DecisionOptions = 256
	DecisionGroup   = 3
)

// PickMax is the most ids a device's label pick (Head.Pick) reads: a label
// readout's every option at its whole group. Its forms are made for it once.
const PickMax = DecisionOptions * DecisionGroup

// MaxRopeTables is the most rotary tables a call carries, a bound this code
// chose: an array keeps a call's tables in its frame rather than on the heap
// (RULE 2f), and the blocks' stated rotary ops turn two rotaries at most
// (the model's and the sliding layers'), so four leave room. A front end stating more is refused when
// an instance is made (Instance.initTables), naming the count; the bound
// grows with the array.
const MaxRopeTables = 4

// RopeTables is a call's rotary tables, the model's i-th rotary's at [i]
// (graph.Attrs.Rotary): each its rows' tables back to back, nil for a table
// the call does not carry.
type RopeTables [MaxRopeTables][]float32

// Rows is t's tables of rows [a, b) of n, each table's row width its length
// over n.
func (t RopeTables) Rows(a, b, n int) RopeTables {
	var out RopeTables
	for i, c := range t {
		if c == nil || n <= 0 {
			continue
		}
		w := len(c) / n
		out[i] = c[a*w : b*w]
	}
	return out
}

// From is t's tables from row a of n on, each table's row width its length
// over n.
func (t RopeTables) From(a, n int) RopeTables {
	var out RopeTables
	for i, c := range t {
		if c == nil || n <= 0 {
			continue
		}
		out[i] = c[a*(len(c)/n):]
	}
	return out
}

// Widths is each of t's tables' row width over n rows.
func (t RopeTables) Widths(n int) (w [MaxRopeTables]int) {
	for i, c := range t {
		if n > 0 {
			w[i] = len(c) / n
		}
	}
	return w
}

// Count is how many of t's tables are carried: one past the last non-nil.
func (t RopeTables) Count() int {
	n := 0
	for i, c := range t {
		if c != nil {
			n = i + 1
		}
	}
	return n
}

// InputsWriteSide says input rows' graph g, writing streams residual
// streams, writes the rows' side inputs too: an output past the streams, its
// last. The host and every card read it here, so they agree.
func InputsWriteSide(g *Graph, streams int) bool { return g != nil && len(g.Out) > streams }
