package convert

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/tok/jinja"
)

// mjTower is a projector's tower as the projector library states it (an
// entry's tower, convert/projectors.json): the tensors it must hold, what its facts must
// satisfy, the steps a picture takes, the entry's and the head's programs,
// the block's attributes and the picture's span in the prompt. Every number
// is an expression over the tower's facts (towerFacts).
type mjTower struct {
	Requires []string    `json:"requires"`
	Require  []mjRequire `json:"require"`
	Pre      []mjPreStep `json:"pre"`
	// Processors is the steps a publisher's processor takes in place of
	// Pre, by the class its config.json names (WithModelConfig): what a
	// GGUF of that class does not state.
	Processors map[string][]mjPreStep `json:"processors"`
	Entry      []mjTowerOp            `json:"entry"`
	Block      mjTowerBlock           `json:"block"`
	// Graph is what its blocks RUN, as the graph language states a block --
	// the ops over the tensors the inventory holds. Block states the numbers
	// the same blocks are built from where a container carries no graph of
	// its own.
	Graph *mjGraph `json:"graph"`
	// EntryGraph and HeadGraph are what the tower's entry and its head RUN,
	// as the graph language states them: the same ops over the same weights
	// the programs above lower to, with the rows a step writes stated as
	// expressions in the grid the class carries (mjExtent) rather than as
	// numbers, because one graph is stored for every class.
	EntryGraph *mjGraph    `json:"entry_graph"`
	HeadGraph  *mjGraph    `json:"head_graph"`
	Shape      *mjRowShape `json:"shape"`
	Head       []mjTowerOp `json:"head"`
	Span       mjTowerSpan `json:"span"`
	Tables     []mjTable   `json:"tables"`
	Marks      *mjMarks    `json:"marks"`
	Video      *mjVideo    `json:"video"`
	Taps       *mjTaps     `json:"taps"`
	Chain      *mjChain    `json:"chain"`
	// Let is values the rest reads, each named and evaluated in order once
	// the required tensors are found; Drops the tensors the statement
	// states, by role name, which then leave the container.
	Let   [][2]string `json:"let"`
	Drops []string    `json:"drops"`
	// Readout is a motion denoiser's readout (jlm.Motion.Readout): a
	// program of no inputs over the picture table, run once the last step
	// has written it. ReadoutGraph is the same thing as the graph language
	// states it, which is what the converter stores and a reader runs.
	Readout      []mjTowerOp `json:"readout"`
	ReadoutGraph *mjGraph    `json:"readout_graph"`
	// ReadoutRows is how many rows the readout works over, an expression.
	ReadoutRows string `json:"readout_rows"`
	exprs       map[string]*jinja.Expr
}

// mjRowShape is what a picture's rows ARE (jlm.TowerShape), each an expression:
// the patches a row is cut from, the class rows an entry puts before and
// after the grid, the cells a merged row holds, the marker rows a head puts
// around the picture, whether a head breaks the grid into lines and over what
// merge, how many of a line's rows are its break, whether a head ends the
// rows, and whether its rows attend (a fixed count of its own).
//
// The window a block attends over is not here: it is the block's own window
// in merged rows, which the record already states.
//
// Every number of it was read off a tower's opcodes by whoever needed it.
// The statement is what those readers read now, so the facts outlive the
// opcodes they were read from.
type mjRowShape struct {
	Patch      string `json:"patch"`
	Lead       string `json:"lead"`
	Tail       string `json:"tail"`
	Merge      string `json:"merge"`
	Marks      string `json:"marks"`
	Line       string `json:"line"`
	Frame      string `json:"frame"`
	Trim       string `json:"trim"`
	Ends       string `json:"ends"`
	RowsAttend string `json:"rows_attend"`
}

// mjChain is a tower whose blocks are each a program of its own
// (jlm.Tower.Chain): Count blocks, block i reading the grid the block before
// it left (Start's for the first: h, w and c), Let's values evaluated for
// it, its kind the first of Kinds whose If holds, the kind's Next the grid
// it leaves, and Stage its stage. Its expressions read blk (the block's
// tensors: has, kr as a k and rows, vec a vector's values), i, h, w, c and
// next. Require is checked once the blocks are stated, reading outs (each
// block's grid and stage), last and last_of_stage (each stage's last block,
// -1 for none); HeadFrom is the blocks whose rows the head reads beside the
// last block's (in1, ...), the first of them from. A source of -1, there or
// in a kind's From, is the chain's grouping bounds, which Group states the
// fine rows of one group of.
type mjChain struct {
	Count    string      `json:"count"`
	Start    mjGrid      `json:"start"`
	Let      [][2]string `json:"let"`
	Kinds    []mjKind    `json:"kinds"`
	Stage    string      `json:"stage"`
	Require  []mjRequire `json:"require"`
	HeadFrom []string    `json:"head_from"`
	Group    string      `json:"group"`
	// EntryIn is what the entry reads, where that is not a picture's patches:
	// each input's width and rows as expressions, a clip's one row of samples
	// among them. EntryRows is the rows the entry's steps work over, the
	// picture's grid where it states none.
	EntryIn   []mjGrid `json:"entry_in"`
	EntryRows string   `json:"entry_rows"`
}

type mjGrid struct {
	H string `json:"h"`
	W string `json:"w"`
	C string `json:"c"`
}

// mjKind is a chain block's kind: the tensors it holds beyond the one If
// tests, its lets, what they must satisfy, the grid it leaves, the sources
// it reads beside the rows the block before it left (in1, ...; -1 the
// grouping's bounds) and its ops.
type mjKind struct {
	If       string      `json:"if"`
	Requires []string    `json:"requires"`
	Let      [][2]string `json:"let"`
	Require  []mjRequire `json:"require"`
	Next     mjGrid      `json:"next"`
	From     []string    `json:"from"`
	Ops      []mjTowerOp `json:"ops"`
	// Graph is the kind's ops as the graph language states them: the same
	// ops over the same weights the program above lowers to, which is what
	// the converter stores and a reader runs.
	Graph *mjGraph `json:"graph"`
}

// mjTaps is a tower's taps (jlm.TowerTap): one program for each index the
// tensors of role Of are stored at, the tapped block's, its expressions
// reading tap (the block, and dims, the tensor's shape there).
type mjTaps struct {
	Of   string      `json:"of"`
	Prog []mjTowerOp `json:"prog"`
	// Graph is the tap as the graph language states it: the same ops over the
	// same weights the program above lowers to, which is what the converter
	// stores and a reader runs.
	Graph *mjGraph `json:"graph"`
}

// mjEach is the places i below Count where If holds.
type mjEach struct {
	Count string `json:"count"`
	If    string `json:"if"`
}

// mjTable is a constant table the converter writes for the tower, by its
// kind: sincos_axes is a resampler's 2-D sin/cos key positions, Width wide
// and Length rows an axis (sincosAxes).
type mjTable struct {
	Kind   string `json:"kind"`
	Width  string `json:"width"`
	Length string `json:"length"`
}

// mjMarks is a picture's marker rows (jlm.RoleVTileMarks): the text table's
// rows of the tokens Names names (markTable), or of the token ids IDs'
// expressions give, each an id or a list of them (markRows); then Grid's --
// a side x side grid whose cell r, c (from 0) is the token Name names where
// If holds and a zero row where not, or the ids of Each's expressions --
// then the tokens After names.
type mjMarks struct {
	Names []string    `json:"names"`
	IDs   []string    `json:"ids"`
	Grid  *mjMarkGrid `json:"grid"`
	After []string    `json:"after"`
}

type mjMarkGrid struct {
	Side string   `json:"side"`
	Name string   `json:"name"`
	Each []string `json:"each"`
	If   string   `json:"if"`
}

// mjPreStep is a step a picture takes, by its kind's name (towerSteps), its
// integers and its floats.
type mjPreStep struct {
	Kind   string   `json:"kind"`
	Ints   []string `json:"ints"`
	Floats []string `json:"floats"`
}

// mjTowerOp is one op of a stated program, by its name (towerOps): In its
// operands by the values earlier ops name with Out (the program's inputs are
// "in", "in1", ...; "@" and an expression is the value of that index), W its
// tensors by container role name (one ending in ? bound where the tower
// holds it; an op of no In reads the op before, and one of "in": [] reads
// nothing), If the condition the op is the program's under, Fn a stated op's
// function by name (towerFns) or Expr its expression over its operands x, y
// and z, and its numbers. An each op runs Ops once for each Var from Start
// below Count, a name its ops give rebound from one run to the next.
type mjTowerOp struct {
	Op    string      `json:"op"`
	If    string      `json:"if"`
	In    mjNames     `json:"in"`
	W     mjNames     `json:"w"`
	Out   string      `json:"out"`
	Fn    string      `json:"fn"`
	Expr  string      `json:"expr"`
	Var   string      `json:"var"`
	Start string      `json:"start"`
	Count string      `json:"count"`
	Ops   []mjTowerOp `json:"ops"`
	// Def is the op list a call runs (stateProg.defs); With are a stated
	// op's named subexpressions, each lowered once, in order, before Expr.
	Def  string      `json:"def"`
	With [][2]string `json:"with"`
	// Hash is an n-gram rows op's hash.
	Hash   *mjNGramHash `json:"hash"`
	Span   string       `json:"span"`
	Offset string       `json:"offset"`
	Width  string       `json:"width"`
	Eps    string       `json:"eps"`
	// Chain and Taps are a position resample's, by name (towerChains,
	// towerTaps).
	Chain string `json:"chain"`
	Taps  string `json:"taps"`
	// Const is the constant a stated op's function reads (scale).
	Const string `json:"const"`
	// GridW is a grid op's input grid's width in rows and Stride its step.
	GridW  string `json:"grid_w"`
	Stride string `json:"stride"`
	// Extent is the rows the op writes as an expression in the class's grid,
	// for an op that RESHAPES rows (jlm.RowExtent). An op that leaves the
	// count alone states none.
	Extent *mjExtent `json:"extent"`
}

// mjNGramHash is an n-gram rows op's hash (jlm.NGramHash), each an
// expression: the end-of-sequence and picture ids and the heads an n-gram,
// counts; the multipliers, offsets and vocabularies, lists of them.
type mjNGramHash struct {
	EOS      string `json:"eos"`
	Image    string `json:"image"`
	HeadsPer string `json:"heads_per"`
	Mul      string `json:"mul"`
	Off      string `json:"off"`
	Voc      string `json:"voc"`
}

// mjTowerBlock is the tower block's attributes: its heads, their width, its
// norm by name (layer or rms) and epsilon, and its MLP's activation: the
// file's (Vision.Activation), gated where Gated, or where Act is gelu_erf
// the erf form of the GELU the file states, which a class whose hidden_act
// is "gelu" runs and the file cannot say; or Fn, a function by name
// (towerFns) whatever the file says.
type mjTowerBlock struct {
	Heads   string       `json:"heads"`
	KVHeads string       `json:"kv_heads"`
	HeadDim string       `json:"head_dim"`
	Norm    string       `json:"norm"`
	Eps     string       `json:"eps"`
	Gated   bool         `json:"gated"`
	Act     string       `json:"act"`
	Fn      string       `json:"fn"`
	Rope    *mjTowerRope `json:"rope"`
	// AttnScale is the score scale where it is not 1/sqrt(head_dim), and
	// VNorm a weightless RMS norm over each head of v.
	AttnScale string `json:"attn_scale"`
	VNorm     bool   `json:"v_norm"`
	// Window is the side in patches of the windows the blocks attend in,
	// and Full the blocks that attend the whole picture.
	Window string  `json:"window"`
	Full   *mjEach `json:"full"`
}

// mjTowerRope is the block's rotary over the picture's grid
// (jlm.TowerRope): its base, width, NEOX pairs and origin, and its runs in
// groups: for each place j of a group's Count, its Each runs in order, their
// pairs, axis and frequency expressions of j.
type mjTowerRope struct {
	Base   string       `json:"base"`
	Dim    string       `json:"dim"`
	Neox   bool         `json:"neox"`
	Origin string       `json:"origin"`
	Runs   []mjRopeRuns `json:"runs"`
}

type mjRopeRuns struct {
	Count string      `json:"count"`
	Each  []mjRopeRun `json:"each"`
}

type mjRopeRun struct {
	Pairs string `json:"pairs"`
	Axis  string `json:"axis"`
	Freq  string `json:"freq"`
}

// mjTowerSpan is where a picture's rows sit in the prompt (jlm.TowerSpan):
// the text around them, or the marker tokens by their pieces (before_marks,
// after_marks), the text around a picture's number, its mark, whether its
// rows attend both ways (or where an expression over the text model's facts
// holds, bidir_if), and the grid divisor of an M-RoPE grid.
type mjTowerSpan struct {
	Before      string   `json:"before"`
	After       string   `json:"after"`
	BeforeMarks []string `json:"before_marks"`
	AfterMarks  []string `json:"after_marks"`
	IndexBefore string   `json:"index_before"`
	IndexAfter  string   `json:"index_after"`
	Mark        string   `json:"mark"`
	Bidir       bool     `json:"bidir"`
	BidirIf     string   `json:"bidir_if"`
	GridDiv     string   `json:"grid_div"`
}

func towerOps() map[string]jlm.OpCode {
	return map[string]jlm.OpCode{
		"patchify": jlm.TOpPatchify, "linear": jlm.TOpLinear, "pos_table": jlm.TOpPosTable, "add": jlm.TOpAdd,
		"layer_norm": jlm.TOpLayerNorm, "rms_norm": jlm.TOpRMSNorm, "regroup": jlm.TOpRegroup, "lead_row": jlm.TOpLeadRow,
		"drop_rows": jlm.TOpDropRows, "stated": jlm.TOpStated, "pool": jlm.TOpPool, "fold": jlm.TOpFold,
		"scale": jlm.TOpScale, "sum": jlm.TOpSum, "max": jlm.TOpMax, "concat": jlm.TOpConcat, "slice": jlm.TOpSlice,
		"mark_row": jlm.TOpMarkRow, "tail_row": jlm.TOpTailRow, "append_row": jlm.TOpAppendRow, "sub": jlm.TOpSub,
		"pos_resample": jlm.TOpPosResample, "rope": jlm.TOpRope, "ngram_rows": jlm.TOpNGramRows, "tail_conv": jlm.TOpTailConv,
		"shift": jlm.TOpShift, "row_break": jlm.TOpRowBreak, "wrap_rows": jlm.TOpWrapRows, "pos_axes": jlm.TOpPosAxes,
		"pos_buckets": jlm.TOpPosBuckets, "table_rows": jlm.TOpTableRows, "rows_attend": jlm.TOpRowsAttend,
		"unfold": jlm.TOpUnfold, "conv": jlm.TOpConv, "upsample": jlm.TOpUpsample, "frames": jlm.TOpFrames, "pic_floats": jlm.TOpPicFloats,
		"feature_norm": jlm.TOpFeatureNorm, "split_rows": jlm.TOpSplitRows, "row_conv": jlm.TOpRowConv, "gather": jlm.TOpGather, "gather_elems": jlm.TOpGatherElems,
		"row_group_sum": jlm.TOpRowGroupSum, "row_group_mean": jlm.TOpRowGroupMean, "row_group_spread": jlm.TOpRowGroupSpread,
	}
}

// towerSteps is every picture step a stater writes by name: the
// container's own and the projector library's processors' (mjPictures).
func towerSteps() (map[string]jlm.PreKind, error) {
	l, err := pictureLibrary()
	if err != nil {
		return nil, err
	}
	return l.kinds(), nil
}

func towerChains() map[string]uint8 {
	return map[string]uint8{"aligned": jlm.ResampleAligned, "half_pixel": jlm.ResampleHalfPixel}
}

func towerTaps() map[string]uint8 {
	return map[string]uint8{"bilinear": jlm.TapsBilinear, "linear": jlm.TapsLinear, "cubic": jlm.TapsCubic,
		"antialias": jlm.TapsAntialias}
}

func towerFns() map[string]func(e *jlm.ExprBuilder, c float32) {
	return map[string]func(e *jlm.ExprBuilder, c float32){
		"gelu_erf":  func(e *jlm.ExprBuilder, _ float32) { e.GELUErf(jlm.Operand(0)) },
		"gelu_tanh": func(e *jlm.ExprBuilder, _ float32) { e.GELUTanh(jlm.Operand(0)) },
		"scale":     func(e *jlm.ExprBuilder, c float32) { e.Fn(jlm.FnMul, jlm.Operand(0), jlm.Num(c)) },
		"swiglu":    func(e *jlm.ExprBuilder, _ float32) { e.Fn(jlm.FnMul, e.SiLU(jlm.Operand(0)), jlm.Operand(1)) },
		"relu":      func(e *jlm.ExprBuilder, _ float32) { e.Fn(jlm.FnMax, jlm.Operand(0), jlm.Num(0)) },
		"silu":      func(e *jlm.ExprBuilder, _ float32) { e.SiLU(jlm.Operand(0)) },
		"sq_sum": func(e *jlm.ExprBuilder, _ float32) {
			e.Fn(jlm.FnAdd, e.Fn(jlm.FnMul, jlm.Operand(0), jlm.Operand(0)), e.Fn(jlm.FnMul, jlm.Operand(1), jlm.Operand(1)))
		},
		"log_add": func(e *jlm.ExprBuilder, c float32) { e.Fn(jlm.FnLog, e.Fn(jlm.FnAdd, jlm.Operand(0), jlm.Num(c))) },
		"add_half": func(e *jlm.ExprBuilder, _ float32) {
			e.Fn(jlm.FnAdd, jlm.Operand(0), e.Fn(jlm.FnMul, jlm.Operand(1), jlm.Num(0.5)))
		},
		"glu": func(e *jlm.ExprBuilder, _ float32) {
			e.Fn(jlm.FnMul, jlm.Operand(0), e.Fn(jlm.FnSigmoid, jlm.Operand(1)))
		},
	}
}

func towerNorms() map[string]jlm.NormKind {
	return map[string]jlm.NormKind{"layer": jlm.NormLayer, "rms": jlm.NormRMS}
}

// check refuses a statement naming an op, a step (none of kinds), a
// function, a norm or a role the container does not know, and compiles its
// expressions, each reading only the tower's facts.
func (t *mjTower) check(kinds map[string]jlm.PreKind) error {
	roles := rolesByName()
	role := func(n string) error {
		if _, ok := roles[strings.TrimSuffix(n, "?")]; !ok {
			return fmt.Errorf("%q is no role the container names", n)
		}
		return nil
	}
	for _, n := range t.Requires {
		if err := role(n); err != nil {
			return err
		}
	}
	var srcs []string
	for _, r := range t.Require {
		srcs = append(srcs, r.That)
	}
	pre, progs := slices.Clone(t.Pre), [][]mjTowerOp{t.Entry, t.Head, t.Readout}
	for _, c := range slices.Sorted(maps.Keys(t.Processors)) {
		if len(t.Processors[c]) == 0 {
			return fmt.Errorf("processor %q states no steps", c)
		}
		pre = append(pre, t.Processors[c]...)
	}
	lets := map[string]bool{}
	for _, l := range t.Let {
		lets[l[0]] = true
		srcs = append(srcs, l[1])
	}
	for _, n := range t.Drops {
		if err := role(n); err != nil {
			return err
		}
	}
	if ch := t.Chain; ch != nil {
		srcs = append(srcs, ch.Count, ch.Start.H, ch.Start.W, ch.Start.C, ch.Stage, ch.EntryRows)
		srcs = append(srcs, ch.HeadFrom...)
		for _, g := range ch.EntryIn {
			srcs = append(srcs, g.H, g.W, g.C)
		}
		for _, r := range ch.Require {
			srcs = append(srcs, r.That)
		}
		for _, l := range ch.Let {
			lets[l[0]] = true
			srcs = append(srcs, l[1])
		}
		for _, k := range ch.Kinds {
			for _, n := range k.Requires {
				if err := role(n); err != nil {
					return err
				}
			}
			for _, l := range k.Let {
				lets[l[0]] = true
				srcs = append(srcs, l[1])
			}
			for _, r := range k.Require {
				srcs = append(srcs, r.That)
			}
			srcs = append(srcs, k.If, k.Next.H, k.Next.W, k.Next.C)
			progs = append(progs, k.Ops)
		}
	}
	if tp := t.Taps; tp != nil {
		if err := role(tp.Of); err != nil {
			return err
		}
		progs = append(progs, tp.Prog)
	}
	if vd := t.Video; vd != nil {
		pre, progs = append(slices.Clone(pre), vd.Pre...), append(progs, vd.Entry)
		srcs = append(srcs, vd.DefaultFps, vd.MaxFrames, vd.Group, vd.If)
		var pieces func([]mjPiece) error
		pieces = func(ps []mjPiece) error {
			for _, p := range ps {
				if f := p.Format; f != nil && f.Words != "" {
					srcs = append(srcs, f.Words)
				}
				if p.Value != nil {
					if _, err := videoExpr(*p.Value); err != nil {
						return err
					}
				}
				if err := pieces(p.Groups); err != nil {
					return err
				}
				if err := pieces(p.Between); err != nil {
					return err
				}
			}
			return nil
		}
		if err := pieces(vd.Prompt); err != nil {
			return fmt.Errorf("the video's prompt: %w", err)
		}
		for _, x := range []*mjVideoExpr{&vd.Count, &vd.Index, &vd.Sized, vd.Stride} {
			if x == nil {
				continue
			}
			if _, err := videoExpr(*x); err != nil {
				return fmt.Errorf("the video: %w", err)
			}
		}
	}
	for _, p := range pre {
		if _, ok := kinds[p.Kind]; !ok {
			return fmt.Errorf("step %q is not one the converter states", p.Kind)
		}
		srcs = append(append(srcs, p.Ints...), p.Floats...)
	}
	read, _, err := progsCheck(progs, []string{"untile", "clip_mask"}, nil, role)
	if err != nil {
		return err
	}
	srcs = append(srcs, read...)
	srcs = append(srcs, t.ReadoutRows)
	// What a picture's rows are is a statement every tower over a PICTURE
	// makes: the engine reads it off the container, and a tower that states
	// nothing leaves it reading zeros. A front that reads a clip's frames or
	// a denoiser's own values has no picture grid and states none.
	if len(t.Entry) > 0 && t.Entry[0].Op == "patchify" && (t.Shape == nil || t.Shape.Patch == "") {
		return fmt.Errorf("states nothing about what its picture's rows are cut from")
	}
	if sh := t.Shape; sh != nil {
		srcs = append(srcs, sh.Patch, sh.Lead, sh.Tail, sh.Merge, sh.Marks,
			sh.Line, sh.Frame, sh.Trim, sh.Ends, sh.RowsAttend)
	}
	b := t.Block
	if _, ok := towerNorms()[b.Norm]; !ok && (t.Chain == nil || b.Norm != "") {
		return fmt.Errorf("norm %q is not layer or rms", b.Norm)
	}
	if b.Act != "" && b.Act != "gelu_erf" {
		return fmt.Errorf("activation %q is not the file's or gelu_erf", b.Act)
	}
	if _, ok := towerFns()[b.Fn]; b.Fn != "" && (!ok || b.Act != "" || b.Gated) {
		return fmt.Errorf("block function %q is not one a stated op runs, or is stated beside the file's activation", b.Fn)
	}
	for _, tb := range t.Tables {
		if tb.Kind != "sincos_axes" {
			return fmt.Errorf("table %q is not one the converter writes", tb.Kind)
		}
		srcs = append(srcs, tb.Width, tb.Length)
	}
	if m := t.Marks; m != nil {
		ids := len(m.IDs) > 0 || m.Grid != nil && len(m.Grid.Each) > 0
		if ids && (len(m.Names) > 0 || len(m.After) > 0 || m.Grid != nil && m.Grid.Name != "") {
			return fmt.Errorf("a picture's marks are rows of named tokens or of token ids, not both")
		}
		srcs = append(srcs, m.IDs...)
		if g := m.Grid; g != nil {
			srcs = append(append(srcs, g.Side, g.Name, g.If), g.Each...)
		}
	}
	srcs = append(srcs, b.Heads, b.KVHeads, b.HeadDim, b.Eps, b.AttnScale, b.Window, t.Span.GridDiv, t.Span.BidirIf)
	if f := b.Full; f != nil {
		srcs = append(srcs, f.Count, f.If)
	}
	if r := b.Rope; r != nil {
		srcs = append(srcs, r.Base, r.Dim, r.Origin)
		for _, g := range r.Runs {
			srcs = append(srcs, g.Count)
			for _, e := range g.Each {
				srcs = append(srcs, e.Pairs, e.Axis, e.Freq)
			}
		}
	}
	t.exprs = map[string]*jinja.Expr{}
	for _, src := range srcs {
		if src == "" || t.exprs[src] != nil {
			continue
		}
		x, err := jinja.CompileExpr(src)
		if err != nil {
			return err
		}
		for _, n := range x.Names() {
			if !lets[n] && !slices.Contains([]string{"v", "src", "has", "dims", "kr", "vec", "vocab_index", "text", "filter", "prec", "j", "r", "c",
				"side", "i", "tap", "token", "tokens", "blk", "h", "w", "next", "outs", "last", "last_of_stage", "from"}, n) {
				return fmt.Errorf("%q reads %q, which is not the tower's facts (v, src, has, dims, text), a resize's names "+
					"(filter, prec), a rotary run's place (j), a mark's cell (r, c, side), a block's place (i) or a tap's facts (tap)", src, n)
			}
		}
		t.exprs[src] = x
	}
	return nil
}

// visionGeom is a picture tower's geometry, a statement's v: longest_edge
// the longer side a picture is resized to before it is cut, as the mmproj
// or the publisher's processor config states it, 0 where neither does.
func visionGeom(v *jlm.Vision, longestEdge int32) jinja.Value {
	list := func(xs [3]float32) jinja.Value {
		out := make([]jinja.Value, len(xs))
		for i, x := range xs {
			out[i] = jinja.NewFloat(float64(x))
		}
		return jinja.NewList(out)
	}
	geom := jinja.NewDict()
	for k, x := range map[string]uint32{"layers": v.NLayer, "embd": v.NEmbd, "heads": v.NHead, "ffn": v.NFFN,
		"image_size": v.ImageSize, "patch_size": v.PatchSize, "proj_dim": v.ProjDim, "scale": v.Scale,
		"min_tiles": v.MinTiles, "max_tiles": v.MaxTiles, "min_pixels": v.MinPixels, "max_pixels": v.MaxPixels,
		"win_pattern": v.WinPattern, "win_size": v.WinSize, "tile_size": v.TileSize, "widest_picture": widestPicture} {
		geom.AsDict().Set(k, jinja.NewInt(int64(x)))
	}
	geom.AsDict().Set("longest_edge", jinja.NewInt(int64(longestEdge)))
	geom.AsDict().Set("eps", jinja.NewFloat(float64(v.Eps)))
	geom.AsDict().Set("tolerance", jinja.NewFloat(float64(v.Tolerance)))
	geom.AsDict().Set("bicubic", jinja.NewBool(v.Flags.Has(jlm.FlagVisionBicubic)))
	geom.AsDict().Set("mean", list(v.Mean))
	geom.AsDict().Set("std", list(v.Std))
	return geom
}

// audioGeom is an audio tower's geometry, a statement's v: rows the rows a
// block is formed for (audioRows).
func audioGeom(a *jlm.Audio) jinja.Value {
	geom := jinja.NewDict()
	for k, x := range map[string]uint32{"layers": a.NLayer, "embd": a.NEmbd, "heads": a.NHead, "ffn": a.NFFN,
		"conv_kernel": a.ConvKernel, "mel_bins": a.MelBins, "sub_channels": a.SubChannels, "proj_dim": a.ProjDim,
		"res_width": a.ResWidth, "sample_rate": a.SampleRate, "n_fft": a.NFFT, "window": a.Window, "hop": a.Hop,
		"max_samples": a.MaxSamples, "rows": uint32(audioRows(a))} {
		geom.AsDict().Set(k, jinja.NewInt(int64(x)))
	}
	geom.AsDict().Set("eps", jinja.NewFloat(float64(a.Eps)))
	return geom
}

// towerFacts is what a tower statement's expressions read: v the tower's
// geometry, has its tensors outside the blocks by role name, dims their
// shapes, text the text model's facts a tower reads, filter and prec a
// resize's filters and arithmetics, and token and tokens a marker's ids.
// towerFacts is the namespace a tower's statement reads. src is the source's
// own keys, the same fact the trunk's statements read (ggufKeys, hfKeys), so a
// statement can take a fact from the file in front of it rather than from a
// record another file format's keys filled.
func towerFacts(s *jlm.Source, geom, src jinja.Value) map[string]jinja.Value {
	has, dims := jinja.NewDict(), jinja.NewDict()
	for i := range s.Tensors {
		t := &s.Tensors[i]
		if t.Block != jlm.DenseBlock || t.Owner != jlm.OwnerOther {
			continue
		}
		has.AsDict().Set(t.Role.String(), jinja.NewBool(true))
		ds := make([]jinja.Value, t.NDim)
		for d := range ds {
			ds[d] = jinja.NewInt(int64(t.Dims[d]))
		}
		dims.AsDict().Set(t.Role.String(), jinja.NewList(ds))
	}
	filter, prec := jinja.NewDict(), jinja.NewDict()
	for k, f := range filterNames() {
		filter.AsDict().Set(k, jinja.NewInt(int64(f)))
	}
	for k, p := range precisionNames() {
		prec.AsDict().Set(k, jinja.NewInt(int64(p)))
	}
	kr := jinja.NewDict()
	for i := range s.Tensors {
		if t := &s.Tensors[i]; t.Block == jlm.DenseBlock && t.Owner == jlm.OwnerOther {
			kr.AsDict().Set(t.Role.String(), krOf(t))
		}
	}
	vec := jinja.NewCallable("vec", func(args []jinja.Value, _ map[string]jinja.Value) (jinja.Value, error) {
		return vecFact(s, jlm.DenseBlock, args)
	})
	vocabIndex := jinja.NewCallable("vocab_index", func(args []jinja.Value, _ map[string]jinja.Value) (jinja.Value, error) {
		if len(args) != 1 || !args[0].IsString() {
			return jinja.Undefined(), fmt.Errorf("vocab_index reads one token")
		}
		i := -1
		if s.Vocab != nil {
			i = slices.Index(s.Vocab.Tokens, args[0].AsString())
		}
		return jinja.NewInt(int64(i)), nil
	})
	text := jinja.NewDict()
	if s.Config != nil {
		text.AsDict().Set("bidir_layers", jinja.NewInt(int64(len(s.Config.BidirLayers))))
	}
	piece := func(args []jinja.Value) (string, error) {
		if len(args) != 1 || !args[0].IsString() {
			return "", fmt.Errorf("a token's piece is one string")
		}
		return args[0].AsString(), nil
	}
	token := jinja.NewCallable("token", func(args []jinja.Value, _ map[string]jinja.Value) (jinja.Value, error) {
		p, err := piece(args)
		if err != nil {
			return jinja.Undefined(), err
		}
		ids, err := markerIDs(s, p)
		if err != nil {
			return jinja.Undefined(), err
		}
		return jinja.NewInt(int64(ids[0])), nil
	})
	tokens := jinja.NewCallable("tokens", func(args []jinja.Value, _ map[string]jinja.Value) (jinja.Value, error) {
		p, err := piece(args)
		if err != nil {
			return jinja.Undefined(), err
		}
		ids, err := markerIDs(s, p)
		if err != nil {
			// A piece the vocabulary has no token for is its characters'.
			ids = nil
			for _, ch := range p {
				id, err := markerIDs(s, string(ch))
				if err != nil {
					return jinja.Undefined(), err
				}
				ids = append(ids, id...)
			}
		}
		out := make([]jinja.Value, len(ids))
		for i, id := range ids {
			out[i] = jinja.NewInt(int64(id))
		}
		return jinja.NewList(out), nil
	})
	return map[string]jinja.Value{"v": geom, "src": src, "has": has, "dims": dims, "kr": kr, "vec": vec,
		"vocab_index": vocabIndex, "text": text, "filter": filter, "prec": prec, "token": token, "tokens": tokens}
}

// state is the picture tower t states for s, its pictures' longest edge
// longestEdge (visionGeom), refused where s lacks a tensor it requires or its
// facts fail a requirement.
func (t *mjTower) state(by string, s *jlm.Source, src jinja.Value, longestEdge int32, took func(mjTowerOp) error) (*jlm.Tower, error) {
	return t.stateOf(by, s, s.Vision.Projector, visionGeom(s.Vision, longestEdge), src, took, nil, runConfig(s.Vision), 0)
}

// programs is each op list t states as a program: its entry, its head, each
// chain kind's, its video's entry and its taps'.
func (t *mjTower) programs() [][]mjTowerOp {
	out := [][]mjTowerOp{t.Entry, t.Head}
	if len(t.Readout) > 0 {
		out = append(out, t.Readout)
	}
	if t.Chain != nil {
		for _, k := range t.Chain.Kinds {
			out = append(out, k.Ops)
		}
	}
	if t.Video != nil {
		out = append(out, t.Video.Entry)
	}
	if t.Taps != nil {
		out = append(out, t.Taps.Prog)
	}
	return out
}

// stateOf is the tower t states over s's tensors, projector proj's, its
// geometry geom, took (where not nil) called with each op its programs run,
// its readout stated into readout where that is not nil.
func (t *mjTower) stateOf(by string, s *jlm.Source, proj jlm.Projector, geom, src jinja.Value, took func(mjTowerOp) error,
	readout *jlm.Program, rc *jlm.Config, base int) (*jlm.Tower, error) {
	facts := towerFacts(s, geom, src)
	has := facts["has"].AsDict()
	held := func(n string) bool {
		v, ok := has.Get(n)
		return ok && v.IsTruthy()
	}
	value := func(src string) (jinja.Value, error) {
		x, err := t.exprs[src].Eval(facts, blockExprSteps)
		if err == nil && x.IsUndefined() {
			err = fmt.Errorf("%q is undefined", src)
		}
		if err != nil {
			return jinja.Undefined(), fmt.Errorf("convert: %s: %v: %w", by, proj, err)
		}
		return x, nil
	}
	num := func(src string) (float64, error) {
		if src == "" {
			return 0, nil
		}
		x, err := value(src)
		if err != nil {
			return 0, err
		}
		switch {
		case x.IsInt():
			return float64(x.AsInt()), nil
		case x.IsFloat():
			return x.AsFloat(), nil
		}
		return 0, fmt.Errorf("convert: %s: %v: %q is not a number", by, proj, src)
	}
	for _, n := range t.Requires {
		if !held(n) {
			return nil, fmt.Errorf("convert: %s: %v: the tower has no %s", by, proj, n)
		}
	}
	require := func(rs []mjRequire) error {
		for _, r := range rs {
			x, err := value(r.That)
			if err != nil {
				return err
			}
			if !x.IsTruthy() {
				return fmt.Errorf("convert: %s: %v: %s", by, proj, r.Else)
			}
		}
		return nil
	}
	let := func(ls [][2]string) error {
		for _, l := range ls {
			x, err := value(l[1])
			if err != nil {
				return err
			}
			facts[l[0]] = x
		}
		return nil
	}
	if err := let(t.Let); err != nil {
		return nil, err
	}
	if err := require(t.Require); err != nil {
		return nil, err
	}
	roles := rolesByName()
	pb := &stateProg{where: fmt.Sprintf("%s: %v", by, proj), value: value, num: num, facts: facts, took: took,
		role: func(n string) (jlm.Role, bool) {
			r, ok := roles[n]
			return r, ok
		}}
	prog := pb.prog
	kinds, err := towerSteps()
	if err != nil {
		return nil, err
	}
	steps := func(sts []mjPreStep) ([]jlm.PreStep, error) {
		var out []jlm.PreStep
		for _, st := range sts {
			step := jlm.PreStep{Kind: kinds[st.Kind]}
			for _, src := range st.Ints {
				x, err := num(src)
				if err != nil {
					return nil, err
				}
				step.Ints = append(step.Ints, int32(x))
			}
			for _, src := range st.Floats {
				x, err := num(src)
				if err != nil {
					return nil, err
				}
				step.Floats = append(step.Floats, float32(x))
			}
			out = append(out, step)
		}
		return out, nil
	}
	out := &jlm.Tower{Version: jlm.TowerVersion}
	if out.Pre, err = steps(t.Pre); err != nil {
		return nil, err
	}
	// The entry's input is the picture, where an op reads it: the first op
	// that runs reads it unless it names its inputs, and any op may name it.
	// An entry that never does (a clip's frames, read from the call) has none.
	entryIn, first := 0, true
	for _, o := range t.Entry {
		if o.If != "" {
			on, err := value(o.If)
			if err != nil {
				return nil, err
			}
			if !on.IsTruthy() {
				continue
			}
		}
		if first && o.In == nil || slices.Contains(o.In, "in") {
			entryIn = 1
		}
		first = false
	}
	if out.Entry, err = prog(t.Entry, entryIn, held); err != nil {
		return nil, err
	}
	var chainShapes [][2]int
	if ch := t.Chain; ch != nil {
		if chainShapes, err = t.chain(s, ch, out, rc, base, facts, src, jlm.OwnerOther, value, num, require, let, prog); err != nil {
			return nil, err
		}
	}
	if out.Head, err = prog(t.Head, 1+len(out.HeadFrom), held); err != nil {
		return nil, err
	}
	if readout != nil {
		if len(t.Readout) == 0 {
			return nil, fmt.Errorf("convert: %s: %v: the tower states no readout", by, proj)
		}
		if *readout, err = prog(t.Readout, 0, held); err != nil {
			return nil, err
		}
		if t.ReadoutGraph == nil {
			return nil, fmt.Errorf("convert: %s: %v: states no graph for its readout", by, proj)
		}
		names, err := readTensorNames()
		if err != nil {
			return nil, err
		}
		n, err := num(t.ReadoutRows)
		if err != nil {
			return nil, fmt.Errorf("convert: %s: %v: the readout's rows: %w", by, proj, err)
		}
		g, err := towerReadoutGraph(rc, s, jlm.OwnerOther, t.ReadoutGraph, src, facts, names, int(n), *readout)
		if err != nil {
			return nil, fmt.Errorf("convert: %s: %v: the readout: %w", by, proj, err)
		}
		out.ReadoutGraph = g
	}
	b := t.Block
	if t.Chain != nil {
		b = mjTowerBlock{}
	}
	var heads, kv, hd, eps float64
	for _, f := range []struct {
		src string
		to  *float64
	}{{b.Heads, &heads}, {b.KVHeads, &kv}, {b.HeadDim, &hd}, {b.Eps, &eps}} {
		if *f.to, err = num(f.src); err != nil {
			return nil, err
		}
	}
	var act jlm.Expr
	if t.Chain == nil {
		act, err = s.Vision.Activation(b.Gated)
	}
	switch {
	case b.Act == "gelu_erf":
		act, err = erfGELU(s.Vision, by)
	case b.Fn != "":
		var e jlm.ExprBuilder
		towerFns()[b.Fn](&e, 0)
		act, err = jlm.Expr{Terms: e.T}, nil
	}
	if err != nil {
		return nil, err
	}
	attn, err := num(b.AttnScale)
	if err != nil {
		return nil, err
	}
	window, err := num(b.Window)
	if err != nil {
		return nil, err
	}
	if t.Chain == nil {
		out.Block = jlm.TowerBlock{NHead: uint32(heads), NKVHead: uint32(kv), HeadDim: uint32(hd), Norm: towerNorms()[b.Norm],
			Eps: float32(eps), AttnScale: float32(attn), Act: act, VNorm: b.VNorm, Window: int32(window)}
	}
	if sh := t.Shape; sh != nil {
		if out.Shape, err = towerShapeOf(sh, int(out.Block.Window), num, value); err != nil {
			return nil, err
		}
	}
	if f := b.Full; f != nil {
		n, err := num(f.Count)
		if err != nil {
			return nil, err
		}
		for i := range int(n) {
			facts["i"] = jinja.NewInt(int64(i))
			on, err := value(f.If)
			if err != nil {
				return nil, err
			}
			if on.IsTruthy() {
				out.Block.Full = append(out.Block.Full, int32(i))
			}
		}
		delete(facts, "i")
	}
	if r := b.Rope; r != nil {
		rope := &out.Block.Rope
		var base, dim, origin float64
		for _, f := range []struct {
			src string
			to  *float64
		}{{r.Base, &base}, {r.Dim, &dim}, {r.Origin, &origin}} {
			if *f.to, err = num(f.src); err != nil {
				return nil, err
			}
		}
		rope.Base, rope.Dim, rope.Neox, rope.Origin = float32(base), int32(dim), r.Neox, int32(origin)
		for _, g := range r.Runs {
			n, err := num(g.Count)
			if err != nil {
				return nil, err
			}
			for j := range int(n) {
				facts["j"] = jinja.NewInt(int64(j))
				for _, e := range g.Each {
					var run [3]float64
					for k, src := range []string{e.Pairs, e.Axis, e.Freq} {
						if run[k], err = num(src); err != nil {
							return nil, err
						}
					}
					rope.Runs = append(rope.Runs, jlm.TowerRopeRun{Pairs: int32(run[0]), Axis: int32(run[1]), Freq: int32(run[2])})
				}
			}
			delete(facts, "j")
		}
	}
	sp := t.Span
	div, err := num(sp.GridDiv)
	if err != nil {
		return nil, err
	}
	out.Span = jlm.TowerSpan{BeforeText: sp.Before, AfterText: sp.After, IndexBefore: sp.IndexBefore, IndexAfter: sp.IndexAfter,
		Mark: sp.Mark, Bidir: sp.Bidir, GridDiv: int32(div)}
	if sp.BidirIf != "" {
		on, err := value(sp.BidirIf)
		if err != nil {
			return nil, err
		}
		out.Span.Bidir = on.IsTruthy()
	}
	if len(sp.BeforeMarks) != 0 {
		if out.Span.Before, err = markerIDs(s, sp.BeforeMarks...); err != nil {
			return nil, err
		}
	}
	if len(sp.AfterMarks) != 0 {
		if out.Span.After, err = markerIDs(s, sp.AfterMarks...); err != nil {
			return nil, err
		}
	}
	video := t.Video != nil
	if video && t.Video.If != "" {
		on, err := value(t.Video.If)
		if err != nil {
			return nil, err
		}
		video = on.IsTruthy()
	}
	if vd := t.Video; video {
		v := &jlm.Video{Once: vd.Once}
		var fps, most, group float64
		for _, f := range []struct {
			src string
			to  *float64
		}{{vd.DefaultFps, &fps}, {vd.MaxFrames, &most}, {vd.Group, &group}} {
			if *f.to, err = num(f.src); err != nil {
				return nil, err
			}
		}
		v.DefaultFps, v.MaxFrames, v.Group = float32(fps), int32(most), int32(group)
		for _, x := range []struct {
			from mjVideoExpr
			to   *jlm.Expr
		}{{vd.Count, &v.Count}, {vd.Index, &v.Index}, {vd.Sized, &v.Sized}} {
			if *x.to, err = videoExpr(x.from); err != nil {
				return nil, fmt.Errorf("convert: %s: %v: the video: %w", by, proj, err)
			}
		}
		if vd.Stride != nil {
			x, err := videoExpr(*vd.Stride)
			if err != nil {
				return nil, fmt.Errorf("convert: %s: %v: the video's stride: %w", by, proj, err)
			}
			v.Stride = &x
		}
		if v.Pre, err = steps(vd.Pre); err != nil {
			return nil, err
		}
		if len(vd.Entry) != 0 {
			if v.Entry, err = prog(vd.Entry, max(vd.Inputs, 1), held); err != nil {
				return nil, err
			}
		}
		if v.Prompt, err = prompt(vd.Prompt, s, &out.Span, num); err != nil {
			return nil, fmt.Errorf("convert: %s: %v: the video's prompt: %w", by, proj, err)
		}
		out.Video = v
		if vd.Template != "" {
			withVideoTemplate(s.Vocab, vd.Template)
		}
	}
	if tp := t.Taps; tp != nil {
		names, err := readTensorNames()
		if err != nil {
			return nil, err
		}
		// A tap reads the rows its block leaves and writes as many as the
		// head does, so it is held over the same grid and the same count as
		// the head is.
		tapProbe, tapRows := [2]int{24, 16}, 24*16
		if out.Shape != nil && out.Shape.Patch >= 1 {
			gw, gh := probeGrid(out, 24, 16)
			tapProbe = [2]int{gw, gh}
			tapRows = gw*gh + int(out.Shape.Lead) + int(out.Shape.Tail)
		}
		at := map[int32][]uint64{}
		r := roles[tp.Of]
		for i := range s.Tensors {
			if x := &s.Tensors[i]; x.Block == jlm.DenseBlock && x.Role == r {
				at[x.Index] = x.Dims[:x.NDim]
			}
		}
		for _, b := range slices.Sorted(maps.Keys(at)) {
			tap := jinja.NewDict()
			tap.AsDict().Set("block", jinja.NewInt(int64(b)))
			ds := make([]jinja.Value, len(at[b]))
			for d, x := range at[b] {
				ds[d] = jinja.NewInt(int64(x))
			}
			tap.AsDict().Set("dims", jinja.NewList(ds))
			facts["tap"] = tap
			p, err := prog(tp.Prog, 1, held)
			if err != nil {
				return nil, err
			}
			rec := jlm.TowerTap{Block: b, Prog: p}
			if tp.Graph != nil && rc != nil && s.Vision != nil {
				g, err := towerTapGraph(rc, s, jlm.OwnerOther, tp.Graph, src, facts,
					names, b, tapProbe, tapRows, p)
				if err != nil {
					return nil, fmt.Errorf("convert: %s: %v: tap %d: %w", by, proj, b, err)
				}
				rec.Graph = g
			}
			out.Taps = append(out.Taps, rec)
		}
		delete(facts, "tap")
	}
	for _, tb := range t.Tables {
		w, err := num(tb.Width)
		if err != nil {
			return nil, err
		}
		n, err := num(tb.Length)
		if err != nil {
			return nil, err
		}
		if err := sincosAxes(s, int(w), int(n)); err != nil {
			return nil, err
		}
	}
	if m := t.Marks; m != nil && (len(m.IDs) > 0 || m.Grid != nil && len(m.Grid.Each) > 0) {
		var ids []int32
		add := func(src string) error {
			x, err := value(src)
			if err != nil {
				return err
			}
			switch {
			case x.IsInt():
				ids = append(ids, int32(x.AsInt()))
			case x.IsList():
				for _, y := range x.AsList().Items {
					ids = append(ids, int32(y.AsInt()))
				}
			default:
				return fmt.Errorf("convert: %s: %v: a mark %q is no token id", by, proj, src)
			}
			return nil
		}
		for _, src := range m.IDs {
			if err := add(src); err != nil {
				return nil, err
			}
		}
		if g := m.Grid; g != nil {
			n, err := num(g.Side)
			if err != nil {
				return nil, err
			}
			for r := range int(n) {
				for c := range int(n) {
					facts["r"], facts["c"] = jinja.NewInt(int64(r)), jinja.NewInt(int64(c))
					for _, src := range g.Each {
						if err := add(src); err != nil {
							return nil, err
						}
					}
				}
			}
			delete(facts, "r")
			delete(facts, "c")
		}
		if err := markRows(s, ids); err != nil {
			return nil, err
		}
	} else if m != nil {
		names := slices.Clone(m.Names)
		if g := m.Grid; g != nil {
			n, err := num(g.Side)
			if err != nil {
				return nil, err
			}
			side := int(n)
			facts["side"] = jinja.NewInt(int64(side))
			grid := make([]string, side*side)
			for r := range side {
				for c := range side {
					facts["r"], facts["c"] = jinja.NewInt(int64(r)), jinja.NewInt(int64(c))
					on, err := value(g.If)
					if err != nil {
						return nil, err
					}
					if !on.IsTruthy() {
						continue
					}
					x, err := value(g.Name)
					if err != nil {
						return nil, err
					}
					if !x.IsString() {
						return nil, fmt.Errorf("convert: %s: %v: a mark's name %q is not a string", by, proj, g.Name)
					}
					grid[r*side+c] = x.AsString()
				}
			}
			delete(facts, "r")
			delete(facts, "c")
			delete(facts, "side")
			names = append(names, grid...)
		}
		if err := markTable(s, append(names, m.After...)); err != nil {
			return nil, err
		}
	}
	if len(t.Drops) > 0 {
		kept := s.Tensors[:0]
		for _, x := range s.Tensors {
			if !slices.ContainsFunc(t.Drops, func(n string) bool { return roles[n] == x.Role }) {
				kept = append(kept, x)
			}
		}
		s.Tensors = kept
	}
	// A chained tower states its entry and its head here, where the chain's
	// own values are still in hand and its shape is already stated.
	if t.Chain != nil {
		if err := chainTowerGraphs(s, t, out, rc, src, facts, jlm.OwnerOther, chainShapes, num); err != nil {
			return nil, fmt.Errorf("convert: %s: %v: %w", by, proj, err)
		}
	}
	return out, nil
}

// libraryTower is what the projector library states for projector p's
// tower, and the file stating it; nil where it states none.
func libraryTower(p jlm.Projector) (*mjTower, string, error) {
	e, err := projectorFor(p)
	if err != nil || e == nil || e.Tower == nil {
		return nil, "", err
	}
	return e.Tower, "convert/projectors.json", nil
}

// chain states ch's blocks in out (out.Chain, out.HeadFrom), each block's
// facts set while its kind and program are read.
func (t *mjTower) chain(s *jlm.Source, ch *mjChain, out *jlm.Tower, rc *jlm.Config, base int, facts map[string]jinja.Value,
	src jinja.Value, own jlm.Owner, value func(string) (jinja.Value, error), num func(string) (float64, error),
	require func([]mjRequire) error, let func([][2]string) error,
	prog func([]mjTowerOp, int, func(string) bool) (jlm.Program, error)) ([][2]int, error) {
	names, err := readTensorNames()
	if err != nil {
		return nil, err
	}
	n, err := num(ch.Count)
	if err != nil {
		return nil, err
	}
	var grid [3]float64
	for k, src := range []string{ch.Start.H, ch.Start.W, ch.Start.C} {
		if grid[k], err = num(src); err != nil {
			return nil, err
		}
	}
	gridOf := func(g [3]float64) jinja.Value {
		d := jinja.NewDict()
		for k, name := range []string{"h", "w", "c"} {
			d.AsDict().Set(name, jinja.NewInt(int64(g[k])))
		}
		return d
	}
	var outs []jinja.Value
	var lastOf []int
	// Each block's OUTPUT, as its stated graph writes it: what the head reads
	// from the last block and from whichever earlier block its kind names.
	var shapes [][2]int
	for i := range int(n) {
		blk, has := chainBlockFacts(s, int32(i))
		facts["blk"], facts["i"] = blk, jinja.NewInt(int64(i))
		facts["h"], facts["w"], facts["c"] = jinja.NewInt(int64(grid[0])), jinja.NewInt(int64(grid[1])), jinja.NewInt(int64(grid[2]))
		if err := let(ch.Let); err != nil {
			return nil, err
		}
		var kind *mjKind
		for k := range ch.Kinds {
			if ch.Kinds[k].If == "" {
				kind = &ch.Kinds[k]
				break
			}
			on, err := value(ch.Kinds[k].If)
			if err != nil {
				return nil, err
			}
			if on.IsTruthy() {
				kind = &ch.Kinds[k]
				break
			}
		}
		if kind == nil {
			return nil, fmt.Errorf("convert: block %d is none of the kinds the tower states", i)
		}
		for _, r := range kind.Requires {
			if !has[r] {
				return nil, fmt.Errorf("convert: block %d has no %s", i, r)
			}
		}
		if err := let(kind.Let); err != nil {
			return nil, err
		}
		if err := require(kind.Require); err != nil {
			return nil, err
		}
		var next [3]float64
		for k, src := range []string{kind.Next.H, kind.Next.W, kind.Next.C} {
			if next[k], err = num(src); err != nil {
				return nil, err
			}
		}
		facts["next"] = gridOf(next)
		from, err := chainFrom(kind.From, i, num)
		if err != nil {
			return nil, err
		}
		p, err := prog(kind.Ops, 1+len(from), func(r string) bool { return has[r] })
		if err != nil {
			return nil, err
		}
		cb := jlm.ChainBlock{Rows: int32(grid[0] * grid[1]), Width: int32(grid[2]), From: from, Prog: p}
		// What the block RUNS is its kind's statement, held to what its
		// program lowers to while both are written.
		shape := [2]int{int(cb.Rows), int(cb.Width)}
		if kind.Graph != nil && rc != nil {
			g, sh, err := chainBlockGraph(rc, s, base+i, own, kind.Graph, src, facts, names, &cb, p)
			if err != nil {
				return nil, fmt.Errorf("convert: block %d: %w", i, err)
			}
			cb.Graph, shape = g, sh
		}
		shapes = append(shapes, shape)
		out.Chain = append(out.Chain, cb)
		stage, err := num(ch.Stage)
		if err != nil {
			return nil, err
		}
		o := gridOf(next)
		o.AsDict().Set("stage", jinja.NewInt(int64(stage)))
		outs = append(outs, o)
		for len(lastOf) <= int(stage) {
			lastOf = append(lastOf, -1)
		}
		lastOf[int(stage)] = i
		grid = next
	}
	for _, name := range []string{"blk", "i", "h", "w", "c", "next"} {
		delete(facts, name)
	}
	for _, l := range ch.Let {
		delete(facts, l[0])
	}
	for _, k := range ch.Kinds {
		for _, l := range k.Let {
			delete(facts, l[0])
		}
	}
	if len(outs) == 0 {
		return nil, fmt.Errorf("convert: the tower has no blocks")
	}
	ls := make([]jinja.Value, len(lastOf))
	for k, x := range lastOf {
		ls[k] = jinja.NewInt(int64(x))
	}
	facts["outs"], facts["last"], facts["last_of_stage"] = jinja.NewList(outs), jinja.NewInt(int64(len(outs)-1)), jinja.NewList(ls)
	if out.HeadFrom, err = chainFrom(ch.HeadFrom, len(outs), num); err != nil {
		return nil, err
	}
	if len(out.HeadFrom) > 0 {
		facts["from"] = jinja.NewInt(int64(out.HeadFrom[0]))
	}
	if ch.Group != "" {
		g, err := num(ch.Group)
		if err != nil {
			return nil, err
		}
		out.ChainGroup = int32(g)
	}
	return shapes, require(ch.Require)
}

// chainFrom is the sources a chained block or the head reads beside the rows
// the one before it left: each an earlier block than at, or the chain's
// grouping bounds (jlm.ChainBounds).
func chainFrom(srcs []string, at int, num func(string) (float64, error)) ([]int32, error) {
	var from []int32
	for _, src := range srcs {
		x, err := num(src)
		if err != nil {
			return nil, err
		}
		if int(x) != jlm.ChainBounds && (x < 0 || int(x) >= at) {
			return nil, fmt.Errorf("convert: a chained block reads block %d of the %d before it", int(x), at)
		}
		from = append(from, int32(x))
	}
	return from, nil
}

// krOf is a tensor's k and rows as a reader counts them: its first
// dimension, and the product of the rest.
func krOf(t *jlm.Tensor) jinja.Value {
	rows := uint64(1)
	for d := 1; d < int(t.NDim); d++ {
		rows *= t.Dims[d]
	}
	return jinja.NewList([]jinja.Value{jinja.NewInt(int64(t.Dims[0])), jinja.NewInt(int64(rows))})
}

// vecFact is the values of the vector of role args[0] stored at block b.
func vecFact(s *jlm.Source, b int32, args []jinja.Value) (jinja.Value, error) {
	if len(args) != 1 || !args[0].IsString() {
		return jinja.Undefined(), fmt.Errorf("vec reads one role")
	}
	r, ok := rolesByName()[args[0].AsString()]
	if !ok {
		return jinja.Undefined(), fmt.Errorf("vec: %q is no role", args[0].AsString())
	}
	for i := range s.Tensors {
		if t := &s.Tensors[i]; t.Block == b && t.Role == r {
			x, err := vecOf(t)
			if err != nil {
				return jinja.Undefined(), err
			}
			out := make([]jinja.Value, len(x))
			for k, v := range x {
				out[k] = jinja.NewFloat(float64(v))
			}
			return jinja.NewList(out), nil
		}
	}
	return jinja.Undefined(), fmt.Errorf("vec: block %d has no %s", b, args[0].AsString())
}

// chainBlockFacts is block b's tensors as a chain's expressions read them (blk:
// has, kr, vec), and which roles it holds.
func chainBlockFacts(s *jlm.Source, b int32) (jinja.Value, map[string]bool) {
	has, kr := jinja.NewDict(), jinja.NewDict()
	held := map[string]bool{}
	for i := range s.Tensors {
		if t := &s.Tensors[i]; t.Block == b && t.Owner == jlm.OwnerOther {
			n := t.Role.String()
			has.AsDict().Set(n, jinja.NewBool(true))
			kr.AsDict().Set(n, krOf(t))
			held[n] = true
		}
	}
	vec := jinja.NewCallable("vec", func(args []jinja.Value, _ map[string]jinja.Value) (jinja.Value, error) {
		return vecFact(s, b, args)
	})
	d := jinja.NewDict()
	d.AsDict().Set("has", has)
	d.AsDict().Set("kr", kr)
	d.AsDict().Set("vec", vec)
	return d, held
}

// filterNames is the resample filters a statement names (filter.<name>).
func filterNames() map[string]jlm.Filter {
	return map[string]jlm.Filter{"two_tap": jlm.FilterTwoTap, "pil_bilinear": jlm.FilterPILBilinear,
		"pil_bicubic": jlm.FilterPILBicubic, "pil_lanczos": jlm.FilterPILLanczos, "vips_lanczos3": jlm.FilterVipsLanczos3}
}

// precisionNames is the resample arithmetics a statement names (prec.<name>).
func precisionNames() map[string]jlm.Precision {
	return map[string]jlm.Precision{"float": jlm.PrecFloat, "pil": jlm.PrecPIL, "torch": jlm.PrecTorch, "vips": jlm.PrecVips}
}

// towerShapeOf is sh's numbers over the statement's facts, with the window a
// block attends over in merged rows read off the block's own window.
func towerShapeOf(sh *mjRowShape, window int, num func(string) (float64, error),
	value func(string) (jinja.Value, error)) (*jlm.TowerShape, error) {
	out := jlm.TowerShape{Merge: 1}
	for _, f := range []struct {
		src string
		to  *int32
	}{{sh.Patch, &out.Patch}, {sh.Lead, &out.Lead}, {sh.Tail, &out.Tail}, {sh.Merge, &out.Merge},
		{sh.Marks, &out.Marks}, {sh.Line, &out.Line}, {sh.Frame, &out.Frame}, {sh.Trim, &out.Trim},
		{sh.Ends, &out.Ends}} {
		if f.src == "" {
			continue
		}
		x, err := num(f.src)
		if err != nil {
			return nil, fmt.Errorf("the picture's rows: %w", err)
		}
		*f.to = int32(x)
	}
	if sh.RowsAttend != "" {
		x, err := value(sh.RowsAttend)
		if err != nil {
			return nil, fmt.Errorf("the picture's rows: %w", err)
		}
		out.RowsAttend = x.IsTruthy()
	}
	if out.Patch < 1 || out.Merge < 1 {
		return nil, fmt.Errorf("the picture's rows are cut from %d patches and merged %d a side", out.Patch, out.Merge)
	}
	out.Window = int32(window) / out.Merge
	return &out, nil
}
