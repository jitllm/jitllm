// Package device is the contract between the engine and its devices: what both sides must name as the same type.
package device

import (
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"math"
)

// RowsPart is a graph over rows apart from any block's residual -- a
// vision tower's entry over the picture, its projector over its last
// block's rows, a prediction block's entry over its tokens and the trunk's
// hidden rows -- formed for Rows rows, and the tensors it binds by role:
// matrices in Weights, vectors in Vectors.
type RowsPart struct {
	Graph   *graph.Graph
	Rows    int
	Weights map[jlm.Role]jlm.Weight
	Vectors map[jlm.Role][]float32
	// File is the file the weights are entries of, which a device reads
	// them from into frames of its own; nil where they are no file's.
	File *jlm.File
	// Part is what the device counts a call as (Steps): PartRows where it
	// is zero.
	Part Part
}

// Kind is the part a call of p is counted as.
func (p *RowsPart) Kind() Part {
	if p.Part == 0 {
		return PartRows
	}
	return p.Part
}

// LayerWeights is one block's tensors, by the role the file stores each
// under: what the block's graph binds is read from here by role, and a
// device that does not hold a tensor the graph binds declines the block.
type LayerWeights struct {
	// Vectors is every vector the block holds, by role (jlm.Role.Expanded),
	// as the file holds it.
	Vectors []jlm.RoleVector
	// Mats is every matrix the block holds, by role. A routed bank
	// (jlm.ExpertBank) is every expert's sheet in one Weight, Rows counting
	// them all; the device does its own indexing.
	Mats []jlm.RoleWeight

	// Bind points w at fr, the frames of the device offered the block -- its
	// own, in its own memory -- claimed and unread: shapes and lengths are
	// right, bytes are not until Ensure. A device calls it before it decides
	// whether to take the block. nil means w is bound already.
	Bind func(w *LayerWeights, fr *jlm.Frames) error
	// Ensure makes the weight bytes valid in fr, the device's frames, and is
	// called by a tier once the block is admitted and before anything is
	// read. nil means they already are.
	//
	// Admission reads only shapes and len(Data), so nothing is read until the
	// tier has said yes. Ensure also refreshes w in place: a tier that
	// uploads a block more than once must call it again, because its frames
	// may have moved the pages the earlier slices pointed at. After it
	// returns, every Weight in w is valid to read now.
	Ensure func(w *LayerWeights, fr *jlm.Frames) error
	// EnsureExperts is Ensure for a caller that already knows which experts it
	// needs: the block's own weights in full, and of each routed bank only the
	// listed sheets. nil means the caller must use Ensure and take the whole
	// bank. sel is the selection in the order the kernels will index it, and
	// the callee must not retain it.
	EnsureExperts func(w *LayerWeights, sel []uint32, fr *jlm.Frames) error
	// PrefetchExperts makes sel's sheets readable and does nothing else: it
	// does not re-point w or bind spans, so it is safe to call from another
	// goroutine while the caller uploads sheets it already has (EnsureExperts
	// writes through w and is not). nil means the caller must not overlap.
	PrefetchExperts func(sel []uint32, fr *jlm.Frames) error
	// SpeculateExperts hands the host's read service a guess: sel's sheets
	// are read ahead in the background, never waited for, and replace any
	// earlier guess not yet started. A nil sel abandons the unstarted ones.
	// A demanded read (PrefetchExperts, EnsureExperts) of a guessed sheet
	// joins the guess's read and one that is not under way takes over its
	// place, so a wrong guess never delays the experts a token needs. nil
	// means the host does not speculate.
	SpeculateExperts func(sel []uint32, fr *jlm.Frames)
	// ExpertUses is the session's selection counts for this block's experts,
	// one a expert (engine.Hotness): the host's routing adds to it, a device
	// routing the block adds its own selections, and a device's expert cache
	// keeps what it counts most. nil where nothing is counted.
	ExpertUses []uint32
}

// ExpertUseHalf is how many tokens a selection count weighs at full before it
// is halved, the one window for every counter of ExpertUses: the session's
// (engine.Hotness) and a device's own when the session hands it none. It is a
// choice of this code, unmeasured: it bounds how stale the hot set an expert
// cache keeps by can get after the routing shifts.
const ExpertUseHalf = 256

// Vector is the block's vector under r (Vectors), nil for none.
func (w *LayerWeights) Vector(r jlm.Role) []float32 { return jlm.VectorOf(w.Vectors, r) }

// Mat is the block's matrix under r (Mats), zero for none.
func (w *LayerWeights) Mat(r jlm.Role) jlm.Weight {
	for _, x := range w.Mats {
		if x.Role == r {
			return x.W
		}
	}
	return jlm.Weight{}
}

// Head is the tail of a token: the output norm and the vocabulary projection.
// It runs in the same submission as the last block, so a token ends with one
// readback and the residual stream is never read back.
type Head struct {
	// Model is which model the head belongs to; see LayerPlan.Model.
	Model uint64
	// File is the file the head's weights are entries of, which a device
	// reads them from into frames of its own (as LayerPlan.File for a
	// block); nil where they are no file's.
	File *jlm.File
	// Graph is the head as ops from the model's front end, nil where it
	// states none: what a device serving the head forms.
	Graph *graph.Graph
	// HiddenGraph is Graph writing the norm's rows too, its second output
	// (graph.Head.Hidden): what a device serving the head forms, so a call
	// reading them back (Hidden) reads the rows the head normed.
	HiddenGraph *graph.Graph
	// Sample is the greedy token of the head's logits as ops from the front
	// end (graph.Sample), nil where it states none: what a device serving
	// the argmax forms.
	Sample *graph.Graph
	// SampleWalk is a top-k draw's token as ops from the front end
	// (graph.SampleWalk at SampleMaxK), nil where it states none: what a
	// device serving SampleK forms, once, whatever k, the cuts and the
	// repeat window.
	SampleWalk *graph.Graph
	// Draws is the graph a device draws a joint step's row of each form by
	// (RowDraws, DrawArgs.Form), nil for a form it leaves to the host:
	// Draws[DrawWalk] is SampleWalk, and a draw with no top-k and no cut or
	// top-p or min-p alone (DrawRow, DrawCut) the whole row's walk over its
	// SampleMaxK best (graph.SampleWalk's Whole). A device forms each once,
	// whatever the rows' words and windows.
	Draws [graph.DrawForms]*graph.Graph
	// PickGraph is the label pick over the logits (graph.Pick at PickMax),
	// and PickHead the head projecting the picked rows alone (graph.Head with
	// Pick): what a device serving Pick forms, once, whatever the labels.
	PickGraph, PickHead *graph.Graph
	// Embed is the step's input rows as ops from the front end, nil where
	// it states none: what a device forms to gather a step's or a prompt
	// chunk's rows (engine.EmbedDevice). GatherRow is the device's answer at
	// PrepHead: it is asked to gather the rows itself, so the caller
	// promises it the rows rather than filling them.
	Embed     *graph.Graph
	GatherRow bool
	// TokEmbd is the token embedding where the head is not it (Embeds
	// false), and PosEmbd a learned position table, zero where the model has
	// none: the tables Embed reads beside the head.
	TokEmbd, PosEmbd jlm.Weight
	// Streams are the tensors the input rows bind past the embedding and the
	// position table, for a model of several residual streams: the
	// expansion's and the per-layer inputs' (Graph unset).
	Streams *RowsPart
	// Mix is the tensors Graph binds past the head's own, by role: the mix
	// of a residual of several planes it reads first, nil for none.
	Mix *RowsPart
	// NoCPU says the caller did not list the CPU among the devices
	// (engine.WithCPU): a device that pages blocks takes the projection while
	// the slots a swap needs are left, rather than only when it costs none.
	NoCPU bool
	// Stream says the caller's placement streams the projection
	// (engine.Place.Stream on the head): a device that takes it pages it
	// through its slots as a streamed block's weights, in for the call that
	// reads it and a victim when a page-in wants the room. Where the input
	// rows read the projection on the device (Embeds, with Embed), its bytes
	// are held for them and it is placed as it is without.
	Stream bool
	// Vectors is every vector the head's graphs may bind, by role: the
	// model's, with the norm the instance projects through. A device serves
	// Graph whole, binding each vector it names, or refuses the call.
	Vectors []jlm.RoleVector
	W       jlm.Weight // the lm_head, which is token_embd when the model ties them
	// Plan is a block's at the model's own geometry (LayerPlan.HomeGeom):
	// what a device holding none of the model's blocks builds the scratch
	// the projection runs in from.
	Plan *LayerPlan
	// Logits is the destination, NVocab wide. Prefer ArgmaxOnly, which keeps
	// the logits on the device and reads back one token id.
	Logits []float32
	// Embeds says W is also the model's token embedding (a tied model), so a
	// tier holding the head can look prompt tokens up itself -- see
	// EmbedDevice.
	Embeds bool
	// ArgmaxOnly asks for the next greedy token alone. A tier that can serves
	// it on the device and sets Token, leaving Logits untouched; one that
	// cannot fills Logits as always and leaves Token as the caller set it (-1).
	// See engine.Instance.ForwardGreedy.
	ArgmaxOnly bool
	Token      int32
	// SampleK, when positive, asks for a top-k draw's token in place of the
	// logits: SampleWalk over the k best of the row after SamplePenalty, on
	// each token whose count in SampleWindow (a row over the vocabulary) is
	// above zero, at WalkArgs (k, 1/T, top-p +Inf where off, min-p 0 where
	// off, the caller's uniform, typical-p +Inf where off, XTC's threshold
	// +Inf where off, a word the draw does not read, and the dynamic
	// temperature's range, 0 where off, and exponent, then the cuts' 1/T,
	// DrawArgs.CutInvTemp's) -- exactly the CPU's
	// draw
	// (engine.Instance.Sample). Penalties that are off leave the row as it
	// is, whatever the window holds. A tier that serves it sets Token and Sampled and
	// leaves Logits untouched; one that cannot fills Logits as always. See
	// engine.Instance.ForwardSample.
	SampleK      int
	SampleWindow []float32
	// SampleLog, where set, logs SampleWindow's changes, so a tier holding
	// the window from the same log writes only the counts that changed.
	SampleLog     *WindowLog
	SamplePenalty graph.Penalties
	Sampled       bool
	WalkArgs      [11]float32
	// Pick, when non-empty, asks for the logits at these vocabulary ids alone
	// in place of the row: a decision readout's label ids. A tier that serves
	// it fills PickVals (as long as Pick at least), leaves Logits untouched
	// and sets Picked; one that cannot fills Logits as always. The values are
	// the head's at those ids, every op of Graph applied. See model.Decider.
	Pick     []int32
	PickVals []float32
	Picked   bool
	// Tokens is RowsDevice.LayersRows' output: each row's greedy token.
	Tokens []int32
	// RowLogits asks LayersRows to read every row's logits back as well, into
	// Logits, row-major and NVocab wide per row, for a caller that samples.
	// They are the per-row head's output, every stage of the head applied,
	// as for one sequence.
	//
	// On a Layers call of several rows (a prompt chunk) it asks for every
	// row's projection rather than the last row's alone: a speculative
	// verification needs the logits at each position it checks. A tier that
	// cannot refuses the call.
	RowLogits bool
	// Hidden, when non-nil, receives the head's input as well: the output
	// norm's result for each row the head projects (the last row of a folded
	// chunk, every row of a RowLogits call), NEmbd wide per row. It is what a
	// multi-token-prediction block reads of the trunk, and what it chains to
	// itself.
	Hidden []float32
	// LogitRows, when positive, says only the first LogitRows rows of a
	// LayersRows step want the head: their logits alone are read back (and
	// their tokens alone set), and a tier may project only them. A prompt chunk
	// riding in a decode step needs its last row's logits at most, and the
	// rest of its rows would otherwise each cost a vocabulary of readback.
	// Zero is every row.
	LogitRows int
	// RowDraws, on a LayersRows step of a tier that sets Tokens (RowTokens),
	// is each wanted row's draw, in the wanted rows' order: the tier draws
	// each row's token as SampleK draws one row's, its own K, penalties,
	// window and walk, sets Tokens and Sampled, and reads back the logits of
	// the first HostRows wanted rows alone. A tier that cannot sets Tokens
	// to the greedy tokens and reads back every wanted row's logits, as
	// RowLogits asks, with Sampled false.
	RowDraws []RowDraw
	HostRows int
}

// RowDraw is one wanted row's draw in a joint step (Head.RowDraws), its
// words those of a one-row draw (Head.SampleK, SamplePenalty, SampleWindow,
// SampleLog, WalkArgs). A K of 1 is the row's largest logit after its
// penalties; a host row's draw is that at no penalty, its token unread.
// Form is the draw's form (Head.Draws), its words K and Walk whatever it is.
// The rows of one form follow each other, in the forms' order, the walks
// last. A device that draws a row whose token may lie past the candidates
// it read (graph.SampleWalk's Whole) sets its token to the vocabulary's
// size and reads its logits back with the host's: the host draws it.
type RowDraw struct {
	K       int
	Penalty graph.Penalties
	Window  []float32
	Log     *WindowLog
	Walk    [11]float32
	Form    graph.DrawForm
}

// WantedRows is how many of a step's n rows want the head (LogitRows).
func (h *Head) WantedRows(n int) int {
	if h.LogitRows > 0 {
		return min(h.LogitRows, n)
	}
	return n
}

// Vector is the head's vector under r (Vectors), nil for none.
func (h *Head) Vector(r jlm.Role) []float32 { return jlm.VectorOf(h.Vectors, r) }

// MLA reports whether this block runs multi-head latent attention.
func (p *LayerPlan) MLA() bool { return p.KVLoraRank > 0 }

// RopeW is how many floats one row's rotary table holds: two a pair of its
// table (RopePairs), NRot for a table of the block's rotated pairs.
func (p *LayerPlan) RopeW() int {
	if p.RopePairs > 0 {
		return 2 * p.RopePairs
	}
	return p.NRot
}

// ResidW is one row's residual width in Layers' x: every residual stream.
func (p *LayerPlan) ResidW() int { return p.NEmbd * p.Streams() }

// Streams is how many residual streams Layers' x carries, stream-major: the
// streams the converter states, one elsewhere.
func (p *LayerPlan) Streams() int { return max(p.NStreams, 1) }

// KVRow is one position's width in the attention cache: the row the block's
// graph appends to its history (HistRow), else the latent plus the shared
// rotary key under MLA and NKVHead heads of HeadDim otherwise. Every cache
// allocation, stride and migration must go through it.
func (p *LayerPlan) KVRow() int {
	switch {
	case p.HistRow > 0:
		return p.HistRow
	case p.MLA():
		return p.KVLoraRank + p.NRot
	}
	return p.NKVHead * p.HeadDim
}

// HomeGeom reports a block at the model's own geometry: causal, attending
// at the model's heads and rotary, at its feed-forward width and with no
// key past its kv heads'. A device runs it in the scratch that holds the
// head.
func (p *LayerPlan) HomeGeom() bool {
	return !p.NonCausal && !(p.MixedGeom && p.OwnGeom) && !p.FFNWide && !p.KeyHead()
}

// KeyHead reports that the block's cached row carries more than its kv
// heads' keys (an indexer's key, a compressor's rows) after the attention's
// own.
func (p *LayerPlan) KeyHead() bool {
	return !p.MLA() && p.HistRow != 0 && p.HistRow != p.NKVHead*p.HeadDim
}

// Scale is the attention score multiplier this block runs.
func (p *LayerPlan) Scale() float64 {
	if p.AttnScale != 0 {
		return p.AttnScale
	}
	return 1 / math.Sqrt(float64(p.HeadDim))
}

// KVWindowSlack is how far behind its window a windowed layer's history is
// kept, in positions, on the host and on every device: a page wholly below
// the window start of the slowest row's position minus this is released.
// It is what a rewind may go back without losing its window -- a speculation
// round rewinds by its rejected rows, at most 2*specMaxDraft+2 -- and the
// host trusts history the device returns only from the window start of
// (its last position - 1 - KVWindowSlack), which this margin guarantees.
const KVWindowSlack = 64

// RowTable is a table of rows a block's gathers read (jlm.RowTable): the
// container's entry, its rows RowBytes apart.
type RowTable struct {
	Entry    *jlm.Entry
	RowBytes int
}

// RowTableRoles is the roles of tables ts, in their order.
func RowTableRoles(ts []RowTable) []jlm.Role {
	rs := make([]jlm.Role, len(ts))
	for i, t := range ts {
		rs[i] = t.Entry.Role
	}
	return rs
}

// BlockSpec is what a block is composed from, as the instance states it for
// whichever device takes the block: the graph its front end states (Source)
// and the one its forms are composed from (Graph), its weights' formats and
// the strides they are laid out at, its step's geometry (a history page's
// positions, the keys a row reads, the activation window, the sequences), a
// history holding values in its keys, the rotaries it turns by (each device
// states its own device to the composer), where its side input starts, the
// tables of rows its rows read (Tables, any number, each by its role),
// whether its history is kept at f32, whether it reads both ways inside a
// prompt's runs (Bidir: attends, or convolves centred), reads the windows
// its rows were handed (Windowed: its graph states them) or steps a
// recurrent state in order (Rec) -- or why it is
// not to be asked (Why), and where that is the statement broken, what broke
// it (Err). Run is the most rows a run of a block reading both ways holds,
// the instance's.
type BlockSpec struct {
	Why           Decline
	Err           error
	Source, Graph *graph.Graph
	// Cut, where set, is the width of the row Graph reads in place of the
	// residual: the second half of the block cut in two (graph.Cut), its
	// input the call's cut (CutDevice), its output the residual.
	Cut          int
	SideOff      int
	Formats      map[jlm.Role]jlm.Type
	Strides      map[jlm.Role]int
	Page, Keys   int
	ActWindow    int
	Seqs         int
	ValuesInKeys bool
	// Hists are the histories past its rows' the block reads, as the block
	// whose history it reads keeps them (graph.Graph.KeptHistories).
	Hists []graph.KeptHistory
	// Bound are the other blocks' histories the block reads past those
	// (graph.Graph.ReadsMore), each as its block keeps it: Hist 0 a block's
	// rows', laid out as the block's own, Width its row.
	Bound    []graph.KeptHistory
	Rotaries []graph.Rotary
	Tables   []RowTable
	F32      bool
	// KVRow, past 0, is the head width of a quantized history's rows (F32
	// is then true: no store narrows to halves): q8 rows, or KVBlock's
	// blocks where it is set.
	KVRow   int
	KVBlock graph.BlockFmt
	// KVBF16 is a bfloat16 history's: its pools hold bfloat16 halves.
	KVBF16          bool
	Bidir, Windowed bool
	Rec             bool
	Run             int
}

// LayerPlan is everything about a block that is not in its weights.
//
// Most flags below describe a graph feature that runs and produces fluent,
// wrong text when ignored, so a tier that cannot apply one must decline the
// block by name (see RULE 8a in AGENTS.md).
type LayerPlan struct {
	// Spec is the block's statement (BlockSpec), for a device that composes
	// it from that; nil where none was stated.
	Spec *BlockSpec
	// Graph is the block's graph of generic ops as the model's front end
	// built it from the container (engine/model/front.go), nil for a block
	// it states none of: what a device asks the composer to form when it
	// serves the block whole.
	Graph *graph.Graph
	// Cut, where set, is the width of a row of the block's crossing values:
	// Graph is the first half of the block cut in two (graph.Cut), the other
	// half another device's, and the half writes its rows to the call's cut
	// (CutDevice) rather than the residual.
	Cut int
	// PageExperts says the block's pages on the device are its base and its
	// routed experts' pages apart: the base held, the experts' pages taken
	// from the device's one page space as the router selects them. The
	// instance sets it from its page placement (pages by use rate, or a
	// placement that names the experts' place); false holds a mixture whole.
	PageExperts bool
	// Tables are the step's rotary tables as the front end states them (the
	// model's rotaries in order, graph.Attrs.Rotary; nil for none): what a
	// device serving the tables forms, writing a call's RopeTables.
	Tables []*graph.Graph
	// GridPlanes is a non-causal block's grid table's planes (Tables[0] a
	// graph.RopeTable over grid cells): the rotary's planes and each pair's
	// axis after them, 0 a cell's row. The table it states turns each row by
	// its cell (GridCellsDevice); nil for a block whose caller hands the
	// table.
	GridPlanes []float32
	// RopeMarks is the most rotary marks a sequence holds (graph.OpRopePos),
	// 0 where every row turns at its cache position.
	RopeMarks int
	// Rotaries is the model's rotaries, the tables a text block's rope ops
	// pick by what they state (composer.Request.Rotaries).
	Rotaries []graph.Rotary
	// KPad is the width the block's matrices that read the residual or the
	// attention's output were packed at, when NEmbd is not a whole number of
	// 32-element blocks (a tower 144 wide, packed at 160 with zero columns
	// past 144); their Weight.K is KPad, and the device quantizes those
	// activations as rows of KPad with zero tails (kernels.QuantizePadded),
	// as the host pads them. Zero everywhere else.
	KPad                                               int
	NEmbd, NHead, NKVHead, HeadDim, NRot, NFFN, MaxSeq int
	RMSEps, RopeBase                                   float64

	// Model is which model the block belongs to (ModelOwner): a device keys
	// its blocks by index, so it must not take a block of a second model
	// while the first's are there. File is the container its pages are read
	// from: a device pages the block into frames of its own (Bind, Ensure),
	// keeping between uses no more than FrameBudget bytes of it -- the
	// instance's page budget, 0 for unlimited. HostFrames is the host's
	// frames over File, the instance's: a device's frames copy a page the
	// host holds from them rather than read the file, and hand them an
	// expert page they read, so the host holds each expert page once
	// (jlm.Frames.SetSource); nil where the host pages nothing of the model.
	// With the CPU not listed it is the process page cache's view instead
	// (jlm.Frames.CacheView): the cache is the process's, not the CPU's, so a
	// card still takes the pages it holds and gives it the ones it reads,
	// and the instance's own view reads and retains nothing.
	Model       uint64
	File        *jlm.File
	FrameBudget uint64
	HostFrames  *jlm.Frames
	// Vocab is the output projection's rows. A device that reserves a ragged
	// step's per-row logits at placement sizes them from it, because the
	// head is offered after the blocks; 0 leaves them to the first step.
	Vocab int
	// RopeTabs is each of the model's rotary tables' folded constant planes
	// a device builds its own table from (Rope.TabPlanes), the model's i-th
	// rotary's at [i], so both tiers derive a table from the same constants:
	// as many as a call carries tables (RopeTables), an entry nil for a table
	// with no such planes. A tier may ignore them and upload the call's
	// finished tables instead.
	RopeTabs [][]float32
	// RopePairs is the pairs a row's rotary table holds where the model
	// states its table's pairs (RopeW), 0 for NRot/2: more than NRot/2 where
	// each element of a pair turns by an entry of its own (graph.RopeSplit).
	RopePairs int
	// SWAWindow is how many keys a sliding-window layer attends to, zero for
	// an architecture whose every layer sees its whole history; which blocks
	// slide each block's graph states (its attention's Window).
	SWAWindow int

	RopeNeox bool // rotate (i, i+nRot/2), not (2i, 2i+1)
	// MixedGeom says the model's blocks do not all attend at one geometry;
	// NKVHead, HeadDim and NRot are then THIS block's (planFor sets them per
	// block). OwnGeom says they, or the rotary table it reads, are not the
	// model's, and Rotary which of the model's rotary tables it turns by
	// (RopeTables, graph.Attrs.Rotary).
	// VFromK says the block has no v projection and v is k's (it binds no
	// RoleAttnV matrix).
	MixedGeom, OwnGeom bool
	Rotary             int
	VFromK             bool
	// SideW is a row's whole side input to the blocks, the input their
	// graphs read past the residual streams, each block its own slice of it
	// (zero for none).
	SideW int
	// HistRow is a position's row in the history the block reads: the key
	// row its graph appends (graph.OpKVAppend's In[0]), or its source's where
	// it reads another block's; 0 where it reads none.
	HistRow int
	// FFNWide says this block's NFFN is not the model's (its own geometry's),
	// which a tier that bakes the FFN width into its scratch keeps apart.
	FFNWide bool
	// NExpert is 0 for a dense block. NExpertUsed is the top-k; one expert's
	// hidden width is its bank's, which the block's graph binds.
	NExpert, NExpertUsed int
	// NFFNShExp is the shared expert's hidden width, 0 when the model has none.
	// It runs for every token beside the routed ones and its gate is a vector
	// rather than a router.
	NFFNShExp int
	// NonCausal says the block's rows attend over the key runs of the call
	// that carries them, not over a history: every row of the call by
	// default (a vision tower's picture), or the windowed runs on a Windowed
	// block. Its keys live one call deep -- written, read by the block's own
	// attention, dead before the next block -- so it keeps no history, and a
	// call is one whole run, never a chunk of one. A stated run's blocks
	// are this; their MLP and rotary are the text kit's fields (UngatedFFN,
	// NRot over Layers' cs).
	NonCausal bool
	// Windowed says a NonCausal block attends inside the windows the call
	// was handed (KeyRunDevice, RowWindowDevice) rather than over every row:
	// its attention states RowWindows.
	Windowed bool
	// HeadSet says a NonCausal block is a decision head's that attends and
	// norms otherwise than the encoder before it (d1-omni: LayerNorm and 16
	// key heads after an RMSNorm trunk of 8): a device runs it in a scratch
	// set of its own rather than declining it for the trunk's geometry.
	HeadSet bool
	// HeadTrunk says a NonCausal block is of the trunk a decision head reads
	// out (the blocks before Trunk of a call whose Head is stated): one call
	// runs the trunk and its head, so a device that resizes this block's
	// scratch set moves the head's set with it. Every other non-causal
	// call -- a plain encoder's, a stated run's -- sizes its sets alone.
	HeadTrunk bool
	// Run is the first block of the stated run a NonCausal block is
	// one of, and 0 for a block of the model's own block space. Each stated
	// a run's blocks are one call, whose rows the run's entry gives and
	// whose residual and heads are its own, so a device sizes a scratch set
	// per run rather than one for two calls that size independently
	// (d1-omni's encoder beside its vision tower, its audio beside both).
	Run int32
	// KVLoraRank enables multi-head latent attention; 0 is every other
	// architecture, and a tier without MLA declines on this field alone.
	//
	// The cache holds one row per position for the whole layer,
	// [latent (KVLoraRank) | rotary key (NRot)], shared by every head; KVRow is
	// that width. The value is the row's leading KVLoraRank floats, so a tier
	// must not store K and V apart.
	//
	KVLoraRank int
	// AttnScale is the score multiplier, and 0 means the ordinary
	// 1/sqrt(HeadDim). It is carried because YaRN's magnitude correction reaches
	// the score (DeepSeek), and because MLA takes its scores over the
	// KVRow-wide absorbed query, where 1/sqrt(KVRow) is not the model's scale.
	AttnScale float64
	// UngatedFFN is up, its bias BUp, the activation alone, down and BDown --
	// Gate is empty.
	UngatedFFN bool
	// NStreams is how many residual streams the block's x carries,
	// stream-major, the model's (0 or 1 for one).
	NStreams int
	// Recurrent describes a linear-attention block, and it is non-zero only for
	// one. It is offered to the device like any other block so the decision
	// stays on the device's side of the seam.
	Recurrent RecurrentPlan
	// NoFFN is a block that is its mixer alone (plain Mamba-2, a Nemotron-H
	// mixer layer): it ends at the first residual add, and its FFN weights,
	// norm and kernels are absent.
	NoFFN bool
}

// RecurrentPlan is the sizes of a recurrent block's state, which a device
// keeps a slot of per sequence. Every field is zero for a block that keeps
// none. A block is recurrent when Conv is set; whether it attends beside its
// recurrence is its graph's (an op appending to a history).
type RecurrentPlan struct {
	StateLen  int // the recurrence's state and any tail its graph states, floats per sequence, CONSTANT in context
	ConvState int // the convolution's window, floats per sequence
}

// Keeps reports whether the block keeps a recurrent state.
func (r RecurrentPlan) Keeps() bool { return r.StateLen > 0 || r.ConvState > 0 }

// BlockPlacer is a device's side of a placement: it takes a block it is
// offered and lets a run of them go.
type BlockPlacer interface {
	PrepLayer(li int, p *LayerPlan, w *LayerWeights) bool
	ReleaseLayers(lo, hi int)
}

type Layer interface {
	// PrepLayer uploads block li's weights and scratch. It returns false if the
	// block will not fit, or a quant type has no kernel, in which case that
	// block and every later one runs on the CPU.
	PrepLayer(li int, p *LayerPlan, w *LayerWeights) bool

	// Layers runs blocks [lo, hi) for n consecutive positions starting at pos,
	// reading and writing n rows of the residual stream in x. n > 1 is the
	// prefill chunk; a device that cannot take it must return false and let
	// the host run the chunk. cs is the cos/sin table for those positions,
	// interleaved, NRot entries per position. The whole range is one
	// submission: x crosses the bus once each way.
	//
	// head, when non-nil, continues that same submission with the output norm
	// and the vocabulary projection, and fills head.Logits instead of reading x
	// back. It is only offered when the device took every block, since anything
	// left on the CPU needs the residual stream read back anyway.
	// cs holds every rotary table the model states (RopeTables): a block
	// turns by its own (LayerPlan.Rotary), and a tier handed no table for a
	// block it runs declines rather than substitute another.
	Layers(lo, hi, pos, n int, x []float32, cs graph.RopeTables, head *Head) bool

	// PrewarmLayer packs block li's weights off the main loop, so that a later
	// PrepLayer only has to upload them. It must not touch the device and must
	// be safe to call from another goroutine while Layers is running, since
	// packing is most of preparing a block and is the only part that can
	// overlap a token.
	//
	// False means it did not stage anything: already resident, already staged,
	// or over the staging budget. None of those is an error; the work simply
	// happens on the main loop as before.
	PrewarmLayer(li int, p *LayerPlan, w *LayerWeights) bool

	// MigrateKV moves block li's attention history between host and device, so
	// that a block which changes sides keeps its keys and values. Without it a
	// migrated block attends over the cache it arrived at, which is fluent and
	// wrong rather than an error. pos is how many positions are live; k and v
	// are the host arrays, [pos*kvDim + i] float32. A batch's rows travel in
	// RowsDevice's layout, row r at positions r*maxSeq.., so pos is then the
	// end of the last row with history.
	MigrateKV(li int, k, v []float32, pos int, toDevice bool) bool

	// MigrateRec is MigrateKV for a linear-attention block's recurrent summary,
	// which lives in the device's buffers while the block runs there. The host
	// copy is what -kv-cache seals and what a seam shrink restores.
	//
	// toDevice=false reads the state the device is currently reading (recPair
	// keeps two halves and flips per submission), so the answer is the summary
	// as of the last completed token.
	//
	// A batch passes every row's state back to back (len(conv) a multiple of
	// one row's), which is also the device's per-row layout; toDevice grows
	// the device's rows to match.
	MigrateRec(li int, conv, state []float32, toDevice bool) bool

	// ReserveKV makes the device able to hold pos positions of history before
	// any of it is written, and reports whether it can. A restored prompt
	// prefix arrives before any submission has grown the cache. It is separate
	// from MigrateKV because growth drops the captured graph and rebuilds the
	// scratch, which the device cannot do from inside a call that already
	// holds its lock: ask first, then move.
	ReserveKV(pos int) bool

	// ReleaseLayers lets blocks [lo, hi) go and frees whatever they held on
	// the device; where they run next is the caller's placement.
	ReleaseLayers(lo, hi int)

	// PrepHead uploads the output norm and the vocabulary projection. False
	// means Layers must be called with a nil head.
	PrepHead(h *Head) bool

	// Reserve sizes the per-call scratch buffers once, for the largest matvec
	// the model contains, so that nothing grows on the serving path. The model
	// knows every shape from the header; the device sees one matvec at a time.
	//
	// Optional: a caller that never calls it still works, and so does a shape
	// past what was reserved.
	Reserve(maxRows, maxK int) bool
}

// KeyRun is a run of rows [Lo, Hi) that attend to each other in both
// directions. Every mask this engine runs is, per row, an interval of keys:
// causal is [0, p+1); a row inside a full run of a causal prompt (a Gemma 3
// image's tokens) sees keys up to the run's end, everything before the run
// staying causal and a sliding window still bounding the past from the row's
// own position; a row of a NonCausal call sees its whole call, or on a
// Windowed block its window's run.
type KeyRun struct{ Lo, Hi int }

// HistoryKey names block li's history h on a device: history 0 is its
// rows', HistoryKey(li, 0) == li, and a history past them is held where the
// block runs. HistoryBlock is the block a key is of, HistoryIndex its
// history. Above both is the type the history is held as (HistoryTyped): the
// engine names a history untyped, and the device holding it adds the type
// its session holds it as, so one block keeps a history of each type.
const (
	HistoryShift     = 24
	HistoryTypeShift = 32
)

func HistoryKey(li, h int) int { return li | h<<HistoryShift }

func HistoryBlock(key int) int { return key & (1<<HistoryShift - 1) }

func HistoryIndex(key int) int { return key >> HistoryShift & (1<<(HistoryTypeShift-HistoryShift) - 1) }

func HistoryTyped(key, t int) int { return key&(1<<HistoryTypeShift-1) | t<<HistoryTypeShift }

func HistoryType(key int) int { return key >> HistoryTypeShift }

type Named interface {
	PrepLayerOn(name string, li int, p *LayerPlan, w *LayerWeights) (bool, error)
	PrepHeadOn(name string, h *Head) (bool, error)
	// ReleaseHead gives back the projection PrepHead or PrepHeadOn placed: the
	// device frees it where no other session runs it.
	ReleaseHead()
	// DeviceOf is the name of the device holding block li, and whether one does.
	DeviceOf(li int) (string, bool)
	HeadDeviceName() (string, bool)
	// Pin keeps block li on its device through seam moves, budget shrinks
	// and eviction; it reports false when no device holds the block.
	Pin(li int, on bool) bool
	// Stream marks block li's weights as streaming through a device's slots
	// rather than staying resident, before it is offered; false when no
	// device is attached.
	Stream(li int, on bool) bool
	// StreamOn is Stream on the named device alone, for a block offered to
	// it by name (PrepLayerOn); an error when no such device is attached.
	StreamOn(name string, li int, on bool) error
}

// ModelOwner is a device that keeps what a model placed on it for the
// instances holding it: HoldModel counts one instance of model holding the
// device, ReleaseModel that instance's release, and the last release gives
// back everything model placed -- every block, every session's history on
// them, the head, what the device built for it -- so the device may take
// another, never while an instance still runs it. A release with no hold
// left gives it back too.
type ModelOwner interface {
	HoldModel(model uint64)
	ReleaseModel(model uint64)
}

// LayerRunner runs a range of blocks (Layer.Layers): what a step asks
// of every device its blocks are placed on.
type LayerRunner interface {
	Layers(lo, hi, pos, n int, x []float32, cs graph.RopeTables, head *Head) bool
}

// SplitOut is a card's split of a streamed mixture block's step where its
// pages are: the selected experts its page space holds run there, the rest
// on the host (graph.SplitRouted), whose sum the card adds to its own
// before the rest of the block reads it (graph.SplitAdd), each row its own.
// The engine makes the buffers and the card grows them to its step's rows:
// the card fills Rows, Sel, Picks, Row and Ran and asks Rest for Sum, each
// row's run of each end to end. Sel is the card's selection, Picks the
// experts the host runs in its place, a pick the card runs given one the
// host runs; Row is what the experts read, then the host's mask over the
// picks (1 where the host runs the pick). Ran says which rows the host
// runs: a row whose every pick the space holds is the card's alone, its Sum
// not written. Hits and Misses count the experts each side runs of the
// step.
type SplitOut struct {
	Rows         int
	Sel, Picks   []uint32
	Row, Sum     []float32
	Ran          []bool
	Hits, Misses int
	Rest         SplitOther
}

// SplitOther runs on another device the experts a card left to it of
// block li's split step, writing each row's sum to out.Sum. agreed is
// false where that device's own selection of a row differs from the
// card's: the card then runs the step whole and reads no sum.
type SplitOther interface {
	SplitRest(li int, out *SplitOut) (agreed bool, err error)
}

// Split is a card that splits a streamed mixture block's step by
// where its pages are: SetSplit hands it what a split fills, nil
// for no split.
type Split interface {
	SetSplit(out *SplitOut)
}

// Session is the device view one engine.Instance holds (gpu.GPU.Attach): the
// session's own history on the device, apart from the model's weights.
type Session interface {
	// Detach gives back everything the session holds on every device.
	Detach()
	// HeldBytes is what the session holds on every device now: its KV caches
	// and recurrent states. The weights are the model's and not counted.
	HeldBytes() uint64
}

// RecRows is a RowsDevice whose linear blocks keep a recurrent state per
// row. ResetRecRows zeroes those rows' state for a new occupant.
type RecRows interface {
	ResetRecRows(rows []int) bool
}

// CPU is the CPU's device name: a block an instance runs on the CPU is at CPU as
// one a card runs is at that card's name.
const CPU = "cpu"
