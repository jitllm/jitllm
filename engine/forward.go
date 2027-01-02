package engine

import (
	"bytes"
	"cmp"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"sort"
	"sync"
	"sync/atomic"
	"time"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"
)

// Per-op timing, armed by WithProfile: each model keeps its own counters.
type opID int

const (
	opMatVec opID = iota
	opRMSNorm
	opRoPE
	opAttn
	opAct // SiLU / GELU elementwise
	opResid
	// opRouter is the mixture-of-experts gate, split out of opMatVec so its
	// cost is visible on its own; opExperts the mixture's expert matvecs.
	opRouter
	opExperts
	// opOther is every composed kernel no other counter names.
	opOther
	nOps
)

func opNames() []string {
	return []string{"matvec", "rmsnorm", "rope", "attention", "activation", "residual", "router", "experts", "other"}
}

// opOf is the counter a composed kernel computing a graph op of kind k adds
// its time to.
func opOf(k graph.OpKind) opID {
	switch k {
	case graph.OpMatVec:
		return opMatVec
	case graph.OpExpertMatVec:
		return opExperts
	case graph.OpNorm, graph.OpHeadNorm, graph.OpLayerNorm:
		return opRMSNorm
	case graph.OpRope, graph.OpRopeTable, graph.OpRopePos:
		return opRoPE
	case graph.OpAttend, graph.OpKVAppend, graph.OpRowsAttend, graph.OpHistoryRows, graph.OpHeadDots:
		return opAttn
	case graph.OpExpr, graph.OpMap, graph.OpClamp, graph.OpScale:
		return opAct
	case graph.OpAdd:
		return opResid
	case graph.OpTopK, graph.OpRank, graph.OpTake, graph.OpPut, graph.OpSelect:
		return opRouter
	}
	return opOther
}

func (s *Instance) tick() int64 {
	if !s.prof {
		return 0
	}
	return time.Now().UnixNano()
}

func (s *Instance) tock(op opID, t0 int64) {
	if s.prof {
		s.eng.opNanos[op].Add(time.Now().UnixNano() - t0)
	}
}

// OpProfile returns the model's per-op nanoseconds and their names, largest first is the
// caller's problem.
//
// The CPU device's composed kernels count their own time under WithProfile;
// each adds to the counter of the graph op it computes (opOf).
func (s *Instance) OpProfile() ([]string, []int64) {
	out := make([]int64, nOps)
	for i := range out {
		out[i] = s.eng.opNanos[i].Load()
	}
	if x, ok := s.eng.dev.(*cpudev.Execs); ok && s.prof {
		ns := map[graph.OpKind]int64{}
		x.CPU().OpNanos(s.m.Id, ns)
		for k, n := range ns {
			out[opOf(k)] += n
		}
	}
	return opNames(), out
}

// ResetProfile zeroes the model's per-op counters.
//
// The counters accumulate across both phases, and a long prompt's prefill
// swamps decode; reset between the two and each phase answers for itself.
func (s *Instance) ResetProfile() {
	for i := range s.eng.opNanos {
		s.eng.opNanos[i].Store(0)
	}
	if x, ok := s.eng.dev.(*cpudev.Execs); ok && s.prof {
		x.CPU().ResetProfile(s.m.Id)
	}
}

// Instance is one generation session: the KV cache plus the scratch buffers the
// forward pass reuses. One Instance is one conversation; it is not safe to share.
// callFrame is a call's geometry and working state: the blocks it runs and
// the configuration they run at, the rows' buffers, rotary tables and
// inputs, and the call's rows and positions. Everything an instance places,
// pages, binds and accounts is the instance's own, never a frame's.
type callFrame struct {
	// c is the model's configuration as the instance runs it (m.Cfg, or a
	// draft's); a block of another geometry runs at its own (geoC).
	c *model.Config
	// parts is each geometry's input rows' and rotary tables' parts on the
	// CPU device (geoParts, by callOf), geo the geometry of the blocks the
	// forward runs now: 0, the instance's own, but over an input's rows.
	parts []geoParts
	geo   int
	// tabDesc is a call's rows as the caller describes them to the tables.
	tabDesc []uint32
	// inScr is the caller's side of a call's input rows.
	inScr inputScratch
	// lo and hi are the blocks this instance runs, [lo, hi): the trunk, [0,
	// NLayer), for every session a caller makes, and a multi-token-prediction
	// block for the draft instance speculation drives (newDraftState). Block
	// indices stay the model's -- the KV cache, the device's placement and the
	// pager all address block li as li -- so a draft instance and its trunk share
	// one device without colliding.
	lo, hi int
	x, h   []float32 // residual stream and two same-width scratch vectors
	q      []float32 // n_head * head_dim
	// attStride is a row of scores' stride over the context: maxSeq rounded
	// up to a vector.
	attStride int
	maxSeq    int
	reqSeq    int // what the caller asked for; > maxSeq when the model is shorter
	// ple is this token's side inputs (Config.SideWidth) and bple a batched
	// chunk's, one row each (plerun.go).
	ple, bple []float32
	// sideIn says the call's input rows write each row's side inputs
	// (readSide).
	sideIn bool
	// xa is the one-row residual's streams (x is its stream 0), on a model of
	// several (the container's Streams).
	xa []float32
	// rowsFresh and rowSlots say a step's rows' rotary tables are made for
	// this step, and each row's slot (rowTables); promptSeq and promptPos
	// are a prompt chunk's rows' sequences and positions (chunkRows).
	rowsFresh            bool
	rowSlots             []int
	promptSeq, promptPos []int
	// oneFresh and onePos say the decode row's rotary tables are made for
	// this token, at onePos.
	oneFresh bool
	onePos   [1]int
	// Batched prefill scratch, allocated on first use and sized by
	// PrefillChunk rather than by the sequence length.
	bx []float32
	// phaseX is a row chunk's rows a phase-1 call reads (layersPhased).
	phaseX []float32
	// cs is each rotary table's row for the current position (the model's
	// rotaries in order, nn.RopeTables), filled once per token and read by
	// every head and by the device blocks.
	cs nn.RopeTables
	// residMax and tabMax are a row's floats of the residual and of each
	// rotary table at the widest of the geometries the forward runs, which
	// a chunk's buffers are sized to (growRows).
	residMax int
	tabMax   [nn.MaxRopeTables]int
	// rowsHeld is a whole run whose rows every device set already holds
	// (reserveRows).
	rowsHeld bool
	// ops is the scratch of the ops an input span runs in a prefill
	// (inputOps).
	ops inputOps
	// bcs is cs for a whole prefill chunk: each table's rows, which is what
	// the device's batched RoPE reads.
	bcs nn.RopeTables
	// emb is set for the length of one Embedder.Embed on a decoder embedding
	// model: prefill then pools the final residual instead of projecting it
	// onto the vocabulary. nil for every generation session.
	emb *embedMode
	// bidir is set for the length of one PrefillMixed whose spans carry a
	// bidirectional run (a Gemma 3 image): the positions whose rows see each
	// other in both directions. nil in every other call.
	bidir []nn.KeyRun
	// kvl is where the call's history puts things; see kvLayout. It is the
	// global layers' layout; kvlAt is any layer's.
	kvl kvLayout
}

type Instance struct {
	*Session
	// callFrame is the geometry and working state of the call the instance
	// runs: one per instance, its own for the instance's life.
	*callFrame
	// own is the session the instance was made with, which its Close
	// closes; Session is the one its calls run for (use).
	own *Session
	// opt is the instance's knobs, and eng what the engine holds beside it
	// for its model's instances (engineState).
	opt modelOpts
	eng *engineState
	// root is that NewInstance made the instance, which closes the CPU
	// device it opened (engineState.ownCPU); the instances it makes itself
	// share it.
	root bool
	// draft is the draft session over the prediction block the instance's
	// speculations share (specDraft), made for the device draftOn.
	draft   *Instance
	draftOn nn.LayerDevice
	// beside says the instance is a draft placed inside its trunk's
	// placement (placeDraft): the trunk prewarms the history's pool and
	// sizes the expert pages once both are placed.
	beside bool
	// histOf is each block's history block, as its graph reads it
	// (historySources), histMore the other blocks' histories it reads past
	// that block's, kvGroup the group of blocks whose histories are read
	// together (historyGroups), and winOf its window (attendWindows).
	histOf   []int
	histMore [][]graph.HistoryRead
	kvGroup  []int
	winOf    []blockWindow
	// readsAcross says a block reads another block's history, crossReads
	// each block's reads of others' (crossReadsOf), and crossK and crossV the
	// rows a copy of such a history crosses through (histcross.go).
	// crossStale is the gate's violation: the CPU device's copies take no
	// rows once made.
	readsAcross    bool
	crossReads     [][]graph.HistoryRead
	crossK, crossV []float32
	crossStale     bool
	// passApart is TestAPictureIsItsSessionsPrefill's violation: a pass
	// over an input's rows runs in a session of its own, as a call did; and
	// joinPasses TestTwoPicturesAreTwoKeyRuns': a prompt's passes over its
	// inputs' rows run as one key run, each over every pass's rows before
	// it.
	passApart, joinPasses bool
	// spare is a closed session's transient k and v of each input, kept for
	// the next session's first pass to take (keepTransient); spareMu guards
	// it apart from mu, which a session's Close waits on, and shut says the
	// instance closed and keeps none. keepNone and keepHeld are
	// TestASessionTakesAClosedOnesPictureKV's violations: a closing session
	// gives them back, or leaves them holding their pages' memory.
	spareMu                  sync.Mutex
	spare                    []*kvCache
	shut, keepNone, keepHeld bool
	// mu is held by a call running on the instance: sessions leasing it run
	// one call at a time, or together as one step's rows (StepRuns).
	mu sync.Mutex
	// fnDevAt, fnRecAt and fnEndsAt are s's methods a session's cache asks
	// through, made once so binding a session (use) allocates nothing.
	fnDevAt  func(key int) nn.KVShareDevice
	fnCopyAt func(key int) nn.KVShareDevice
	fnConvAt func(f nn.KVFmt) nn.KVConvDevice
	fnRecAt  func(pos int) bool
	fnEndsAt func(c int) [kvEndSeats]uint8
	// homeStore is the store the instance's sessions last shared
	// (ShareKV): the pages a card names for it go there as the card gives
	// them up (releaseHome).
	homeStore *SharedStore
	// readout is the device reading an embedding model's pooled row, nil on a
	// model with no readout.
	readout nn.PoolDevice
	// inputErrs is why the instance cannot run each of its model's inputs,
	// indexed like Model.Runs, nil for one it runs; none on an instance that
	// runs no inputs (inputCount). rowsRunner runs its parts over rows on the
	// CPU device (nn.RowsParts), and encSpans is a prompt's spans with its
	// inputs' rows in place (spanRows).
	inputErrs []error
	// geoms is the geometry of the blocks each input's rows cross, made at the first ask
	// (geomOf).
	geoms      []blockGeom
	rowsRunner nn.RowsParts
	encSpans   []model.Span
	// rowParts is each of the instance's parts over rows as a card runs it
	// (rowsCard), planned with its other parts the first time they are
	// placed (placeParts).
	rowParts []rowsCard
	// bidirAll makes a mixed prompt's every row one bidirectional run
	// (bidirRuns): a non-causal decoder's prompt with pictures in it.
	bidirAll bool
	// spanKeys is the ids spanKey names a mixed prompt's rows with, one
	// prompt's at a time: every taker copies them (kvCache.note, restoreKey).
	spanKeys []int32
	m        *model.Model
	// pending is the move between devices PrepareMove started and no Commit
	// or Cancel has ended (moveblocks.go).
	pending *PendingMove
	// SampledOnDevice counts the tokens drawn on the device, whose token
	// came home in place of the logits.
	SampledOnDevice int64
	// SampledBack counts the rows a joint step's device was asked to draw and
	// handed back with their logits (nn.RowDraw), drawn on the host.
	SampledBack int64
	// outNorm and outW are the head this instance projects through: the model's
	// output norm and projection for a trunk, a prediction block's own head
	// norm (and the trunk's projection, or the block's own copy) for a draft.
	// outW points at the tensor rather than copying it: a block's own head
	// is paged, and a page-in rebinds the model's copy.
	outNorm []float32
	outW    *model.Tensor
	// ws is where this instance's forms read their weights, lease what a
	// block's call pages in during it.
	ws    weightSource
	lease blockLease
	// kvConv is the device converting a binary16 or q8 history's rows, nil
	// for a history of floats; kvConvs every format's, by nn.KVFmt, the ones
	// a session in another format is carried through (recode).
	kvConv  nn.KVConvDevice
	kvConvs [nn.KVFormats]nn.KVConvDevice
	// heads is the device running the head and the samplers; post is the
	// distribution a draw drew from, as SampledProbs reads it.
	heads nn.HeadDevice
	post  specDist
	// ad is adaptive-p's rows: the chain's distribution, a top-k draw's
	// candidates, the transformed logits and their softmax.
	ad adaptiveRows
	st stagedRows
	// dry is DRY's rows and the sequence breakers it read off the vocabulary.
	dry dryState
	// entry is the device writing a prediction block's entry rows, nil on an
	// instance that starts at no prediction block.
	entry nn.EntryDevice
	// entryDev is the device the prediction block's entry is formed on
	// beside the block (entrycard.go), entryRows that part and entryToks a
	// call's tokens.
	entryDev  nn.RowsRunner
	entryRows *nn.RowsPart
	entryToks []uint32
	// entryIn is the one input slice RunRows is handed, held because the
	// call is variadic and reaches the device through an interface: the
	// compiler cannot prove the ... storage stays on the stack there, so
	// building it at the call site is a heap allocation a warm entry row
	// (the fifth principle, TestDecodeDoesNotAllocate).
	entryIn [][]float32
	// layers is this instance's own copy of the blocks it holds, block
	// heldLo+i at i (layer): the spans its page-ins bind and the views cut
	// from them, so no other instance's page-in moves them. bind serialises
	// binding them: a move's staging binds beside the instance's own call.
	// The blocks an instance holds are what it pages, binds and moves; the
	// blocks a call runs, [lo, hi), are among them.
	layers []model.Layer
	heldLo int
	bind   sync.Mutex
	// order is the run order the instance states its devices (blockOrder).
	order sched.Order
	// owners are the devices this instance holds the model on, by route
	// (holdOn): the attached device, and the CPU device for a root instance;
	// each goes at Close.
	owners [2]nn.ModelOwner
	// released are the devices holdOn let go while the instance lived, where
	// the pages the prefix cache names may keep the model: holding one again
	// or Close forgets it (nn.ModelCloser.ForgetModel).
	released []nn.ModelCloser
	// pageQuota is this instance's page budget (SetPageBudget), 0 for
	// unlimited; its record on the CPU device is the CPU executor's
	// (cpudev.Exec.Quota), a root's alone.
	pageQuota atomic.Uint64
	// pageKeep is the watch over the host's free memory (WithKeepFree), nil
	// without a floor.
	pageKeep *pageWatch
	// pc is the page cache the instance's model pages through.
	pc *PageCache
	// predicting says the instance runs prediction blocks (useBlocks).
	predicting bool
	// fr is the CPU device's frames for the model (cpudev.CPU.Frames): the
	// memory the blocks this instance runs on the CPU are read into. dense
	// is the instance's own copy of the model's dense tensors, bound at fr.
	fr    *jlm.Frames
	dense model.Dense

	// ServedOnE counts the times a prefill was placed on the E-cores' pool beside a
	// decoding session (serving.go): what a gate reads to know the split ran.
	ServedOnE int64
	groupOff  bool
	// residFold lets the o and down groups add their rows into the
	// residual (WithResidualFold).
	residFold bool
	Grouped   int64

	kvFmt nn.KVFmt // the KV cache's element format

	// streamedOn marks the blocks the last placement offered with their
	// experts paged (nn.LayerPlan.PageExperts) by use rate, with those paged
	// to make room for the head (streamForHead).
	streamedOn []bool
	// ShOverlaps counts mixture layers whose shared expert ran behind the
	// routed read: the selection check for WithSharedOverlap.
	tok int32
	// tok1 hands a decode step's token to the device (tokenIDs) without an
	// allocation, and rowx one row's streams in a prefill's row-by-row
	// device retry (rowStreams).
	tok1    [1]int32
	tokFill bool
	// expHold pins a layer's routed expert pages while its FFN reads them;
	// one per instance, reused every layer of every token.
	expHold model.ExpertHold
	// declines counts, by reason, the blocks no device took. See DeviceDeclines.
	declines map[string]int

	// recConv and recState are each block's recurrent state for one
	// sequence, as its stated graph keeps it: the convolution's window and
	// the scan's slot, in floats (graph.Graph.RecurrentState), nil for a
	// model keeping none; recMax is the largest block's two together.
	recConv, recState []int
	recMax            int

	// res keeps the hot experts resident and drops the rest; nil when the model
	// fits its budget, which is every model but a large MoE on a small one.
	res *model.Residency
	hot *Hotness
	// plan and ldCand are kept so the seam can be moved after load: growing
	// the device's prefix needs the same LayerPlan the first offer used.
	plan   nn.LayerPlan
	ldCand nn.LayerDevice
	// bases is each call's plan its blocks share (callBase): the
	// instance's own call's, then each of the model's runs'.
	bases []sharedPlan
	// memBudget is what SetMemBudget was asked for -- or what newState read from
	// sched.MemBudget when nobody did -- kept because the share of it the host
	// actually gets depends on the device, which may be attached after the budget
	// was set. See systemBudget.
	memBudget uint64
	// memBudgetAsked separates "the caller set a budget" from "we read one at
	// construction", which is the difference between arming the expert
	// residency tracker and merely recording a number. newState does only the
	// second, and re-applying must not start doing the first.
	memBudgetAsked bool
	// sysRes is the attached device when it reports a holding of the host's
	// memory, counted against the model's page budget while attached, and
	// sysSeen the holding both budgets were last divided for.
	sysRes  nn.HostReserver
	sysSeen uint64
	// gpuTarget is where the seam is heading; gpuLayers is where it is.
	gpuTarget int
	seam      *seamTuner
	// hr is HistoryMeasured's state (historyroom.go); stepFrom and
	// stepDecode are the step under way's start and its rows, one a
	// decoding session, 0 for a step that is not every run's next token
	// (a prompt's).
	hr         histRoom
	stepFrom   time.Time
	stepDecode int
	// histAsk is set while relocateUntil makes a history's room
	// (relocateHistory).
	histAsk bool
	// rowsRuns, rowsN and rowsErr are the step under way and its rows'
	// room, rowsRuns nil outside one (rowsFit).
	rowsRuns []Run
	rowsN    int
	rowsErr  error
	// prof is m.opt.profile, copied at construction so tick/tock (every op of
	// every layer) read one field. WithProfile is a load option, so the copy
	// is exact.
	prof bool

	// devFallback finishes a token on the host when the device fails, rather
	// than returning an error. See SetDeviceFallback.
	devFallback bool
	// noHeadFold keeps the output projection out of a prompt's last chunk (see
	// prefillSrc): the tail call runs it, as before the fold existed. It is the
	// other arm of the fold's gate and nothing else sets it.
	noHeadFold bool
	devDemoted int
	// demotedBy counts the demotions by the cause the device gave, and
	// buildRefused and declined the calls a kernel that did not build and a
	// decline ended (refusal): neither moves anything.
	demotedBy [nFailCauses]int
	// demotedWhy is the device's reason for the last demotion (devWhy).
	demotedWhy   string
	buildRefused int
	declined     int
	// tailRowChunks counts few-row prompt chunks run as one ragged step
	// (tailrows.go). See TailRowChunks.
	tailRowChunks int
	// tailPos is a ragged tail step's positions, kept so the step allocates
	// nothing once grown.
	tailPos []int
	rrFlat  []int
	// relocate hands the device's highest block to the host when its history
	// cannot grow, rather than letting the token fail. See SetRelocate.
	relocate     bool
	devRelocated int
	// pfStreamed and pfKept count the prompts that streamed their host blocks
	// through the device and those that measured the host faster
	// (prefillstream.go).
	pfStreamed, pfKept int
	// devSpilled counts blocks relocateFor moved onto a later device.
	devSpilled int
	// moved marks the blocks the device owes back: the ones relocation sent
	// home, and the ones it declined for room at the attach (declinedAt), each
	// offered again when the device reports room (roomSeen is the report last
	// read).
	moved      []bool
	declinedAt []bool
	// attaching is SetDeviceLayers' placement under way, and refused the
	// blocks a device declined in it for a reason room does not answer: what
	// the card does not take then, past those, is owed it (settleDeclined).
	attaching    bool
	refused      []bool
	roomSeen     uint64
	devReclaimed int
	devReoffered int
	offersRead   int

	// hist is the sessions whose history lives under this instance's
	// placement: each that ran on it and has not left (use, forget). A move
	// of the instance's blocks moves theirs (settleHist).
	hist     []*Session
	settling bool

	blogits []float32 // a step's rows' logits, NVocab each
	recRow  [1]int    // the row ResetRecurrent zeroes on a device
	// placing is true while SetDeviceLayers offers blocks, when WithPlacement's
	// map applies; placeErr is what it could not do.
	placing  bool
	placeErr error
	// runMu guards what the runs' offers record from their goroutines
	// (offerRuns): the routes, the instance's page holds and the counts
	// RunsPlaced reports. runsIn is the offers in flight.
	runMu              sync.Mutex
	runsIn             atomic.Int32
	runBlocks, runPeak int
	// headNoRoom is this instance's last plan's answer that no device could
	// hold its projection with none of its blocks there (nn.BlockPlanner):
	// its own, as the tier's plan is whichever instance planned last.
	headNoRoom bool
	// offerOn is the device MoveBlocks is placing CPU blocks on: offerRange
	// offers each to it alone ("" lets the tier choose).
	offerOn string

	// device is the device SetDeviceLayers was handed, before Attach made ld a
	// session of it: what a draft instance attaches to (Speculate).
	device    nn.LayerDevice
	gpuLayers int
	// noRoom counts batch steps whose device had no room for them, so the
	// blocks moved to the CPU device before the step (relocateRows, forwardRows).
	noRoom int
	// The lists a step this instance leads reuses (step.go): Step's runs, the
	// rows' sessions and positions, the wanted rows' logits and the result.
	stepRuns []Run
	stepSess []nn.LayerRunner
	stepPos  []int
	stepTok  []int32
	// chunkTok is a prefill chunk's rows' tokens, -1 for a row naming none.
	chunkTok   []int32
	stepLogits []float32
	stepRes    [][]float32
	// stepDraws is each wanted row's draw (nn.Head.RowDraws), stepU the
	// uniform and XTC chance a drawn row's sampler gave the step, and
	// stepAt each run's wanted row, -1 for none.
	stepDraws []nn.RowDraw
	stepU     [][2]float32
	stepAt    []int
	// stepRun and stepRunU are each run's device draw and its uniforms,
	// taken before the rows are ordered by their forms.
	stepRun  []nn.RowDraw
	stepRunU [][2]float32
	// A step across host sessions (stepRouted) this instance leads: each row's
	// session, whether the row is its session's furthest (the one that
	// faults its attention window in), and each row's slot, always 0.
	rowOwn []*Session
	// rowInst is each row's run's instance: a row of another instance runs
	// on that instance's form, composed for its history (cpuOwnerRuns).
	rowInst []*Instance
	rowWin  []bool
	rowSeq  []int
	// stepb is the model's step scratch holder while this instance leads a
	// host step (borrowStep).
	stepb *stepBuf
	// blockRoutes[li] is the route block li runs on (a session's routes, route.go),
	// slotNone for a block the instance does not place: the truth for
	// execution, where gpuLayers is the truth for the seam. Placement is a set
	// and migration a boundary: gpuLayers is the contiguous prefix on the
	// card's route (what -gpu-layers sizes and seamtune moves), while a hybrid
	// whose kinds alternate can have placed blocks with a prefix of zero.
	blockRoutes []int8
	// cutW[li], where set, is the width of block li's crossing row: the
	// block runs cut at its routed experts, its first half on its card and
	// its second on the CPU device (cut.go); cutRow is a call's rows of it.
	cutW   []int
	cutRow []float32
	// cutPlans[li-lo], where set, is what cut block li's second half reads
	// of its page (cut.go), read through the block lease.
	cutPlans [][]jlm.Range
	// splits[li] is block li's routed experts as the CPU device holds them
	// composed apart (split.go), the zero value for a block it does not;
	// split is what a card's split step fills and splitRest the CPU
	// device's side of it.
	splits    []splitBlock
	split     nn.SplitOut
	splitRest splitRest
	// splitRow is the rows a split's missed picks' form reads, one a pick,
	// made over from a split's row.
	splitRow []float32
	// missedRuns counts the missed picks the host ran, missedCalls the
	// calls of several rows that ran them.
	missedRuns, missedCalls int
	// crossGap is the longest wait in this token between two calls a card
	// made to the CPU device (a cut block's second half, a split step's
	// misses), crossEnd when the last one returned: the card's work, which
	// the CPU device's workers wait across (spinAcross).
	crossGap time.Duration
	crossEnd time.Time
	// places are the devices of routes, each one's side of a placement, and
	// fromFrames says which run a block from the instance's frames.
	places     [2]nn.BlockPlacer
	fromFrames [2]bool
	// chunks are the routes' devices' prompt chunk limits, asserted once.
	chunks [2]nn.ChunkLimiter
	// spilling is block li+1 while a card re-offers it to the cards after it
	// (SpillAfter), 0 otherwise: it moves between cards and is handed to no
	// device on the way.
	spilling int
	// framesHeld says this instance keeps (jlm.File.Keep) the pages of the
	// blocks of [lo, hi) a device runs from them, from its making until
	// Close.
	framesHeld bool
	// head is non-nil when the device also runs the output norm and the
	// vocabulary projection, which it is only offered when it took every block.
	// headReady is what head is set back to by SetHeadOnDevice.
	head      *nn.Head
	headReady *nn.Head
	// headHome says a move to the CPU took the projection home with the last
	// block beside it (moveOffCards), and the next move to a card takes it
	// there (PendingMove.Commit). A placement decides it again.
	headHome bool
	// headNamed says the caller named the projection's device -- the
	// placement's head, or a MoveHead -- so a move of blocks leaves it there.
	// A placement decides it again.
	headNamed bool
	// PickIDs asks a prefill whose head runs on the host to project the
	// listed vocabulary rows alone into PickVals (pickOnHost), the
	// host's half of the label pick a device head does (nn.Head.Pick);
	// Picked says the last prefill did. A decision readout sets them.
	PickIDs  []int32
	PickVals []float32
	Picked   bool
	// rowsLog and rowsHid are where a speculation step on the device that wants
	// a tail of its rows has the head write every row (stepRowsDevice), the
	// tail then copied out; rowsTok is where a greedy one's tokens land.
	rowsLog, rowsHid []float32
	// runHid is the normed rows a run that wants every row's logits
	// (Run.RowLogits) has its prefill write beside them.
	runHid []float32
	// rowsHeads counts the verifications whose head ran on the device, in
	// the blocks' call or after them (rowsHead); devHeads a decode token's
	// projections a device served, folded into its blocks' call or after
	// them, and ownHeads those of them through a block's own head (headOwn).
	rowsHeads, devHeads, ownHeads int
	// headOwn says the instance projects through the head the block it
	// starts at states (ownHead), not the model's.
	headOwn bool
	rowsTok []int32
	// prepLater holds a lane binding's block preparation for the caller to
	// run once the blocks' routes are settled (SetDeviceLayers). unprepped
	// is each block a placement on an unlisted CPU left unprepared there
	// (placeLanes), until it moves or the offers leave it (prepLeft).
	prepLater bool
	unprepped []bool
	// partsWait, where placeLanes left the CPU's parts forming beside a
	// WithAttach placement, waits for them; attachBeside places them.
	partsWait func()
	// rowsPos is a speculation step's row order, positions and slots
	// (stepRowsDevice, stepRowsStreams).
	rowsPos []int
	// draftIn is a prediction block's draft rows over a residual of every
	// stream, each row every stream, which a chunk lays out stream-major
	// (layDraft); nil on every other Instance.
	draftIn []float32

	// embStep is set for the length of one routed step of
	// Embedder.EmbedSteps: the step pools each run's rows (embedRows.pool).
	// embRuns is that step's runs, reused.
	embStep embedRows
	embRuns []Run
	// embCost is what its embeddings measured alone and as steps
	// (EmbedSteps), which decides between them.
	embCost embedCost

	// bidirCutFault lets a prefill chunk end inside a run: the violation
	// TestBidirRunIsNeverCut runs. false in every real use.
	bidirCutFault bool

	// rows is set for the length of one speculation step (specrows.go): the
	// rows whose logits and hidden state the step wants back, and the
	// recurrent snapshots it takes. nil in every other call.
	rows *rowsOut

	// rowTap, when set, receives every prefill chunk's final residual rows --
	// after the last block, before the output norm -- with the position of the
	// first. Nil in every session but a gate's: it is how a comparison sees
	// every position of a prompt rather than only the last row's logits.
	rowTap func(base int, rows []float32)
	// recEv is the spacing of this hybrid's restore points (recEvery; 0 not
	// yet asked, -1 none), and recBuf and recRd the buffer and reader a point
	// is stored through, kept so a warm prompt makes none.
	recEv  int
	recBuf []float32
	recRd  bytes.Reader
	// endWord is the one word noteEnd and endsAt move a boundary's prompt
	// ends through.
	endWord [1]float32
	// recBatch is sealRecOnDevice's block list, kept.
	recBatch []int32
	// recStage is faultRecurrentAt's staging, a buffer a linear block, and
	// recOnDev says the block's point is on its device rather than staged.
	recStage [][]float32
	recOnDev []bool
}

// shareActWindow hands device d model m's activation window where d
// quantizes activations itself: devices quantizing with two windows do not
// agree on token ids.
func shareActWindow(m *model.Model, d nn.LayerDevice) {
	if w, ok := d.(nn.ActWindower); ok {
		w.SetActWindow(m.ActWindow)
	}
}

// kvFmtOf is the CPU's history layout for history type t.
func kvFmtOf(t model.KVType) nn.KVFmt {
	switch t {
	case model.KVF16:
		return nn.KVF16
	case model.KVQ8_0:
		return nn.KVQ8
	case model.KVQ4_0:
		return nn.KVQ4_0
	case model.KVQ4_1:
		return nn.KVQ4_1
	case model.KVQ5_0:
		return nn.KVQ5_0
	case model.KVQ5_1:
		return nn.KVQ5_1
	case model.KVIQ4_NL:
		return nn.KVIQ4NL
	case model.KVBF16:
		return nn.KVBF16
	}
	return nn.KVF32
}

// NewInstance composes model m for one placement -- its devices and knobs
// opts' -- every block formed now, its sessions' histories up to maxSeq
// positions. A CPU device opts name (WithCPU) is the caller's; without one
// the instance opens one of its own and closes it with itself. A CPU the
// composer cannot serve is refused here, naming why.
func NewInstance(m *model.Model, maxSeq int, opts ...Option) (*Instance, error) {
	lo := loadOpts{opt: defaultOpts()}
	for _, o := range opts {
		o(&lo)
	}
	_, listed, err := cpuOfDevices(lo.devices)
	if err != nil {
		return nil, err
	}
	lo.opt.noCPU = !listed
	lo.opt.partsBeside = lo.attach != nil && !listed
	lo.opt.cardHistory = lo.attach != nil || namesACard(lo.devices)
	g := &engineState{fuse: lo.opt.fuse}
	if g.fuse == nil {
		g.fuse = &fuseCount{}
	}
	c := lo.cpu
	if c == nil {
		if c, err = OpenCPU(opts...); err != nil {
			return nil, err
		}
		g.ownCPU = true
	}
	if n := cmp.Or(lo.opt.composeCores, DefaultComposeCores()); n > 0 {
		if cr := cpu.CrewsOf(c.PoolOptions()...); cr.RanRecently() {
			defer cr.Lend(n)()
		}
	}
	if lo.store == nil {
		lo.store = c.Tune
	}
	lo.opt.tune = lo.store
	if k, ok := lo.store.HostKey(c.Target, "seam", seamRev, ""); ok {
		lo.opt.seamPeer = k.Device
	}
	g.dev = c.Execs(lo.opt.cpuFloat, !lo.opt.noServingSplit)
	// The CPU device keeps the model's forms, arenas and frames while an
	// instance holds it there: this one's hold goes at its Close.
	g.dev.HoldModel(m.Id)
	g.host = g.dev.Attached(m.Id, func() any { return &hostShared{} }).(*hostShared)
	// The page quota is the caller's, or the model's memory plan, recorded
	// before the frames are made: it budgets them from their first read.
	// The cache's pages are memory an instance's page-in takes back
	// (jlm.PageCache), so the quota counts them as available.
	pc := pageCacheOf(lo.opt, m)
	pq, floor, err := keepQuota(lo.opt, m.Gc, pc.Held())
	if err != nil {
		g.dev.ReleaseModel(m.Id)
		if g.ownCPU {
			g.dev.Close()
		}
		return nil, err
	}
	q := g.dev.NewQuota(m.Id, pq)
	pc.opening(m)
	// A caller that did not list the CPU pages nothing on the host: its view
	// reads nothing ahead, and the cards read their own (SetDeviceLayers).
	q.Preloads(!lo.opt.noCPU)
	fr, err := g.dev.Frames(q, m.Id, pc.framesOf(m))
	if err == nil {
		var s *Instance
		if s, err = newInstanceOver(m, g, fr, lo.opt, m.Cfg, maxSeq, 0, m.Cfg.NLayer, q); err == nil {
			// The CPU device holds the model for it from above.
			s.root, s.owners[routeLanes] = true, g.dev
			s.pc = pc
			pc.join(s)
			s.pageQuota.Store(pq)
			s.watchPageFloor(pq, floor)
			if lo.attach == nil {
				return s, nil
			}
			if err = s.attachBeside(lo.attach, lo.attachMax); err == nil {
				return s, nil
			}
			s.Close()
			return nil, err
		}
	}
	q.Drop()
	g.dev.ReleaseModel(m.Id)
	if g.ownCPU {
		g.dev.Close()
	}
	return nil, err
}

// OpenCPU is the CPU device opts state: WithDevices' cpu spec (cpu:sse,
// cpu:novnni, ...) and WithPool's workers. Every op a token runs is generated
// code, so a CPU with no lowering, or one below the emitter's baseline (an
// x86 below SSE4.1+SSSE3), is refused, naming what it lacks. The caller
// closes it, after every instance on it and every model they ran.
func OpenCPU(opts ...Option) (*cpudev.CPU, error) {
	var lo loadOpts
	for _, o := range opts {
		o(&lo)
	}
	cpuOpts, _, err := cpuOfDevices(lo.devices)
	if err != nil {
		return nil, err
	}
	c, err := cpudev.Open(cpuOpts, lo.pool...)
	if err != nil {
		return nil, fmt.Errorf("model: %w", err)
	}
	c.Tune, c.Composers = lo.store, lo.composers
	return c, nil
}

// deviceSeq is the context the instance asks its device for: a trunk with a
// prediction block asks its draft's (newDraft), one position more, so the
// draft's placement and first step grow no scratch the trunk's placement
// formed, and compose nothing at a step.
func (v blockGeom) deviceSeq() int {
	if c := v.c; c.NPredict > 0 && v.hi <= c.NLayer {
		return min(v.maxSeq+1, c.NCtx)
	}
	return v.maxSeq
}

func (s *Instance) deviceSeq() int { return s.geomOf(0).deviceSeq() }

// residuals is each of m's blocks' residual: the width and streams of the
// call it runs in (model.Config.Call).
func residuals(m *model.Model) []nn.Residual {
	res := make([]nn.Residual, len(m.Layers))
	for li := range res {
		c := m.Cfg.Call(li)
		res[li] = nn.Residual{Width: c.NEmbd, Streams: c.Streams()}
	}
	return res
}

// speculates is whether the instance is placed to speculate
// (WithSpeculation): by default where the model drafts with a prediction
// block.
func (s *Instance) speculates() bool {
	if s.opt.speculatesSet {
		return s.opt.speculates
	}
	return s.c.NPredict > 0
}

// newInstanceOver is an instance over blocks [lo, hi) at c's geometry (the
// model's, or a draft's), sharing g, paging what it runs on the CPU into fr
// and running with knobs opt. An instance over the model's own blocks holds
// the blocks its inputs' rows run through too, and runs them in its
// sessions' prefills.
func newInstanceOver(m *model.Model, g *engineState, fr *jlm.Frames, opt modelOpts, c *model.Config, maxSeq, lo, hi int, q nn.Quota) (*Instance, error) {
	// Clamp to the model's context, and record the request (reqSeq) so a
	// later "kv cache is full" can name the number the caller passed.
	req := maxSeq
	if maxSeq > c.NCtx {
		maxSeq = c.NCtx
	}
	s := &Instance{Session: &Session{model: m}, callFrame: &callFrame{c: c, lo: lo, hi: hi, maxSeq: maxSeq, reqSeq: req}, m: m,
		devFallback: true, relocate: true, prof: opt.profile, outNorm: m.OutNorm, fr: fr,
		groupOff:  opt.noGroups,
		residFold: opt.residFold, opt: opt, eng: g}
	s.own = s.Session
	s.own.on = s
	s.histOf, s.histMore = historySources(m, hi)
	s.kvGroup = historyGroups(s.histOf, s.histMore)
	s.crossReads = crossReadsOf(m, hi)
	for _, r := range s.crossReads {
		s.readsAcross = s.readsAcross || len(r) > 0
	}
	s.winOf = attendWindows(m, lo, hi)
	s.bases = make([]sharedPlan, 1+len(m.Inputs))
	if err := m.BindDense(fr, &s.dense); err != nil {
		return nil, err
	}
	s.outW = &s.dense.Output
	// An instance over the model's own blocks holds the blocks its inputs' rows cross too:
	// it places, pages and binds them as its own.
	held := hi
	if c == m.Cfg && len(m.Inputs) > 0 {
		held = max(hi, len(m.Layers))
	}
	s.layers, s.heldLo = make([]model.Layer, held-lo), lo
	for li := lo; li < held; li++ {
		m.Layers[li].CloneTo(s.layer(li))
	}
	// An instance over a prediction block projects through that block's
	// head: the trunk's, bound with the instance's dense tensors, where the
	// block has none of its own.
	if hi > lo {
		if w := s.layer(s.lo).Mtp; w != nil {
			s.outNorm, s.outW = w.HeadNorm, &w.Head
			if w.Head.E != nil && w.Head.E.Block == jlm.DenseBlock {
				s.outW = &s.dense.Output
			}
		}
	}
	s.ws = newWeightSource(m, &s.dense, s.outW, s.outNorm)
	if err := s.initFrame(); err != nil {
		return nil, err
	}
	s.initHotness()
	s.markPredicting()
	s.markInputPages()
	s.allocRecurrent()

	s.setPlace(routeLanes, g.dev.AttachExecution(nn.ExecutionSetup{Model: m.Id, Frames: fr,
		NoFuse: opt.noFuse, Chunk: opt.prefillChunk, LongCall: opt.longCall, Tries: &g.fuse.tries, Runs: &g.fuse.runs, Quota: q,
		Seqs: 1, Residuals: residuals(m), ConvLens: s.recConv,
		Trace: func(li int) { s.trace(li, "ffn_resid", s.x) }, Route: opt.route}))
	s.placeRange(routeLanes)
	s.holdFrames()
	// The cache width: WithKVType (or WithKVF16, SetKVType) forces it;
	// otherwise the device whose memory holds the history says
	// (nn.KVDefaulter). A quantized cache is only ever forced (KVType).
	want := kvFmtOf(opt.kvType)
	if d, ok := s.places[routeLanes].(nn.KVDefaulter); ok && !opt.kvTypeSet {
		want = d.DefaultKV()
		// A history a card holds is binary16, K and V; what the host CPU
		// narrows in hardware says nothing of the card's.
		if opt.cardHistory && want == nn.KVF32 {
			want = nn.KVF16
		}
	}
	// A history a selection reads (graph.OpSelect) is ranked discretely: a
	// key rounded to binary16 moves a block's best score by ~1e-3, which
	// flips a near tie, and a flipped block is a different attention, not a
	// nearby one. Such a history is held at f32 by default, as the
	// references hold an indexer's key and every device's paged K pool holds
	// it; WithKVF16(true) still forces binary16.
	if historySelected(m.Composing(), lo, hi) && !opt.kvTypeSet {
		want = nn.KVF32
	}
	s.kvFmt = want
	s.layoutHistory(want)
	// The transient k and v of the blocks each input's rows cross, on the instance's own
	// session: the blocks' plans read their pages' geometry.
	for k := 1; k <= s.inputCount(); k++ {
		if g := s.geomOf(k); g.hi > g.lo {
			s.transientKV(k)
		}
	}
	s.placeLanes()
	// An input whose parts did not compose, or whose blocks did not prepare,
	// keeps its error for the prompt that brings it.
	s.inputsReady()
	// Read at construction too, because an embedded caller may never call
	// SetMemBudget; it overrides this with the caller's number.
	s.memBudget = s.m.Gc.Budget()
	return s, nil
}

// initFrame makes the call frame the instance runs: its history's layout,
// its rows' buffers and rotary tables, sized for its configuration and
// positions, and its session's logits and positions.
func (s *Instance) initFrame() error {
	c, m := s.c, s.m
	if err := s.readSide(); err != nil {
		return err
	}
	s.kvl = kvLayout{maxSeq: s.maxSeq, nKV: c.NKVHead,
		headDim: c.HeadDim}
	for li := s.lo; li < s.hi; li++ {
		if s.callOnly(li) {
			if s.kvl.callOnly == nil {
				s.kvl.callOnly = make([]bool, s.hi)
			}
			s.kvl.callOnly[li] = true
		}
	}
	// MLA caches one row per position for the whole layer: the compressed
	// latent plus the shared rotary key (KVLoraRank + NRot), which every head
	// attends to. So nKV is genuinely 1.
	if c.KVLoraRank != 0 {
		s.kvl.nKV, s.kvl.headDim = 1, c.KVDim()
	}
	s.x = make([]float32, c.NEmbd)
	s.h = make([]float32, c.NEmbd)
	// The attention output is exactly n_head*head_dim wide, which is not
	// n_embd on every model (Qwen3-30B-A3B, gemma-2); the output projection
	// requires len(x) == k.
	s.q = make([]float32, c.MaxQDim())
	// A sink takes one slot past the last position, so the row grows by one.
	s.attStride = attStride(s.maxSeq + m.SinkSlot())
	s.growPLE()
	s.allocStreams()
	s.logits = make([]float32, c.NVocab)
	s.parts = make([]geoParts, 1+s.inputCount())
	if err := s.initTables(); err != nil {
		return err
	}
	s.bpos = make([]int, 1)
	s.rmarks = model.RopeMarks{}
	return nil
}

// layoutHistory lays the bound session's history out over the frame's
// blocks in format f, held by the CPU device's storage, each recurrent
// block's state in it.
func (s *Instance) layoutHistory(f nn.KVFmt) {
	s.kvl.fmt = f
	s.Session.limit, s.Session.kvFormat, s.Session.span = s.maxSeq, f, [2]int{s.lo, s.hi}
	// kvl.fmt sizes every page.
	s.kv = newKVCacheRange(s.c, s.nextCacheID(), 1, s.kvl, nil, s.opt.kvPage, s.lo, s.hi, nil, s.storage().PagePool(), s.histOf, s.histMore, s.histPlanes(), s.winOf)
	s.makeRec(s.kv.view, 1)
	s.kv.reserve(s.maxSeq)
	if err := s.kv.useArenas(s.maxSeq, s.kvArenaFor); err != nil {
		s.notePrep(err)
	}
}

// SetMemBudget tells the session how many bytes of weights may stay resident,
// so it can keep the experts the router keeps asking for and drop the rest. 0
// means track but never evict.
//
// It is callable at any time, which a service needs: tightening the budget
// demotes on the next token, loosening it stops evicting, and the hotness
// counts and resident set are kept either way.
func (s *Instance) SetMemBudget(bytes uint64) {
	s.memBudget, s.memBudgetAsked = bytes, true
	s.applyMemBudget()
}

// SystemBudget is the weight budget actually in force on the host: what
// SetMemBudget was given, less the share of it a device on the host's own memory
// is allowed to fill. It is what a report should print, because it is the number
// the residency manager is working to.
func (s *Instance) SystemBudget() uint64 {
	b, _ := s.systemBudget()
	return b
}

// systemBudget splits the requested budget into the frames' share of the system's memory and the device's.
//
// An integrated GPU spends the host's bytes, so counting them twice would
// thrash rather than fail. The tier reports what it holds through HostReserved
// and this subtracts it. It is an optional interface so model/ need not know
// what a backend is; a discrete card leaves the budget unchanged.
func (s *Instance) systemBudget() (host, device uint64) {
	host = s.memBudget
	d, ok := s.dev().(nn.HostReserver)
	if !ok {
		return host, 0
	}
	device = d.HostReserved()
	if device >= host {
		// The caller gave a device more than the whole host budget. Refusing to
		// go negative is bookkeeping; the number that matters is that the host
		// keeps nothing, which is what it asked for.
		return 0, device
	}
	return host - device, device
}

// applyMemBudget pushes the frames' share at the two managers that spend it. It
// is re-run when a device is attached and whenever what it holds moves
// (followSystem), because those are what change the answer.
func (s *Instance) applyMemBudget() {
	host, _ := s.systemBudget()
	if s.memBudgetAsked {
		s.initResidency(host) // recomputes the expert share of the new budget
	}
}

// dev is the attached accelerator, or nil. ldCand rather than ld because ld is
// this instance's session view (nn.Attacher) and ldCand the device itself, which is
// what answers HostReserved.
func (s *Instance) dev() nn.LayerDevice {
	if s.ldCand != nil {
		return s.ldCand
	}
	return s.ld
}

// Close releases the generated kernels and detaches the device session. Every
// Instance must be closed before its Model (`defer m.Close()` then
// `defer st.Close()` gives that order).
func (s *Instance) Close() error {
	if s.own != nil {
		s.Session = s.own
	}
	if s.draft != nil {
		s.draft.Close()
		s.draft = nil
	}
	s.releaseAllRows()
	s.stopPageFloor()
	if s.root {
		if s.hot != nil {
			s.hot.saveErr = s.saveHotness()
		}
		defer func() {
			s.letGo(routeLanes)
			if s.pc != nil {
				s.pc.leave(s)
			}
			if s.eng.ownCPU {
				s.eng.dev.Close()
			}
		}()
	}
	// A move prepared and never committed gives its target's copies back.
	if s.pending != nil {
		s.pending.Cancel()
	}
	// A sharing session hands the page it was writing to the store as it
	// lets the sequence go, as Reset does; once, since a second Close finds
	// nothing at position 0.
	s.kv.retireTail(s.pos)
	s.pos = 0
	// The session's history on the device goes back to the tier, which keeps
	// the model's weights for whoever else is using them.
	if d, ok := s.ld.(nn.Session); ok {
		d.Detach()
	}
	// The card this instance holds the model on lets it go before the
	// instance's pages go back to the pool: the last release hands the
	// card's named prefix pages to the store through them (kvHome).
	s.letGo(routeView)
	s.forgetLeft()
	// The history the device gave back was host memory on an integrated GPU,
	// and the model's pages get it back once no instance holds the device.
	s.watchSystem(nil)
	s.kv.giveBack()
	s.giveTransient()
	s.giveSpare()
	s.unmapOwn()
	// The blocks a device ran from the frames no longer need their pages for
	// it. Close may be called twice; framesHeld makes the second a no-op.
	if s.framesHeld {
		for li := s.lo; li < s.hi; li++ {
			s.holdFrame(li, s.routeOf(li), -1)
		}
		s.framesHeld = false
	}
	s.keepSpare()
	return nil
}

// SetDevice attaches an optional accelerator to this instance's matvecs. Nil, the
// default, is the CPU-only engine.
//
// A Device that can run whole blocks is offered every layer (see offerRange),
// and what it takes is decided by the device's own memory rather than by a
// separate placement policy.
func (s *Instance) SetDevice(d nn.LayerDevice) error {
	return s.SetDeviceLayers(d, -1)
}

// attachBeside is WithAttach's placement: SetDeviceLayers(d, max) on the
// device open returns, with the CPU's parts placed once the forming
// placeLanes started beside both is done.
func (s *Instance) attachBeside(open func() (nn.LayerDevice, error), max int) error {
	d, err := open()
	if err == nil && d != nil {
		err = s.SetDeviceLayers(d, max)
	}
	if s.partsWait != nil {
		s.partsWait()
		s.partsWait = nil
		s.placeParts()
	}
	return err
}

// seamFrom recounts the device's prefix of the call the instance runs from
// its blocks' routes, after a block moves.
func (s *Instance) seamFrom() {
	n := s.lo
	for n < len(s.blockRoutes) && s.blockRoutes[n] == routeView {
		n++
	}
	s.gpuLayers = n
}

// placePlanned offers blocks [s.lo, hi) to ld, a device placing them as
// one placement (nn.Placer), inside the placement its caller opened.
func (s *Instance) placePlanned(ld nn.LayerDevice, hi int) {
	s.stateOrder(ld)
	// The router spreads a model that fits over its devices instead of
	// filling the first to the brim (gpu.GPU.PlanBlocks).
	s.headNoRoom = false
	if pb, ok := ld.(nn.BlockPlanner); ok {
		s.headNoRoom = !pb.PlanBlocks(hi, s.planHistory(hi), s.planHead())
	}
	s.placing, s.placeErr = true, nil
	clear(s.streamedOn)
	if pp, ok := ld.(nn.PagePlanner); ok {
		s.streamByRate(pp, s.lo, hi)
	}
	s.offerNamed(s.lo, hi)
	s.offerRuns(s.lo, hi)
	if s.placeErr == nil {
		s.rateFirst(hi)
	}
	if s.placeErr == nil {
		s.placeErr = s.pageOnCards(s.lo, hi)
	}
	s.placing = false
}

// SetDeviceLayers is SetDevice with a cap on how many blocks the device is
// offered. -1 offers all of them and lets the device's own memory decide, which
// is the useful default; a positive cap is for pinning the split by hand, and
// zero attaches the device for single matvecs only.
//
// WithPlacement's map is applied here. The error reports a placement that
// named a device not attached, a strict one that could not be met (nothing is
// placed then), a device this instance cannot move onto at all, and a
// session's history that would not leave the device attached now
// (ErrNotHome): the device stays attached, every block on the CPU, and the
// history on it until Settle or the session's next run brings it.
func (s *Instance) SetDeviceLayers(d nn.LayerDevice, max int) (err error) {
	// A device serving several models gives this one its own tier, and every
	// call below reaches that one.
	if mt, ok := d.(nn.ModelTier); ok {
		d = mt.ForModel(s.m.Id)
	}
	defer func() { err = s.settled(err) }()
	// Blocks a placement on an unlisted CPU left unprepared are prepared
	// there once the offers below have taken what they will.
	later := slices.Contains(s.unprepped, true)
	if later {
		defer s.prepLeft()
	}
	// The parts over rows go with their blocks (placeRows): off the device
	// they are on, as the blocks come off it below.
	s.releaseAllRows()
	// MigrateKV moves float32: a binary16 or q8_0 history travels converted
	// (Instance.moveKV).
	// A binary16 cache keeps its format on every device, a card's pages
	// holding its halves as the CPU's do (a typed pool), and travels
	// widened and narrowed on the way (moveKV), as a q8_0 one does.
	// The history comes home before the device changes (or detaches), or the
	// next tier would attend over empty buffers. SetGPULayers(0) is that walk
	// in the right order, reused rather than restated.
	if s.ld != nil && len(s.placedFrom(s.lo)) > 0 {
		if s.SetGPULayers(0); len(s.placedFrom(s.lo)) != 0 {
			// The old tier refused to give the history back, or a block is
			// pinned there. Keeping it is the only correct answer -- moving on
			// would silently discard it.
			return fmt.Errorf("model: %d block(s) stay on the device attached now "+
				"(pinned, or its history would not come home)", len(s.placedFrom(s.lo)))
		}
	}
	// The blocks past the seam keep no history to bring home: they leave
	// the device with the placement.
	if top := s.blockTop(); s.ld != nil && top > s.hi {
		s.ld.ReleaseLayers(s.hi, top)
	}
	// Another session's history the device still holds keeps it attached
	// too: letting the device go gives back every session's history on it.
	if s.ld != nil {
		if err := s.settleHist(); errors.Is(err, ErrNotHome) {
			return err
		}
	}
	// A borrowed JIT is the text instance's, attached to its device by it.
	if !s.borrowsJIT() {
		shareActWindow(s.m, d)
	}
	s.clearOnDev()
	s.moved, s.declinedAt = nil, nil
	s.device = d
	// A device on the host's memory is counted against the model's pages from
	// here, for what it holds; once the offers below have placed what they
	// will, both budgets are re-divided for it.
	s.watchSystem(d)
	defer s.followSystem()
	o, _ := d.(nn.ModelOwner)
	s.holdOn(routeView, o)
	if d == nil {
		// The prediction block goes with the trunk (placeDraft).
		if s.draft != nil {
			s.draft.Close()
			s.draft, s.draftOn = nil, nil
		}
		// Detaching gives the host budget back (an integrated GPU's share).
		s.setLD(nil)
		s.ldCand, s.Session.tier = nil, nil
		s.applyMemBudget()
		return nil
	}
	ld, ok := d.(nn.LayerDevice)
	if !ok {
		return nil
	}
	// Mixture blocks are offered too, their banks and router among the
	// block's matrices by role; PrepLayer declines by name if it cannot run
	// one.
	p := s.callBase(0)
	// Whose blocks these are: a device holds one model's at a time.
	p.Model, p.File, p.FrameBudget, p.HostFrames = s.m.Id, s.m.Container, s.pageQuota.Load(), s.fr
	// A card forms a linear block's keep form only for an instance
	// that may speculate.
	p.Speculates = s.speculates()
	// A caller that did not list the CPU gives the instance's view none of
	// the model's pages: a card pages through the process's cache, and
	// reads into frames of its own what the cache does not hold.
	if !s.listed(routeLanes) {
		p.HostFrames = s.fr.CacheView()
	}
	s.plan, s.ldCand = p, ld
	// Every block the instance holds is offered in the one placement below,
	// the first max of them where a cap is set.
	hi := s.blockTop()
	if max >= 0 && s.lo+max < hi {
		hi = s.lo + max
	}
	// The device stays attached even when it took nothing, so the seam can
	// grow later. One session per instance: a tier offering Attach hands back a
	// view carrying this instance's own KV cache (see
	// .notes/design/device-sessions.md); two instances must not share one cache.
	if a, ok := ld.(nn.Attacher); ok {
		ld = a.Attach()
		// The single matvecs are the session's too: the tier's crossing
		// verdict is sampled per session, and offered through the tier itself
		// they land on its zero session, which outlives every instance, so a
		// second instance would inherit the first's sample and run the same
		// token with different kernels
		// (TestHybridSecondSessionMatchesTheFirst).
		if !s.borrowsJIT() {
			shareActWindow(s.m, ld)
		}
	}
	// Size the scratch before offering anything: the largest matvec is known
	// from the header, and reserving first never competes with weights for the
	// card's last megabyte.
	rows, k := s.m.MaxMatVec()
	ld.Reserve(rows, k)
	// Before any block is offered: a device on host memory shrinks the host's
	// budget by what it already holds (another session's blocks, the scratch
	// reserved above); followSystem takes off what the offers add.
	s.setLD(ld)
	s.Session.tier, s.Session.kvRoom = s.ldCand, 0
	s.applyMemBudget()
	// What the card does not take from here to the attach's end is owed it
	// (settleDeclined).
	s.attaching, s.refused = true, nil
	defer func() { s.attaching, s.refused = false, nil }()
	// The whole offer sequence is one decision: bracketed, so two instances
	// attaching at once do not interleave their offers against one budget.
	// The head is settled inside it, and the blocks it displaces go home in
	// the same placement.
	pl, _ := ld.(nn.Placer)
	if pl != nil {
		pl.BeginPlacement()
	}
	err = s.placeAttach(ld, pl != nil, hi)
	if err == nil {
		// The parts over rows take their room inside the placement, before
		// the device forms the widths of what it holds past them.
		s.placeRows()
	}
	if pl != nil {
		pl.EndPlacement()
	}
	if err != nil {
		s.SetGPULayers(0)
		return err
	}
	s.placeRows()
	if err := s.finishPlacement(); err != nil {
		return err
	}
	s.placeDraft()
	// After the blocks and the head have taken their room: the code of the
	// blocks a card does not hold takes what they leave.
	s.composeOnCards(s.lo, hi)
	s.composeSplits(s.lo, hi)
	// Last, so the blocks, the head and the prompt's scratch have taken their
	// room first: the pool grows ahead into what is left, one prompt chunk's
	// worth at most.
	if pw, ok := d.(nn.KVPrewarmer); ok && s.devCount() > 0 && !s.opt.noKVPrewarm && !s.beside {
		pw.PrewarmKV(min(s.maxSeq, nn.MaxDevicePrefillChunk))
	}
	// The experts' pages have the lowest use rate a byte: their space takes
	// what all of that left.
	if ss, ok := d.(nn.SpaceSizer); ok && s.devCount() > 0 && !s.beside {
		ss.SizeSpaces()
	}
	s.settleDeclined(hi)
	return nil
}

// placeAttach is an attach's one placement of blocks [s.lo, hi) on ld,
// inside the placement its caller opened where ld places as one (placer):
// the offers, the history written so far sent up to the blocks placed, and
// the head.
func (s *Instance) placeAttach(ld nn.LayerDevice, placer bool, hi int) error {
	if placer {
		s.placePlanned(ld, hi)
	} else {
		s.placing, s.placeErr = true, nil
		s.offerNamed(s.lo, hi)
		s.offerRange(s.lo, hi)
		if s.placeErr == nil {
			s.placeErr = s.pageOnCards(s.lo, hi)
		}
		s.placing = false
	}
	if err := s.placeErr; err != nil {
		s.placeErr = nil
		return err
	}
	// The history written so far goes up to the newly placed blocks, as
	// SetGPULayers' grow path does for a seam move. It runs before placeHead
	// because a failed migration shrinks the placement.
	if s.pos > 0 && s.ld != nil {
		placed := s.placedFrom(s.lo)
		for i, li := range placed {
			if !s.migrateKV(li, s.pos, true) || !s.migrateRec(li, true) {
				// Resident weights with no history would attend over an empty
				// cache. Give the block straight back, and every placed block
				// after it, exactly as the grow path does -- saying why, or a
				// placement that took nothing reads as one never offered.
				why := "the device refused it"
				if e, ok := s.ld.(nn.ErrReporter); ok && e.Err() != "" {
					why = e.Err()
				}
				for range placed[i:] {
					s.noteDecline(fmt.Sprintf("block %d's history (%d positions) did not move to the device: %s", li, s.pos, why))
				}
				for _, lj := range placed[i:] {
					s.ld.ReleaseLayers(lj, lj+1)
					s.unmarkOnDev(lj)
				}
				break
			}
		}
	}
	// The head is offered whenever the device took any block: it is read in
	// full every token, so moving it saves bytes whether or not the residual
	// travels. PrepHead needs g.bs, which PrepLayer creates.
	s.placeHead()
	return nil
}

// settleDeclined ends an attach of blocks [s.lo, hi): every block of it the
// card does not hold -- declined for room, above its budget, given up for the
// head -- is owed it, for reclaim to offer again once the device reports room
// (WithReoffer), past the ones a device refused for a reason room does not
// answer (refuse) and the ones a placement names. The room the attach itself
// gave back is no report: the blocks wait for room that comes after it.
func (s *Instance) settleDeclined(hi int) {
	if !s.opt.noReoffer && s.listed(routeLanes) {
		for li := s.lo; li < hi; li++ {
			if s.devAt(li) || s.refused != nil && s.refused[li] {
				continue
			}
			if pl, named := s.placeOf(li); named && pl.On != "" {
				continue
			}
			if s.moved == nil {
				s.moved = make([]bool, len(s.m.Layers))
			}
			if s.declinedAt == nil {
				s.declinedAt = make([]bool, len(s.m.Layers))
			}
			s.moved[li], s.declinedAt[li] = true, true
		}
	}
	s.roomSeen = s.roomGen()
}

// placeOf is the placement WithPlacement names for block li.
func (s *Instance) placeOf(li int) (Place, bool) {
	if p := s.opt.place; p != nil {
		if pl, ok := p.Blocks[li]; ok {
			return pl, true
		}
		if p.Rest != nil {
			return *p.Rest, true
		}
	}
	return Place{}, false
}

// pinnedOnDev reports a device block WithPlacement pinned there.
func (s *Instance) pinnedOnDev(li int) bool {
	pl, ok := s.placeOf(li)
	return ok && pl.Pin && !onCPU(pl.On) && s.devAt(li)
}

// finishPlacement checks a strict placement against where every named block
// and the head landed, undoing all of it when one missed, and pins what the
// map pins.
func (s *Instance) finishPlacement() error {
	p := s.opt.place
	if p == nil || s.ld == nil {
		return nil
	}
	if err := s.placeErr; err != nil {
		s.placeErr = nil
		s.SetGPULayers(0)
		return err
	}
	where, _ := s.ld.(nn.NamedDevice)
	on := func(li int) string {
		if !s.devAt(li) {
			return nn.CPU
		}
		if where != nil {
			if n, ok := where.DeviceOf(li); ok {
				return n
			}
		}
		return "a device"
	}
	if p.Strict {
		for li := range p.Blocks {
			if li < 0 || li >= len(s.m.Layers) {
				s.SetGPULayers(0)
				return fmt.Errorf("model: the placement names block %d of %d", li, len(s.m.Layers))
			}
		}
		for li := s.lo; li < s.hi; li++ {
			pl, named := s.placeOf(li)
			if !named {
				continue
			}
			if got := on(li); got != nn.DeviceName(pl.On) {
				s.SetGPULayers(0)
				return fmt.Errorf("model: strict placement: block %d is on %s, not %s", li, got, pl.On)
			}
		}
		if p.Head != nil {
			got := nn.CPU
			if s.head != nil {
				got = "a device"
				if hn, ok := s.ld.(nn.NamedDevice); ok {
					if n, ok := hn.HeadDeviceName(); ok {
						got = n
					}
				}
			}
			if got != nn.DeviceName(p.Head.On) {
				s.SetGPULayers(0)
				return fmt.Errorf("model: strict placement: the head is on %s, not %s", got, p.Head.On)
			}
		}
	}
	// The device's pin is a residency pin -- never a victim -- which a
	// streamed block cannot have; its Pin keeps it on its device through this
	// instance's moves instead (pinnedOnDev).
	pin, _ := s.ld.(nn.NamedDevice)
	for li := s.lo; li < s.hi; li++ {
		if pl, named := s.placeOf(li); named && pl.Pin && !pl.Stream && !onCPU(pl.On) && s.devAt(li) && pin != nil {
			pin.Pin(li, true)
		}
	}
	return nil
}

// seamCrossBytes is one host/device crossing expressed as host-read bytes
// (crossing time times host read rate, over the share of a byte's cost that
// moving it removes), measured on one host. It is a constant, not a probe,
// and only breaks ties between placements of similar value; measure it before
// giving it more work (see .notes/engineering-history/placement.md).
const seamCrossBytes = 2 << 20

// offerPlaced offers blocks [lo, hi) as one placement (pl).
func (s *Instance) offerPlaced(pl nn.Placer, lo, hi int) {
	pl.BeginPlacement()
	defer pl.EndPlacement()
	s.offerRange(lo, hi)
	s.placeRows()
}

// placeHead puts the vocabulary projection on the device, giving up blocks to
// make room for it.
//
// It outranks a block by reads per resident byte: the head is read in full
// every token, while a mixture block's expert banks are
// read a fraction of the time. Releasing from the end keeps the placed blocks a
// contiguous prefix, and a trailing block is the cheapest to give up.
func (s *Instance) placeHead() {
	s.headHome = false
	// WithHeadPlacement(false) leaves the projection on the host -- the other
	// arm of the placement comparison, and the way to bisect a divergence to it.
	// The blocks an input's rows cross have no output head: the projection is the text model's,
	// placed by the text instance.
	if s.ld == nil || s.head != nil || !s.opt.headPlace || s.c != s.m.Cfg {
		return
	}
	s.headNamed = s.opt.place != nil && s.opt.place.Head != nil
	// A prediction block's own head is in the block's page.
	if s.outW.Data == nil && s.hi > s.lo && s.layer(s.lo).Mtp != nil {
		if _, err := s.pageIn(s.lo); err != nil {
			s.placeErr = err
			return
		}
	}
	if s.outW.Data == nil {
		return
	}
	// The placement's head, when it names one.
	if p := s.opt.place; p != nil && p.Head != nil {
		if onCPU(p.Head.On) {
			return
		}
		if s.placeHeadOn(p.Head.On) || p.Strict || s.placeErr != nil {
			return
		}
		s.noteDecline(fmt.Sprintf("%s declined the head, which the placement names; "+
			"the engine placed it instead", p.Head.On))
	}
	if s.gpuLayers <= s.lo {
		return
	}
	h := s.newHead()
	// The trade is priced in bytes a token reads: releasing a block returns
	// its per-token read to the host, placing the projection takes the
	// projection's off it, and the added seam costs seamCrossBytes. So blocks
	// are released only while
	//
	//	headRead > sum(blockRead) + seamCrossBytes
	//
	// On a mixture that is several blocks; on a dense model usually none. The
	// budget gates releasing, not trying: a head that already fits is free.
	var budget uint64
	if hb := s.m.HeadReadBytes(); hb > seamCrossBytes {
		budget = hb - seamCrossBytes
	}
	// What is released is restored when the head still does not fit: the
	// budget is in bytes read, while the constraint is VRAM space, and the
	// loop cannot tell them apart. PrepHead is asked rather than the space
	// predicted, because the device's accounting has slack and fragmentation.
	// A projection no device could hold with no block on it is not bought
	// with blocks. A streamed projection is a page and is not held whole.
	if s.headNoRoom && !h.Stream {
		if s.ld.PrepHead(h) {
			s.head, s.headReady = h, h
		}
		return
	}
	// The head is bought with the blocks under the seam, the ones keeping a
	// history; the blocks past them stay where the placement put them.
	seam := func() int { return min(s.gpuLayers, s.hi) }
	was := seam()
	var streamed []int
	// A block given back mid-sequence takes its history home first, and one
	// restored takes it up again, as SetDeviceLayers' placement does:
	// releasing first frees the only copy of a linear block's summary and an
	// attention block's keys (TestDecisionRelocatesMidPrompt under a budget
	// the head does not fit).
	restore := func() {
		s.residentAgain(streamed)
		from := seam()
		if from >= was {
			return
		}
		// Inside the placement the head is settled in: the device forms the
		// blocks' prompt widths when it closes (EndPlacement).
		s.placing = true
		s.offerRange(from, was)
		s.placing = false
		if s.pos == 0 {
			return
		}
		for _, li := range s.placedFrom(from) {
			if !s.migrateKV(li, s.pos, true) || !s.migrateRec(li, true) {
				s.shrinkOnDev(li)
				s.ld.ReleaseLayers(li, s.hi)
				return
			}
		}
	}
	for {
		if s.ld.PrepHead(h) {
			s.head, s.headReady = h, h
			return
		}
		// With every block on the card the room is bought first by streaming
		// the last resident mixture blocks: each stays on the card, its routed
		// experts sent per token. Past them it is bought with the last blocks,
		// as on a partial device, once the seam that opens is paid for.
		n := seam()
		if n >= s.hi {
			if li, ok := s.streamForHead(&budget); ok {
				streamed = append(streamed, li)
				continue
			}
			if budget < seamCrossBytes {
				restore()
				return
			}
			budget -= seamCrossBytes
		}
		// A block given up for the head runs on the CPU, which only a caller
		// that listed it lets the engine choose.
		if n == s.lo+1 || !s.listed(routeLanes) {
			restore()
			return
		}
		li := n - 1
		cost := s.m.BlockReadBytes(li)
		if cost > budget {
			restore()
			return // the next block is worth more than what is left to gain
		}
		// A pinned block is not room to buy.
		if s.pinnedOnDev(li) {
			restore()
			return
		}
		if s.pos > 0 && (!s.migrateKV(li, s.pos, false) || !s.migrateRec(li, false)) {
			restore()
			return
		}
		budget -= cost
		s.shrinkOnDev(li)
		s.ld.ReleaseLayers(li, li+1)
	}
}

// streamForHead streams the last resident mixture block on the card for the
// head (restream): its base stays, its routed experts are paged per
// token, while what a token reads of them costs less than what is left of
// budget, the head's read at home (placeHead). It reports the block, or false
// where none is left to stream or the device takes it neither way.
func (s *Instance) streamForHead(budget *uint64) (int, bool) {
	li := s.residentMixtureBelow(s.hi)
	if li < 0 || s.m.ExpertReadBytes(li) > *budget {
		return 0, false
	}
	if !s.streamResident(li) {
		return 0, false
	}
	*budget -= s.m.ExpertReadBytes(li)
	return li, true
}

// residentMixtureBelow is the highest block under hi on the card resident
// with a routed bank, not pinned and held by no other session, -1 for none
// or where that block holds no bank.
func (s *Instance) residentMixtureBelow(hi int) int {
	for li := hi - 1; li >= s.lo; li-- {
		if !s.devAt(li) || !s.c.MoEAt(li) || s.streamedAt(li) || s.pinnedOnDev(li) || s.heldBeside(li) {
			continue
		}
		if _, bank := s.m.BlockBytes(li); bank == 0 {
			return -1
		}
		return li
	}
	return -1
}

// streamResident offers resident block li again with its experts paged
// (restream): its base stays on the card, its routed experts are paged per
// token. With no history yet to carry: a block given back mid-sequence takes
// its history home first. It reports false, the block resident again, where the device
// takes it neither way.
func (s *Instance) streamResident(li int) bool {
	if s.pos > 0 {
		return false
	}
	return s.restream(li)
}

// streamForHistory streams the highest resident mixture block on the card
// for the history the next step writes (relocateUntil), its own history
// carried home before its weights go and back once they are placed again. It
// reports whether a block moved: streamed, or sent to the CPU where the card
// took it back neither way or without its history.
func (s *Instance) streamForHistory() bool {
	li := s.residentMixtureBelow(s.hi)
	if li < 0 || !s.migrateKV(li, s.pos, false) || !s.migrateRec(li, false) {
		return false
	}
	streamed := s.restream(li)
	if !s.devAt(li) || !s.migrateKV(li, s.pos, true) || !s.migrateRec(li, true) {
		s.relocateOff(li)
		return true
	}
	return streamed
}

// heldBeside says a session other than the bound one holds block li on the
// device. The card keeps one copy of a block for every session that runs it
// (its release leaves the block to the others), so re-placing it streamed
// through this session's view frees nothing and leaves the others on the
// resident copy, while the block is marked streamed for every later
// placement.
func (s *Instance) heldBeside(li int) bool {
	if s.holdsOnDev(s.own, li) {
		return true
	}
	for _, o := range s.hist {
		if s.holdsOnDev(o, li) {
			return true
		}
	}
	return false
}

// holdsOnDev says o, not the bound session, holds block li on the device.
func (s *Instance) holdsOnDev(o *Session, li int) bool {
	return o != nil && o != s.Session && o.ld != nil && li < len(o.held) && o.held[li].route == routeView
}

// restream is streamResident with any history the block holds already
// carried: the block offered again with its experts paged
// (nn.LayerPlan.PageExperts), or resident again where the device takes it
// neither way.
func (s *Instance) restream(li int) bool {
	if !s.pageable(li) {
		return false
	}
	s.releaseForm(li)
	s.unmarkOnDev(li)
	s.markStreamed(li, true)
	if s.offerAgain(li) {
		return true
	}
	s.unstream(li)
	return false
}

// pageable says block li may have its experts paged by use rate: a mixture
// with a routed bank and more experts than a token selects, on a device
// that pages them (nn.PagePlanner), where neither the caller nor a placement
// names where its experts run and the caller did not hold mixtures whole
// (WithExpertPages).
func (s *Instance) pageable(li int) bool {
	if _, ok := s.ldCand.(nn.PagePlanner); !ok || s.opt.noExpertPages || s.opt.experts != "" {
		return false
	}
	c := s.c
	if !c.MoEAt(li) || c.NExpertUsed < 1 || c.NExpert <= c.NExpertUsed {
		return false
	}
	if pl, named := s.placeOf(li); named && (pl.Experts != "" || onCPU(pl.On)) {
		return false
	}
	_, bank := s.m.BlockBytes(li)
	return bank > 0
}

// pagesExpertsAt is what block li's offer says of its experts
// (nn.LayerPlan.PageExperts): paged where the caller or the block's
// placement sends them to the card, or where the instance's page placement
// paged them.
func (s *Instance) pagesExpertsAt(li int) bool {
	if !s.c.MoEAt(li) {
		return false
	}
	where := s.opt.experts
	if pl, named := s.placeOf(li); named && pl.Experts != "" {
		where = pl.Experts
	}
	switch {
	case where == "card":
		return true
	case where != "":
		return false
	}
	return s.streamedAt(li)
}

// streamByRate places the range's pages by use rate. Where the devices
// cannot hold every block whole (nn.PagePlanner), the pages every token
// reads take the room first -- the dense blocks, the mixtures' bases, the
// head -- and every mixture block streams its routed experts through the
// card's one page space, which takes what they leave: a block resident
// whole holds its experts as a static set, and the experts' order among
// themselves is the space's, least recently used. A placement that names
// devices or where experts run keeps its own; a block another instance
// already holds is where it is.
func (s *Instance) streamByRate(pp nn.PagePlanner, lo, hi int) {
	if s.opt.place != nil || s.opt.experts != "" || s.opt.noExpertPages || s.pos > 0 {
		return
	}
	bh, _ := s.ldCand.(nn.BlockHolder)
	held := func(li int) bool { return s.devAt(li) || bh != nil && bh.HoldsBlock(li) }
	var blocks []uint64
	var experts uint64
	for li := lo; li < hi; li++ {
		if held(li) {
			continue
		}
		total, bank := s.m.BlockBytes(li)
		blocks = append(blocks, total)
		experts += bank
	}
	if experts == 0 || pp.PlanPages(blocks) {
		return
	}
	for li := lo; li < hi; li++ {
		if !held(li) && s.pageable(li) {
			s.markStreamed(li, true)
		}
	}
}

// rateFirst is streamByRate where the room was misjudged: a mixture block
// refused whole is offered again with its experts paged, and once a block
// of the range pages its experts the devices did not hold every block
// whole, so every mixture block still resident whole pages its experts
// too, the highest first, and a block left off them is offered again in
// the room that made. Under a placement that names devices only the refused
// ones are offered again.
func (s *Instance) rateFirst(hi int) {
	if s.opt.experts != "" || s.pos > 0 {
		return
	}
	s.offerPaged(hi, false)
	streams := false
	for li := s.lo; li < hi; li++ {
		streams = streams || s.devAt(li) && s.streamedAt(li)
	}
	if !streams || s.opt.place != nil {
		return
	}
	moved := false
	for {
		lj := s.residentMixtureBelow(hi)
		if lj < 0 || !s.streamResident(lj) {
			break
		}
		moved = true
	}
	if moved {
		s.offerPaged(hi, true)
	}
}

// offerPaged offers the range's blocks left off the devices again, a
// mixture's with its experts paged (pageable): where one was refused whole,
// or where again says the room changed. A mixture placed neither way loses
// the mark.
func (s *Instance) offerPaged(hi int, again bool) {
	var marked []int
	off := false
	for li := s.lo; li < hi; li++ {
		if s.devAt(li) {
			continue
		}
		off = true
		if s.pageable(li) && !s.streamedAt(li) {
			marked = append(marked, li)
			s.markStreamed(li, true)
		}
	}
	if off && (again || len(marked) > 0) {
		s.offerRange(s.lo, hi)
	}
	for _, li := range marked {
		if !s.devAt(li) {
			s.markStreamed(li, false)
		}
	}
}

// residentAgain puts the blocks streamResident streamed back resident, what
// they were streamed for not having fitted.
func (s *Instance) residentAgain(streamed []int) {
	for _, li := range slices.Backward(streamed) {
		s.releaseForm(li)
		s.unmarkOnDev(li)
		s.unstream(li)
	}
}

// releaseForm gives block li back to be offered again at once in another
// form, its code going with it (nn.FormReleaser): kept, the form it leaves
// holds room beside the one it takes (TestAMixtureBlockStreamsTheBlocksBelowIt).
func (s *Instance) releaseForm(li int) {
	if fr, ok := s.ld.(nn.FormReleaser); ok {
		fr.ReleaseForms(li, li+1)
		return
	}
	s.ld.ReleaseLayers(li, li+1)
}

// unstream takes block li's stream mark off and offers it resident.
func (s *Instance) unstream(li int) {
	s.markStreamed(li, false)
	s.offerAgain(li)
}

// offerAgain offers block li to the device as placement does, and marks it
// placed where the device takes it.
func (s *Instance) offerAgain(li int) bool {
	plan, w, err := s.blockOffer(li)
	if err != nil {
		return false
	}
	took, err := s.prepOffered(s.ld, li, &plan, &w)
	if err != nil || !took {
		return false
	}
	s.markOnDev(li)
	return true
}

// markStreamed records whether placement streamed block li.
func (s *Instance) markStreamed(li int, on bool) {
	if s.streamedOn == nil {
		s.streamedOn = make([]bool, len(s.m.Layers))
	}
	s.streamedOn[li] = on
}

// streamedAt says placement streamed block li.
func (s *Instance) streamedAt(li int) bool { return li < len(s.streamedOn) && s.streamedOn[li] }

// countDevHead counts a projection a device served (devHeads, ownHeads).
func (s *Instance) countDevHead() {
	s.devHeads++
	if s.headOwn {
		s.ownHeads++
	}
}

// newHead is the output projection as a device takes it.
func (s *Instance) newHead() *nn.Head {
	c := s.c
	f := s.m.FrontGraphs()
	head, hidden, li := s.ownHead()
	s.headOwn = li >= 0
	h := &nn.Head{Model: s.m.Id, File: s.m.Container, Graph: head, HiddenGraph: hidden, Sample: f.CpuSample, SampleWalk: f.CpuWalk, PickGraph: f.Pick, PickHead: f.PickHead, Embed: f.Embed, Vectors: s.headVectors(), W: model.Wt(*s.outW), Logits: s.logits,
		Embeds: c.TiedEmbd, NoCPU: !s.listed(routeLanes)}
	h.Draws = [nn.DrawForms]*graph.Graph{nn.DrawWalk: f.CpuWalk, nn.DrawRow: f.RowWalk, nn.DrawCut: f.RowWalk}
	if p := s.opt.place; p != nil && p.Head != nil {
		h.Stream = p.Head.Stream
	}
	if !c.TiedEmbd && s.dense.Embd.E != nil {
		h.TokEmbd = model.Wt(s.dense.Embd)
	}
	if s.dense.PosEmbd.E != nil {
		h.PosEmbd = model.Wt(s.dense.PosEmbd)
	}
	h.Streams = s.streamsPart(f.Embed, -1)
	// From the instance's own blocks: a draft's are past the trunk's.
	for li := s.lo; li < s.hi; li++ {
		if p := s.planFor(li); p.HomeGeom() {
			h.Plan = p
			break
		}
	}
	if c.Streams() > 1 {
		h.Mix = s.streamsPart(head, li)
	}
	return h
}

// headVectors is the model's vectors outside its blocks, the norm this
// instance projects through under the output norm's role.
func (s *Instance) headVectors() []nn.RoleVector {
	vs := make([]nn.RoleVector, 0, len(s.m.Vecs)+1)
	for _, v := range s.m.Vecs {
		if v.Role != jlm.RoleOutputNorm {
			vs = append(vs, v)
		}
	}
	if s.outNorm != nil {
		vs = append(vs, nn.RoleVector{Role: jlm.RoleOutputNorm, V: s.outNorm})
	}
	return vs
}

// placeHeadOn puts the projection on the named device, as WithPlacement asks.
func (s *Instance) placeHeadOn(name string) bool {
	po, ok := s.ld.(nn.NamedDevice)
	if !ok {
		s.placeErr = fmt.Errorf("model: the placement names %q for the head, and this "+
			"device cannot place it by name", name)
		return false
	}
	h := s.newHead()
	took, err := po.PrepHeadOn(name, h)
	if err != nil {
		s.placeErr = err
		return false
	}
	if took {
		s.head, s.headReady = h, h
	}
	return took
}

// layerWeightsAt gathers a block's tensors by role as a device wants them,
// from l, a copy of the block bound at a device's frames, and banks, its
// routed banks over the same frames (nil: the banks l binds), into vecs and
// mats; half leaves the banks and the router out. It sets no callback -- the
// caller does, because they call back into here. It is shared by the offer and by every device
// page-in, which must agree.
func layerWeightsAt(l *model.Layer, banks *[3]nn.Weight, half bool, vecs *[]nn.RoleVector, mats *[]nn.RoleWeight) nn.LayerWeights {
	*vecs = l.Vectors((*vecs)[:0])
	ms := (*mats)[:0]
	for _, m := range l.Mats {
		x := model.Wt(*m.T)
		if banks != nil && jlm.ExpertBank(m.Role) {
			x = banks[m.Role-jlm.RoleExpGateBank]
		}
		if half && (jlm.ExpertBank(m.Role) || m.Role == jlm.RoleRouter) {
			continue
		}
		ms = append(ms, nn.RoleWeight{Role: m.Role, W: x})
	}
	*mats = ms
	return nn.LayerWeights{Vectors: *vecs, Mats: ms}
}

// offer is block li as a card is offered it: a copy of the block of its
// own, bound at the frames of the card it is offered to (Bind) and read into
// them (Ensure), so the card reads the file into its memory, not the CPU
// device's, and no binding the CPU device runs moves. The card serialises
// its calls on one block; the copy is taken from the instance's under bind.
type offer struct {
	s      *Instance
	li     int
	l      model.Layer
	cloned bool
	// half is an offer of the block's first half (cutBlock): its banks and
	// router are the CPU device's, never read for the card.
	half bool
	// banks is the routed banks' Weights over bankFr (model.Model.BankWeight),
	// built at the first gather over those frames and kept.
	banks  [3]nn.Weight
	bankFr *jlm.Frames
	// vecs and mats are the block's tensors by role (layerWeightsAt),
	// refilled in place at every gather.
	vecs []nn.RoleVector
	mats []nn.RoleWeight
}

// offerWeights is block li's weights as a card is offered them: the
// callbacks of an offer of its own. bind false leaves Bind out, for a block
// the card already holds and reads nothing of.
func (s *Instance) offerWeights(li int, bind bool) nn.LayerWeights {
	o := &offer{s: s, li: li}
	w := nn.LayerWeights{Ensure: o.ensure, EnsureExperts: o.ensureSelected,
		PrefetchExperts: o.prefetch, SpeculateExperts: o.speculate, ExpertUses: s.hot.layer(li)}
	if bind {
		w.Bind = o.bind
	}
	return w
}

func (o *offer) layer() *model.Layer {
	if !o.cloned {
		o.s.bind.Lock()
		o.s.layer(o.li).CloneTo(&o.l)
		o.s.bind.Unlock()
		o.cloned = true
	}
	return &o.l
}

// halfWeights is block li's weights as a card is offered its first half
// (offerCut): bound and read as offerWeights', the banks and the router left
// out, and no expert read asked for.
func (s *Instance) halfWeights(li int) nn.LayerWeights {
	o := &offer{s: s, li: li, half: true}
	return nn.LayerWeights{Ensure: o.ensure, Bind: o.bind}
}

// gather points dst at the copy's spans in fr, keeping dst's callbacks: a
// callback missed here is cleared by the first Ensure (a missed
// PrefetchExperts disables the streamed read/upload pipeline).
func (o *offer) gather(dst *nn.LayerWeights, fr *jlm.Frames) {
	if o.bankFr != fr && !o.half {
		m, l := o.s.m, &o.l
		o.banks = [3]nn.Weight{m.BankWeight(fr, l.Gate), m.BankWeight(fr, l.Up), m.BankWeight(fr, l.Down)}
		o.bankFr = fr
	}
	w := layerWeightsAt(&o.l, &o.banks, o.half, &o.vecs, &o.mats)
	w.Bind, w.Ensure, w.EnsureExperts = dst.Bind, dst.Ensure, dst.EnsureExperts
	w.PrefetchExperts, w.SpeculateExperts = dst.PrefetchExperts, dst.SpeculateExperts
	w.ExpertUses = dst.ExpertUses
	*dst = w
}

// bind is nn.LayerWeights.Bind: the block's frame in fr claimed, the copy
// bound at it, nothing read.
func (o *offer) bind(dst *nn.LayerWeights, fr *jlm.Frames) error {
	if err := o.s.m.BindBlock(fr, o.li, o.layer()); err != nil {
		return err
	}
	o.gather(dst, fr)
	return nil
}

// ensure is nn.LayerWeights.Ensure: the block read into fr, its routed bank
// with it (a card is handed the whole bank and cannot come back for an
// expert), and dst re-pointed at where the bytes are now -- a frame is
// reused, so slices kept from admission would read whichever block landed
// in it last.
func (o *offer) ensure(dst *nn.LayerWeights, fr *jlm.Frames) error {
	s := o.s
	if err := s.m.PageIn(fr, o.li, o.layer()); err != nil {
		return err
	}
	if s.c.MoE() && !o.half {
		if err := s.m.EnsureBlockExperts(fr, o.li); err != nil {
			return err
		}
	}
	o.gather(dst, fr)
	return nil
}

// ensureSelected is ensure narrowed to the routed sheets sel: a placed
// block's own weights are on the card, so only they are read
// (model.Model.PageInSelected). See nn.LayerWeights.EnsureExperts.
func (o *offer) ensureSelected(dst *nn.LayerWeights, sel []uint32, fr *jlm.Frames) error {
	s := o.s
	var err error
	if s.c.MoE() {
		err = s.m.PageInSelected(fr, o.li, sel, o.layer())
	} else {
		err = s.m.PageIn(fr, o.li, o.layer())
	}
	if err != nil {
		return err
	}
	o.gather(dst, fr)
	return nil
}

// prefetch is ensureSelected's read and nothing else, for a card that wants
// the next group of sheets on their way while it uploads the last. It binds
// nothing, so it is safe beside the card's use of the copy's spans.
func (o *offer) prefetch(sel []uint32, fr *jlm.Frames) error {
	if !o.s.c.MoE() {
		return nil
	}
	return o.s.m.EnsureBlockSelected(fr, o.li, sel, false)
}

// speculate is the guess half of the read service for the block: the sheets
// the previous block predicted, read in the background into fr and never
// waited for (jlm.Frames.Speculate).
func (o *offer) speculate(sel []uint32, fr *jlm.Frames) {
	if o.s.c.MoE() {
		o.s.m.SpeculateExperts(fr, o.li, sel)
	}
}

// offerRange offers blocks [lo, hi) to the device in order. A declined block
// stays on the CPU device and the rest are still offered (placement is a set;
// see Instance.at); the seam is the prefix of what was accepted. A tier that cannot run a
// block says so by name through DeclinePlan.
func (s *Instance) offerRange(lo, hi int) {
	ld := s.ldCand
	if ld == nil {
		return
	}
	// Offers go through this instance's own view (gpu.GPU.Attach), which makes it
	// the device's current session: an offer is where a block takes the session's
	// history (KV pages, a linear block's recurrent state), filed under whichever
	// session is current. Offered through the shared tier, a block took it for
	// the last session to make any call -- with two instances placing at once, the
	// other one -- and this instance's first token found no recurrent state and
	// demoted every block to the host.
	adm := s.ld
	if adm == nil {
		adm = ld
	}
	// Each placed block gives its host pages back and the next block's land
	// in the same frames; once the range is offered nothing will take the rest,
	// so they go back to the OS (jlm.File.TrimFree).
	defer s.fr.TrimFree()
	// A group the device took part of (a decline mid-group) comes home whole.
	defer s.fixKVGroups()
	c := s.c
	warmed := false
	for li := lo; li < hi; li++ {
		// A block already on a device keeps its place: offering it again
		// would read its page for nothing and prepare it a second time.
		if s.devAt(li) {
			continue
		}
		// A block that runs as one form over its own rows is offered as that
		// form (offerForm).
		if s.formOf(li) >= 0 {
			s.offerForm(li, adm)
			continue
		}
		// A block of a KV-sharing group is offered only with the rest of its
		// group: a source and its readers share one history, so they are
		// placed together or not at all (fixKVGroups).
		if !s.kvGroupOffered(li, lo, hi) {
			continue
		}
		// A block the placement keeps on the host is not offered: while the
		// placement is applied, and afterwards too when it is pinned.
		place, named := s.placeOf(li)
		if named && onCPU(place.On) && (s.placing || place.Pin) {
			continue
		}
		// The block is read here, for the device, and its host page released
		// once it is on the card: one block in flight, not the whole model.
		// Where the block's routed experts run, when a placement or the caller
		// says: set before the size check, so a block placed with its experts
		// off the card is not refused for a bank it will not hold.
		where := s.opt.experts
		if named && place.Experts != "" {
			where = place.Experts
		}
		// A block whose experts the placement keeps on the CPU device goes to
		// the card cut at them: the rest of the block there, the experts
		// here (offerCut).
		if c.MoEAt(li) && expertsOnCPU(where) && !(named && onCPU(place.On)) {
			took, err := s.offerCut(adm, li)
			if err != nil {
				s.placeErr = err
				return
			}
			if !took {
				s.noteDecline(fmt.Sprintf("the device declined block %d's half beside its routed experts, which the placement keeps on the CPU device", li))
				s.refuse(li, roomCause(adm))
				continue
			}
			s.releasePlacedPage(ld, li)
			continue
		}
		// The same for a size no device can hold: a mixture block with its
		// bank can be bigger than a card, and reading it to learn that cost
		// minutes a block on a model that size. Its pages are its base and
		// its experts': one whose whole is above every budget pages its
		// experts where its base fits (pages by use rate). A placement that
		// keeps the block home is honoured above, and the caller can hold
		// mixtures whole (WithExpertPages).
		if d, ok := ld.(nn.SizeDecliner); ok && !(named && place.Stream) {
			total, bank := s.m.BlockBytes(li)
			paged := s.pagesExpertsAt(li)
			if paged {
				total -= bank
			}
			if why := d.DeclineSize(li, total, bank); why != "" {
				if paged || !s.pageable(li) || d.DeclineSize(li, total-bank, bank) != "" {
					s.noteDecline(why)
					continue
				}
				s.markStreamed(li, true)
			}
		}
		// A block another session placed is shared: the device keeps the
		// weights and reads none of these, and the host page may have been
		// given back after the first upload (nn.HostPageReleaser). Reading it
		// again cost every new session the whole model from disk -- most of a
		// 1B model's time to first token on a 4 GB card (placement.md,
		// "Measurements once cited in engine/model's comments").
		if bh, ok := ld.(nn.BlockHolder); ok && !named && bh.HoldsBlock(li) && s.heldOnOffer(adm, li) {
			w := s.offerWeights(li, false)
			plan := *s.planFor(li)
			took, err := s.prepOffered(adm, li, &plan, &w)
			if err != nil {
				s.placeErr = err
				return
			}
			if took {
				s.markOnDev(li)
				continue
			}
		}
		s.offersRead++
		plan, w, err := s.blockOffer(li)
		if err != nil {
			return
		}
		took := false
		if named && !onCPU(place.On) && s.placing {
			po, ok := adm.(nn.NamedDevice)
			if !ok {
				s.placeErr = fmt.Errorf("model: the placement names %q for block %d, and this "+
					"device cannot place a block by name", place.On, li)
				return
			}
			// Marked before the offer: admission is where a streamed block
			// that does not fit pages others out instead of being declined.
			// The named device alone: the others may hold the block for
			// another instance, under its own mark.
			if err := po.StreamOn(place.On, li, place.Stream); err != nil {
				s.placeErr = err
				return
			}
			var err error
			if took, err = po.PrepLayerOn(place.On, li, &plan, &w); err != nil {
				s.placeErr = err
				return
			}
			if !took && !s.opt.place.Strict {
				// The device's own reason: a named block that does not fit
				// says what did not.
				why := ""
				if er, ok := ld.(nn.ErrReporter); ok && er.Err() != "" {
					why = " (" + er.Err() + ")"
				}
				s.noteDecline(fmt.Sprintf("%s declined block %d, which the placement names%s; "+
					"the engine placed it instead", place.On, li, why))
				po.Stream(li, place.Stream)
				took = adm.PrepLayer(li, &plan, &w)
			}
		} else if took, err = s.prepOffered(adm, li, &plan, &w); err != nil {
			s.placeErr = err
			return
		}
		if !took {
			// Refused after seeing the weights. The device's own reason when it
			// gives one -- a kernel gap reported as the budget sends a caller
			// shopping for memory it does not need -- and the likeliest one
			// when it does not.
			why := "usually the budget (a placement that streams it, Place.Stream or " +
				"-placement N=DEV~, swaps it through the device instead of leaving it " +
				"on the host); a refusal the PLAN can answer is reported by name above"
			if er, ok := ld.(nn.ErrReporter); ok && er.Err() != "" {
				why = er.Err()
			}
			s.noteDecline("the device refused the block after reading its weights: " + why)
			s.refuse(li, roomCause(adm))
			// Continue, not return: a decline says nothing about the next
			// block.
			continue
		}
		s.markOnDev(li)
		s.releasePlacedPage(ld, li)
		if !warmed {
			warmed = true
			s.warmCode(adm, li, hi)
		}
	}
}

// warmCode has the device compose the code of every block of (li, hi) side by
// side (nn.CodeWarmer), once block li is placed, and beside them the forms of
// the parts over rows that feed, read or follow a block of [li, hi): the
// blocks offered after it, and the parts placeRows forms once they are
// placed, meet their forms made.
func (s *Instance) warmCode(d nn.LayerDevice, li, hi int) {
	w, ok := d.(nn.CodeWarmer)
	if !ok || li >= hi {
		return
	}
	lis := make([]int, 0, hi-li-1)
	ps := make([]*nn.LayerPlan, 0, hi-li-1)
	for b := li + 1; b < hi; b++ {
		if !s.devAt(b) {
			lis, ps = append(lis, b), append(ps, s.planFor(b))
		}
	}
	rows := s.rowsToWarm(li, hi)
	if len(lis) > 0 || len(rows) > 0 {
		w.WarmCode(lis, ps, rows)
	}
}

// offerNamed offers the blocks of [lo, hi) a placement names a device for
// before any other: they are the caller's, and a block the engine places
// first takes room a named one needs -- a streamed block's slot taken by
// resident blocks the engine chose, and the block the caller streamed
// declined for it.
func (s *Instance) offerNamed(lo, hi int) {
	if s.opt.place == nil {
		return
	}
	// In runs, as offerRange offers: a run's first placed block warms the
	// code of the rest.
	onDev := func(li int) bool {
		place, named := s.placeOf(li)
		return named && !onCPU(place.On)
	}
	for li := lo; li < hi && s.placeErr == nil; {
		if !onDev(li) {
			li++
			continue
		}
		end := li + 1
		for end < hi && onDev(end) {
			end++
		}
		s.offerRange(li, end)
		li = end
	}
}

// offerHeld offers runs side by side under the hold BeginRuns took, and
// is what each run left to offer one block at a time.
func (s *Instance) offerHeld(rp nn.RunPlacer, runs [][2]int) []int {
	defer rp.EndRuns()
	left := make([]int, len(runs))
	for i, r := range runs {
		left[i] = s.plainUpTo(r[0], r[1])
	}
	var wg sync.WaitGroup
	for i, r := range runs {
		wg.Go(func() { left[i] = s.offerRun(r[0], left[i]) })
	}
	wg.Wait()
	return left
}

// offerRuns is offerRange for a placement whose device places the runs its
// plan steers to each of its cards side by side (nn.RunPlacer): the blocks
// are offered one at a time until the plan exists (the device prices it on
// the first blocks it takes), then each card's run from a goroutine of its
// own, and last, one at a time, whatever a run left: a block its card
// declined and the rest of that run, a block no plain offer places.
// Offered one card after another, each card's placement waited for the
// last's, though nothing a card does at a placement reads another's.
func (s *Instance) offerRuns(lo, hi int) {
	// The blocks that run as one form over their rows are offered one at a
	// time after the runs before them (offerForm).
	if f := s.formsFrom(lo, hi); f < hi {
		s.offerRuns(lo, f)
		s.offerRange(f, hi)
		return
	}
	rp, ok := s.ld.(nn.RunPlacer)
	if !ok || s.opt.oneCardAtATime || s.opt.place != nil || s.offerOn != "" || s.spilling != 0 || s.readsAcross ||
		expertsOnCPU(s.opt.experts) || s.pos > 0 {
		s.offerRange(lo, hi)
		return
	}
	li := lo
	var runs [][2]int
	for ; li < hi && s.placeErr == nil; li++ {
		if runs = rp.PlannedRuns(li, hi); runs != nil || li-lo >= planProbe {
			break
		}
		s.offerRange(li, li+1)
	}
	if runs == nil || s.placeErr != nil || !rp.BeginRuns(s.plan.Model) {
		s.offerRange(li, hi)
		return
	}
	left := s.offerHeld(rp, runs)
	from := hi
	for i, r := range runs {
		if left[i] < r[1] {
			from = min(from, left[i])
		}
	}
	s.offerRange(from, hi)
}

// RunsPlaced is how many blocks the placements' runs placed (offerRuns),
// and the most of their offers that were ever in flight at once.
func (s *Instance) RunsPlaced() (blocks, peak int) {
	s.runMu.Lock()
	defer s.runMu.Unlock()
	return s.runBlocks, s.runPeak
}

// planProbe is how many blocks offerRuns offers one at a time waiting for
// the plan: the tier prices it on its second block (gpu.GPU.prepLayer).
const planProbe = 3

// plainUpTo is the first block of [lo, hi) whose offer is not a plain one
// (offerRange's held and size-declined paths), hi where none is: asked
// before the runs start, as each asks every card's state.
func (s *Instance) plainUpTo(lo, hi int) int {
	ld := s.ldCand
	for li := lo; li < hi; li++ {
		if s.devAt(li) {
			continue
		}
		if d, ok := ld.(nn.SizeDecliner); ok {
			total, bank := s.m.BlockBytes(li)
			if s.pagesExpertsAt(li) {
				total -= bank
			}
			if d.DeclineSize(li, total, bank) != "" {
				return li
			}
		}
		if bh, ok := ld.(nn.BlockHolder); ok && bh.HoldsBlock(li) {
			return li
		}
	}
	return hi
}

// offerRun offers blocks [lo, hi) of a run, each plain (plainUpTo), to the
// device its plan steers them to, beside the other runs (offerRuns), and
// returns the first block the device declined, hi where it took them all.
// Everything from there is offered again one at a time.
func (s *Instance) offerRun(lo, hi int) int {
	ld := s.ldCand
	for li := lo; li < hi; li++ {
		if s.devAt(li) {
			continue
		}
		plan, w, err := s.blockOffer(li)
		if err != nil {
			return li
		}
		n := int(s.runsIn.Add(1))
		took := s.ld.PrepLayer(li, &plan, &w)
		s.runsIn.Add(-1)
		s.runMu.Lock()
		s.runPeak = max(s.runPeak, n)
		if took {
			s.runBlocks++
			s.markOnDev(li)
		}
		s.runMu.Unlock()
		if !took {
			return li
		}
		s.releasePlacedPage(ld, li)
	}
	return hi
}

// refuse records block li as declined at the attach for a reason room does
// not answer, where room says the decline was not for room: settleDeclined
// owes the card no such block.
func (s *Instance) refuse(li int, room bool) {
	if room || !s.attaching {
		return
	}
	if s.refused == nil {
		s.refused = make([]bool, len(s.m.Layers))
	}
	s.refused[li] = true
}

// roomCause reports that d's last refusal was for room.
func roomCause(d nn.LayerDevice) bool {
	c, ok := d.(nn.CauseReporter)
	return ok && c.ErrCause() == nn.FailRoom
}

// prepOffered offers block li to the device MoveBlocks names (offerOn), or to
// the tier's choice when it names none.
func (s *Instance) prepOffered(adm nn.LayerDevice, li int, plan *nn.LayerPlan, w *nn.LayerWeights) (bool, error) {
	if s.offerOn == "" {
		return adm.PrepLayer(li, plan, w), nil
	}
	po, ok := adm.(nn.NamedDevice)
	if !ok {
		return false, fmt.Errorf("model: block %d is moved to %q by name, and this device "+
			"cannot place a block by name", li, s.offerOn)
	}
	return po.PrepLayerOn(s.offerOn, li, plan, w)
}

// heldOnOffer reports whether a block another session holds is where offerOn
// asks for it. A held block is attached where it is, so one held elsewhere is
// offered to offerOn whole, and the tier says why it cannot move. A spilling
// block goes to a card after the one holding it, so it is offered whole.
func (s *Instance) heldOnOffer(adm nn.LayerDevice, li int) bool {
	if s.spilling == li+1 {
		return false
	}
	if s.offerOn == "" {
		return true
	}
	nd, ok := adm.(nn.NamedDevice)
	if !ok {
		return false
	}
	at, ok := nd.DeviceOf(li)
	return ok && at == nn.DeviceName(s.offerOn)
}

// releasePlacedPage gives back the host page of block li once a device holds
// it, or tells the devices to drop their lone-matvec copies of a page that
// stays. offerRange and MoveBlocks share it.
func (s *Instance) releasePlacedPage(ld nn.LayerDevice, li int) {
	l := s.layer(li)
	// The block is on the card, so the host gives up its page; pageIn
	// re-reads it if the seam later moves the block back. Asked, not
	// assumed: a unified device's buffers alias host memory.
	// A prediction block's page goes too where its entry runs beside it on
	// the device (entryOnDevice); where it does not, the entry runs on the
	// CPU device every draft step (Speculator.draftRows) and the page stays,
	// as re-reading it would cost a block of I/O a step.
	if r, ok := ld.(nn.HostPageReleaser); ok && r.ReleasesHostPage(li) && (l.Mtp == nil || s.entryOnDevice(li)) {
		// Under bind, as pageIn binds: a move's staging may be binding this
		// block's spans while the instance places it. The page itself stays
		// while another instance runs the block from host memory (Keep): it
		// faults the block in once and then reads its spans unlocked through
		// every matvec of the block.
		keep := false
		if eh, ok := ld.(nn.ExpertHolder); ok {
			keep = !eh.HoldsExperts(li)
		}
		s.bind.Lock()
		model.ReleaseLayer(s.fr, li, l, keep)
		s.bind.Unlock()
	}
}

// blockOffer reads block li's page and gathers what a device is offered for
// it: the block's plan and its weights with every callback. offerRange and
// MoveBlocks share it, so a block moved between devices is offered exactly as
// a placement offers it.
func (s *Instance) blockOffer(li int) (nn.LayerPlan, nn.LayerWeights, error) {
	w, err := s.blockWeights(li)
	if err != nil {
		return nn.LayerPlan{}, nn.LayerWeights{}, err
	}
	// The block is offered and the device decides (PrepLayer). Wq carries
	// the fused q|k|v projection for a linear block. planFor, not s.plan:
	// it adds what this block is (its kind, sinks, mixture biases).
	return *s.planFor(li), w, nil
}

// blockWeights is blockOffer's weights: an offer of block li with every
// callback set, the card binding it at its own frames before it decides
// (nn.LayerWeights.Bind) and reading them once it admits. Nothing is read
// here: the bytes are the card's to read, into its memory. It reads the
// model and nothing of the instance's placement, so a move's staging runs it
// beside the instance's own tokens (PendingMove).
func (s *Instance) blockWeights(li int) (nn.LayerWeights, error) {
	if err := s.heldErr(li); err != nil {
		return nn.LayerWeights{}, err
	}
	return s.offerWeights(li, true), nil
}

// planHistory is the history a placement of blocks [0,hi) must leave room for
// beside their weights (nn.BlockPlanner): what this instance's context will
// hold on its attention blocks, counted as K and V (MLA's latent row) of
// float32 or of the instance's typed history, which a card holds as the
// type's bytes. A recurrent block's state is fixed and small.
func (s *Instance) planHistory(hi int) uint64 {
	c := s.c
	row := func(w int) uint64 {
		if f := s.kvFmt; f.Quantized() || f == nn.KVBF16 {
			return uint64(nn.KVRowBytes(f, w))
		}
		return uint64(w) * 4
	}
	hdK, hdV := c.AttnWidths()
	perPos := uint64(c.NKVHead) * (row(hdK) + row(hdV))
	if c.KVLoraRank != 0 {
		perPos = row(c.KVDim())
	}
	var n uint64
	for li := 0; li < hi; li++ {
		if c.LayerKind(li).Attends() && !s.callOnly(li) {
			n++
		}
	}
	return n * perPos * uint64(s.maxSeq)
}

// planHead is what the output projection takes on the device that holds it
// (nn.BlockPlanner): its matrix, and the input rows' tables it gathers there
// where the model gathers them on a device (devTier.embedNeed), the streams'
// expansion and per-layer input tables among them.
func (s *Instance) planHead() uint64 {
	n := s.m.HeadReadBytes()
	e := s.m.FrontGraphs().Embed
	if e == nil {
		return n
	}
	if !s.c.TiedEmbd {
		n += model.TensorBytes(s.dense.Embd)
	}
	if p := s.streamsPart(e, -1); p != nil {
		for _, w := range p.Weights {
			n += model.WeightBytes(w)
		}
	}
	return n + model.TensorBytes(s.dense.PosEmbd)
}

// plan is what every block of the geometry shares, as a device is offered
// them: its widths, its context, its rotary tables and windows. Whose blocks
// they are, the file and the frames are the instance's (SetDeviceLayers).
func (v blockGeom) plan() nn.LayerPlan {
	c := v.c
	return nn.LayerPlan{
		NEmbd: c.NEmbd, NHead: c.NHead, NKVHead: c.NKVHead, HeadDim: c.HeadDim,
		NRot: c.NRot, NFFN: c.NFFN, MaxSeq: v.deviceSeq(), Vocab: c.NVocab,
		RMSEps: c.RMSEps, RopeBase: c.RopeBase, RopeNeox: c.RopeNeox,
		// The folded constants the host's rotary kernel reads, each table's,
		// so the device builds its own and the two tiers agree by
		// construction.
		RopeTabs: v.ropeTabs(),
		// The tables as the front end states them, for a device that
		// serves them (front.go).
		Tables:     v.tableGraphs(),
		GridPlanes: v.gridPlanes(),
		RopeMarks:  v.marksCap(),
		Rotaries:   v.rotaries(),
		RopePairs:  c.RopePairs,
		// The sliding window itself (TestSlidingWindowRunsOnTheDevice).
		SWAWindow: windowFor(v.wins, v.maxSeq),
		// Zero for a dense model, which is what makes every existing plan
		// unchanged.
		NExpert: c.NExpert, NExpertUsed: c.NExpertUsed,
		// The shared expert's width, which the tier checks the shared
		// expert's weights against.
		NFFNShExp: c.NFFNShExp,
		// The block's own geometry is planFor's.
		MixedGeom: c.MixedGeom(),
	}
}

// sharedPlan is a geometry's shared plan, made once.
type sharedPlan struct {
	once sync.Once
	p    nn.LayerPlan
}

// callBase is the plan every block of geometry k shares (blockGeom.plan),
// made the first time it is asked: the instance's own blocks' for k 0,
// those of input k-1 otherwise (callOf).
func (s *Instance) callBase(k int) nn.LayerPlan {
	b := &s.bases[k]
	b.once.Do(func() { b.p = s.geomOf(k).plan() })
	return b.p
}

// callOf is the geometry block li runs at, as callBase names it: 0 for the
// instance's own, 1+i for the blocks input i's rows run through.
func (s *Instance) callOf(li int) int {
	c := s.m.Cfg.Call(li)
	for i, r := range s.m.Cfg.Inputs {
		if r == c {
			return 1 + i
		}
	}
	return 0
}

// planFor is the block's plan with no weights in it: s.plan adjusted for what
// this block is. Nothing here reads the block's page, so nn.PlanDecliner can
// answer before the page-in.
func (s *Instance) planFor(li int) *nn.LayerPlan {
	c := s.m.Cfg.Call(li)
	plan := s.callBase(s.callOf(li))
	plan.Model, plan.File, plan.FrameBudget, plan.HostFrames = s.plan.Model, s.plan.File, s.plan.FrameBudget, s.plan.HostFrames
	plan.Speculates = s.plan.Speculates && s.callOf(li) == 0
	l := &s.m.Layers[li]
	// An ungated FFN has no gate tensor, which build() recorded without a
	// page-in: the entry is bound at load whether or not the block is resident.
	plan.UngatedFFN = l.Gate.E == nil && (l.Matrix(jlm.RoleRouter) == nil || l.UngatedExp)
	plan.NoFFN = l.NoFFN
	// AttnScale is carried for every architecture: it includes YaRN's
	// magnitude correction (DeepSeek), and under MLA HeadDim is the wrong
	// width to derive it from. MLA's geometry is here so a tier can decline.
	plan.AttnScale = c.AttnScale
	// The block's own attention geometry (Gemma 4's sliding layers differ
	// from its global ones), its v (no projection of its own) and its output
	// scalar.
	plan.HeadDim, plan.NKVHead, plan.NRot = c.HeadDimAt(li), c.NKVHeadAt(li), c.NRotAt(li)
	plan.NHead = c.NHeadAt(li)
	plan.PageExperts = s.pagesExpertsAt(li)
	// The block as ops, from the container: what a device serving it whole
	// forms (front.go), nil where the front end states none. Its history's
	// type is the pool's (Spec's KVRow, KVBlock and KVBF16), not the graph's.
	plan.Graph = s.m.Composing().BlockGraph(li)
	// A mixture block takes on a card the host's share of a step it splits.
	if g := s.splitGraph(li); g != nil {
		plan.Graph = g
	}
	// A marker head's blocks run in a set of their own at their geometry;
	// the trunk's are of mixed geometry only where its blocks state their
	// own.
	plan.HeadSet = c.Head != nil && li >= c.Trunk
	plan.HeadTrunk = c.Head != nil && !plan.HeadSet
	// The block the rows it runs over entered by: a device sizes a scratch
	// set per call (geoOf).
	plan.Enters = int32(s.m.EntersAt(li))
	if plan.HeadSet {
		h := c.Head
		plan.SWAWindow, plan.RMSEps = 0, h.RMSEps
		plan.RopeTabs = plan.RopeTabs[:min(len(plan.RopeTabs), 1)]
	}
	plan.MixedGeom = c.OwnGeoms() || plan.HeadSet && c.MixedGeom()
	plan.Rotary = blockRotary(plan.Rotaries, plan.Graph)
	plan.OwnGeom = c.OwnGeoms() && plan.Rotary != 0 || plan.HeadDim != c.HeadDim || plan.NKVHead != c.NKVHead || plan.NRot != c.NRot
	plan.VFromK = l.VFromK
	plan.SideW = c.SideWidth()
	plan.HistRow = historyRow(s.m.Composing(), plan.Graph)
	plan.NFFN, plan.FFNWide = c.NFFNAt(li), c.NFFNAt(li) != c.NFFN
	if c.MLA() {
		plan.KVLoraRank = c.KVLoraRank
	}
	// The mixture is a property of the block: DeepSeek's dense lead blocks
	// (Config.MoEAt) must not carry the model-wide expert counts.
	if !c.MoEAt(li) {
		plan.NExpert, plan.NExpertUsed, plan.NFFNShExp = 0, 0, 0
	}
	if c.LayerKind(li).Recurrent() {
		conv, state := s.m.Composing().BlockGraph(li).RecurrentState()
		plan.Recurrent = nn.RecurrentPlan{StateLen: state, ConvState: conv}
	}
	plan.NStreams = c.Streams()
	if s.runsWhole(li) {
		// A bidirectional decoder and an input: their blocks are non-causal
		// blocks, as an encoder's are -- the sequence (a picture's rows) one
		// call, every row over the call's rows. A window the attention
		// states with Bidir is the form's own (symmetric about each row); a
		// block whose attention reads row windows reads the call's
		// (nn.RowWindowDevice). The causal window (SWAWindow) is off: with
		// both, a 600-row sequence read NaN past the causal window's 512 rows.
		plan.NonCausal = true
		plan.Windowed = readsRowWindows(plan.Graph)
		plan.SWAWindow = 0
	}
	// What the block is composed from, for a device that composes it so.
	if s.kv != nil && (li >= s.lo && li < s.hi || s.spanBlock(li)) {
		spec := s.blockSpec(li)
		plan.Spec = &spec
	}
	return &plan
}

// runsWhole says block li runs as a non-causal block (nn.LayerPlan.NonCausal):
// its rows read the rows after them, and no later call reads its keys, so
// its call is one whole run and it keeps no history. A block whose rows are
// a span's is one where its graph does not attend causally; an encoder's, a
// token classifier's and a bidirectional decoder's read out by a head of its
// own are, each sequence one call. Another non-causal model's blocks keep a
// history and read their run as a key run.
func (s *Instance) runsWhole(li int) bool {
	if s.callOnly(li) {
		return !s.m.Composing().BlockGraph(li).AttendsCausally()
	}
	c := s.c
	return c.NonCausal && (s.m.IsEmbedding() || c.Head != nil || len(c.Labels) != 0)
}

// callOnly says no later call reads block li's keys: its rows are a span's,
// written by the call that encodes the span and read by that call alone.
func (s *Instance) callOnly(li int) bool { return s.noHistory(li) }

// callKeeps says the call's blocks keep a history a later call reads:
// they are not blocks whose keys their call alone reads (callOnly), so the
// device's history room is theirs to ask for.
func (s *Instance) callKeeps() bool { return !s.callOnly(s.lo) }

// place puts block li on route to, handing it over from the route it was on,
// and recomputes gpuLayers as the contiguous prefix on the card's route (with
// holes, "li + 1" is not a length).
func (s *Instance) place(li int, to int8) {
	if to != routeView {
		s.clearCut(li)
	}
	if from := s.blockRoutes[li]; from != to && from != slotNone {
		s.handOver(li, int(from), int(to))
	}
	s.blockRoutes[li] = to
	s.seamFrom()
}

// placeRange puts every block of the instance's range on route r, where it
// is made: the one device it holds then.
func (s *Instance) placeRange(r int8) {
	s.blockRoutes = make([]int8, len(s.m.Layers))
	for li := range s.blockRoutes {
		s.blockRoutes[li] = slotNone
		if li >= s.lo && li < s.hi || s.spanBlock(li) {
			s.blockRoutes[li] = r
		}
	}
	s.seamFrom()
}

// slotAt is the route block li runs on, slotNone for one not placed.
func (s *Instance) slotAt(li int) int8 {
	if li < 0 || li >= len(s.blockRoutes) {
		return slotNone
	}
	return s.blockRoutes[li]
}

// markOnDev records that the card accepted block li.
func (s *Instance) markOnDev(li int) { s.place(li, routeView) }

// unmarkOnDev records that block li left the card for the CPU device.
func (s *Instance) unmarkOnDev(li int) { s.place(li, routeLanes) }

// placedFrom lists the call's placed blocks at index lo and above.
func (s *Instance) placedFrom(lo int) []int {
	var out []int
	for li := lo; li < min(s.hi, len(s.blockRoutes)); li++ {
		if s.blockRoutes[li] == routeView {
			out = append(out, li)
		}
	}
	return out
}

// clearOnDev forgets the whole placement.
func (s *Instance) clearOnDev() {
	for i := range s.blockRoutes {
		if s.blockRoutes[i] == routeView {
			s.place(i, routeLanes)
		}
	}
	s.gpuLayers = s.lo
	// The census belongs to one placement: -gpu-grow and seamtune re-offer, and
	// counts that survived would report a card refusing more blocks than the
	// model has.
	s.declines = nil
}

// shrinkOnDev gives every block of the call from n up back to the host, and
// is what a caller that writes `s.gpuLayers = n` means: the seam moved down,
// so the blocks above it are no longer placed anywhere. A block at s.hi or
// past it is not under the seam and stays where it is.
func (s *Instance) shrinkOnDev(n int) {
	for i := n; i < min(s.hi, len(s.blockRoutes)); i++ {
		if s.blockRoutes[i] == routeView {
			s.place(i, routeLanes)
		}
	}
	if s.gpuLayers > n {
		s.gpuLayers = n
	}
}

// keep moves by d this instance's keep (jlm.File.Keep) on the pages of
// blocks [lo, hi), which it runs from host memory.
func (s *Instance) keep(lo, hi, d int) {
	if s.m.Container == nil {
		return
	}
	for li := lo; li < hi; li++ {
		s.fr.Keep(s.m.Container.PageOf(li), d)
	}
}

// layer is this instance's copy of block li, one of [lo, hi).
func (s *Instance) layer(li int) *model.Layer { return &s.layers[li-s.heldLo] }

// holdsBlock reports that block li is one of the blocks the instance holds.
func (s *Instance) holdsBlock(li int) bool { return li >= s.heldLo && li < s.heldLo+len(s.layers) }

// blockTop is past the last block the instance holds.
func (s *Instance) blockTop() int { return s.heldLo + len(s.layers) }

// heldErr is why block li is not one the instance holds, nil when it is.
func (s *Instance) heldErr(li int) error {
	if !s.holdsBlock(li) {
		return fmt.Errorf("engine: block %d is not one of this instance's [%d, %d)", li, s.heldLo, s.heldLo+len(s.layers))
	}
	return nil
}

// pageIn reads block li's own weights into its page and binds this
// instance's copy of the block at them (model.Model.PageIn).
func (s *Instance) pageIn(li int) (*model.Layer, error) {
	if err := s.heldErr(li); err != nil {
		return nil, err
	}
	l := s.layer(li)
	s.bind.Lock()
	defer s.bind.Unlock()
	return l, s.m.PageIn(s.fr, li, l)
}

// devAt reports whether block li runs on a device.
func (s *Instance) devAt(li int) bool { return s.slotAt(li) == routeView }

// devRuns is the placement as maximal contiguous runs, the unit
// nn.LayerDevice.Layers takes. Each run is one seam crossing (the residual goes
// up and comes back), so alternating tiers is priced rather than refused.
func (s *Instance) devRuns() [][2]int {
	var out [][2]int
	for li := 0; li < len(s.blockRoutes); {
		if s.blockRoutes[li] != routeView {
			li++
			continue
		}
		hi := li
		for hi < len(s.blockRoutes) && s.blockRoutes[hi] == routeView {
			hi++
		}
		out = append(out, [2]int{li, hi})
		li = hi
	}
	return out
}

// devCount is how many blocks a device took, which is what a caller asking
// "how much of this model is on the card" means: in an input's pass, of the
// blocks the pass runs (geo).
func (s *Instance) devCount() int {
	if s.geo != 0 {
		g := s.geomOf(s.geo)
		return s.devIn(g.lo, g.hi)
	}
	return s.devIn(s.lo, s.hi)
}

// devIn is how many of blocks [lo, hi) the card runs.
func (s *Instance) devIn(lo, hi int) int {
	n := 0
	for _, r := range s.blockRoutes[min(lo, len(s.blockRoutes)):min(hi, len(s.blockRoutes))] {
		if r == routeView {
			n++
		}
	}
	return n
}

// prepDeviceRange grows the device's prefix to n blocks. A binary16 history
// travels widened, as SetDeviceLayers' does (moveKV). The offers are
// one placement, ended as an attach's is (nn.Placer): the device forms what
// a prompt and a step of rows read over the blocks it now holds, so no step
// after the move composes.
func (s *Instance) prepDeviceRange(lo, n int, fresh []int) {
	if pl, ok := s.ld.(nn.Placer); ok {
		pl.BeginPlacement()
		defer pl.EndPlacement()
	}
	s.offerRange(lo, n)
	// The history goes up before the head is settled: a block the head
	// displaces takes its history home.
	s.historyUp(fresh)
	s.placeHead()
	s.placeRows()
}

// historyUp sends the history written so far up to the blocks of fresh the
// device took. A block whose history does not move is given straight back,
// with every block after it, whose history has not moved either: resident
// weights with no history would attend over an empty cache.
func (s *Instance) historyUp(fresh []int) {
	for i, li := range fresh {
		if !s.devAt(li) {
			continue
		}
		if !s.migrateKV(li, s.pos, true) || !s.migrateRec(li, true) {
			if s.opt.growDebug {
				fmt.Fprintf(os.Stderr, "grow: MigrateKV(%d) failed at pos %d\n", li, s.pos)
			}
			for _, lj := range fresh[i:] {
				if s.devAt(lj) {
					s.ld.ReleaseLayers(lj, lj+1)
					s.unmarkOnDev(lj)
				}
			}
			return
		}
	}
}

// embed writes the token's embedding into the residual stream: the input
// rows' graph composed for the CPU (cpuembed.go), its scale, its position
// row and its per-layer inputs with it.
func (s *Instance) embed(token int32) error {
	// On the CPU, unlike a prompt's rows: a device gather here measured
	// slower (one row is usually cache-hot, and the launch sits on the
	// token's critical path).
	e := &s.inScr
	e.tok1[0], e.pos1[0] = token, s.pos
	if why := s.embedRows(s.resid(), s.ple, e.tok1[:], e.pos1[:], s.plane(1)); why != nn.DeclineServes {
		return s.embedDeclined(why)
	}
	s.trace(-1, "embd", s.x)
	return nil
}

// SetDeviceFallback decides what happens when the device faults mid-sequence
// (a driver error, a device lost): move every block and its history to the
// CPU device and finish there (true, the default), or return an error
// (false). A model whose caller did not list the CPU (WithDevices without cpu) takes
// the error either way, and a decline or a kernel that did not build is an
// error always (refusal).
//
// A service would rather serve slowly than fail; a benchmark wants the error,
// since a run silently finished on the CPU produces a meaningless number.
func (s *Instance) SetDeviceFallback(on bool) { s.devFallback = on }

// fallsBack reports whether a device failure moves the blocks to the CPU
// (demoteAll) rather than failing the step.
func (s *Instance) fallsBack() bool { return s.devFallback && s.listed(routeLanes) }

// demoteAll moves every device block and its history to the CPU device.
//
// The history moves before the blocks do: releasing first would free the only
// copy of their keys and values.
func (s *Instance) demoteAll() bool {
	cause, why := s.devCause(), s.devWhy()
	// The set, not the prefix: a hybrid's prefix can be zero with blocks
	// placed.
	if s.ld == nil || s.devCount() == 0 {
		return true
	}
	for li := 0; li < len(s.blockRoutes); li++ {
		if s.blockRoutes[li] != routeView {
			continue
		}
		if !s.migrateKV(li, s.pos, false) || !s.migrateRec(li, false) {
			return false
		}
	}
	s.releaseHead()
	// Release every run, not one prefix: ReleaseLayers takes a range.
	for _, r := range s.devRuns() {
		s.ld.ReleaseLayers(r[0], r[1])
	}
	s.clearOnDev()
	s.moved, s.declinedAt = nil, nil
	// Do not walk straight back into the card that just refused. Growing again
	// is a decision for whoever handles the report, not for the next token.
	s.gpuTarget, s.seam = 0, nil
	s.devDemoted++
	s.demotedBy[cause]++
	s.demotedWhy = why
	return true
}

// DeviceDemotions is how many times the device failed and its blocks were moved
// to the host. Non-zero means this session's rate is not comparable with one
// that kept the card.
func (s *Instance) DeviceDemotions() int { return s.devDemoted }

// TailRowChunks is how many few-row prompt chunks this session ran on the
// device as one ragged step of their rows rather than as a batched chunk
// (tailrows.go).
func (s *Instance) TailRowChunks() int { return s.tailRowChunks }

// SetRelocate chooses what happens when the device cannot grow its attention
// history to the next position: hand its highest block to the host and ask
// again, as often as it takes (true, the default), or let the token fail on
// the device and take SetDeviceFallback's answer, which demotes every block
// (false). Moving one block is strictly less host work than moving all of them.
//
// It is asked before the token rather than after a failure, which makes it
// safe on a hybrid (which cannot restart a token; see errRecurRetry): nothing
// has run when a block moves, so its history and summary come home at a token
// boundary.
func (s *Instance) SetRelocate(on bool) { s.relocate = on }

// Relocating reports whether SetRelocate is on.
func (s *Instance) Relocating() bool { return s.relocate }

// Relocations is how many blocks SetRelocate has handed to the host.
func (s *Instance) Relocations() int { return s.devRelocated }

// Spills is how many blocks moved onto a later device because the one holding
// them could not grow its history (gpu.GPU.SpillAfter).
func (s *Instance) Spills() int { return s.devSpilled }

// Reclaims is how many of those the device has since taken back.
func (s *Instance) Reclaims() int { return s.devReclaimed }

// OffersRead is how many blocks placement read from the container to offer
// them to the device: a block a card has no room for is declined before it
// is read once an earlier refusal for room stands (nn.SizeDecliner).
func (s *Instance) OffersRead() int { return s.offersRead }

// Reoffers is how many blocks the device declined for room at the attach and
// has since taken (WithReoffer).
func (s *Instance) Reoffers() int { return s.devReoffered }

// relocateFor is SetRelocate's pre-flight: while the device cannot hold `pos`
// positions of history, a block comes home -- the highest one on the device
// that refused.
//
// one block per ask. The device refuses before it touches anything
// (devTier.regrowKV) and grows to whatever fits before refusing at all
// (devTier.kvFit), so an ask is cheap and a block moves only when not even one
// more page fits.
func (s *Instance) relocateFor(pos int) {
	if s.ld == nil || !s.callKeeps() {
		return
	}
	s.relocateHistory(pos, func() bool { return s.reserveKV(s.Session, pos) })
}

// relocateHistory is relocateUntil for a history's room, which the history
// room's measurement times (histShort).
func (s *Instance) relocateHistory(pos int, fits func() bool) {
	s.histAsk = true
	defer func() { s.histAsk = false }()
	s.relocateUntil(pos, fits)
}

// relocateUntil moves blocks off the device -- to a later card, or home under
// SetRelocate -- until fits says the history the next step writes has room.
// pos is the positions the step needs, for reclaim.
func (s *Instance) relocateUntil(pos int, fits func() bool) {
	// Before and after: a block a relocation takes home may part a KV-sharing
	// group (fixKVGroups).
	s.fixKVGroups()
	defer s.fixKVGroups()
	sp := s.ldSpill
	// The CPU is a destination only where the caller listed it.
	toCPU := s.relocate && s.listed(routeLanes)
	// What the device owes the CPU comes back first, wherever the CPU is
	// listed: a block declined at the attach is owed with or without
	// SetRelocate.
	s.reclaim(pos, fits)
	if s.devCount() > 0 && s.askRoom(fits) {
		return
	}
	if !toCPU && sp == nil {
		s.settleSqueeze()
		return
	}
	defer func() { s.roomSeen = s.roomGen() }() // our own moves are not news
	// Where blocks were to make the room and none could, the history goes
	// home after all (histGaveUp).
	gaveUp := false
	defer func() {
		if gaveUp {
			s.histGaveUp(fits)
		}
	}()
	for first := true; s.devCount() > 0 && !fits(); first = false {
		if first && s.histAsk && s.histShort() {
			continue
		}
		// A kernel that did not build is not room, and no block's move gives
		// it one: nothing moves, and the step that needs the kernel meets the
		// failure and returns it (refusal).
		if s.devCause() == nn.FailBuild {
			return
		}
		// A resident mixture block streams its routed experts before any
		// block leaves the card: it stays there, its bank read per token,
		// where the block sent home runs on the CPU. synth-ernie45moe's
		// longest prompt sent a block home at position 257 under every budget
		// that streamed one of its two banks, where streaming the other made
		// the four pages its history needed.
		if toCPU && s.streamForHistory() {
			continue
		}
		li := s.relocationVictim()
		if li < 0 {
			// Every device block is pinned: the token takes the refusal,
			// and a floor's squeeze pages the weights instead.
			gaveUp = true
			s.settleSqueeze()
			return
		}
		// The history comes home before the weights go, as in SetGPULayers. A
		// block whose history cannot move stays, and the token takes the
		// device's refusal as it would have without this.
		if !s.migrateKV(li, s.pos, false) || !s.migrateRec(li, false) {
			gaveUp = true
			return
		}
		// A later device first, whether or not SetRelocate is on: moving the
		// block onto the next card keeps every run contiguous and costs no
		// crossing. See gpu.GPU.SpillAfter.
		spilled := false
		if sp != nil && sp.SpillAfter(li) {
			s.spilling = li + 1
			s.unmarkOnDev(li)
			s.offerRange(li, li+1)
			if spilled = s.devAt(li); !spilled {
				s.markOnDev(li) // no later card took it; it never left
			}
			s.spilling = 0
			if spilled && s.migrateKV(li, s.pos, true) && s.migrateRec(li, true) {
				s.devSpilled++
				continue
			}
		}
		// A block on its new card without its history would attend over
		// nothing, so that one comes home even without SetRelocate.
		if !toCPU && !spilled {
			gaveUp = true
			s.settleSqueeze()
			return
		}
		s.relocateOff(li)
	}
	if s.geo == 0 && s.devCount() == 0 {
		s.squeezeHeadHome()
	}
}

// askRoom asks the caller's room maker (WithRoomMaker) for room until fits
// says the history has it or the maker made none, and reports whether it
// fits.
func (s *Instance) askRoom(fits func() bool) bool {
	if s.opt.roomMaker == nil {
		return false
	}
	for !fits() {
		// A kernel that did not build is not room (relocateUntil).
		if s.devCause() == nn.FailBuild || !s.opt.roomMaker() {
			return false
		}
	}
	return true
}

// squeezeHeadHome takes the projection the engine placed home once a floor's
// squeeze has moved every block off the card and still has it over: the
// projection is then the card's last weight, and reclaim takes it back with
// the first block (headBack).
func (s *Instance) squeezeHeadHome() {
	q, ok := s.ld.(nn.Squeezer)
	if !ok || !q.Squeezed() || s.head == nil || s.headNamed {
		return
	}
	s.releaseHead()
	s.headHome = true
	q.SettleSqueeze()
}

// relocateOff moves block li to the CPU device for this instance and
// remembers it, so that reclaim offers it back once the device reports room.
// The block's history must already be in this session's cache (or never have
// been written).
func (s *Instance) relocateOff(li int) {
	s.ld.ReleaseLayers(li, li+1)
	s.unmarkOnDev(li)
	// A session bound away keeps where its history is in held, not in the
	// instance's routes: its history of li came home above.
	if sess := s.Session; sess != nil && sess.away && li < len(sess.held) {
		sess.held[li] = heldBlock{route: routeLanes}
	}
	// -gpu-grow would adopt the block straight back next token.
	s.gpuTarget = min(s.gpuTarget, s.gpuLayers)
	s.markMoved(li)
	if s.declinedAt != nil {
		s.declinedAt[li] = false
	}
	s.devRelocated++
}

// reclaim offers the device back the blocks it owes -- the ones relocation
// took off it, and the ones it did not take at the attach (settleDeclined) --
// lowest first, when the device reports room it did not have when they left.
//
// Only on a room report, never every token: offering a block the card cannot
// hold reads its page for nothing. The report moves when another session
// detaches, a budget is raised, or a shorter fresh prompt shrinks the history
// (relocateFresh), not when this session's own relocation frees room. A block
// that fits but leaves no room for pos is given straight back. For the same
// read, a block that did not come back stops every offer of a block that
// takes at least its room until the next report; one that takes less is
// still offered, since blocks differ in what they take (a mixture's beside a
// dense one, an attention block's history pages beside a recurrent block's
// pair) and partial room may hold it. What a block takes is what its last
// offer asked of the card (nn.RoomAsker), its weights where it was never
// offered one: an attention block lighter than a linear one can ask more.
// The optional parts the card gave back for room form again after the
// blocks, in what they leave (nn.OptionalFormer).
//
// A block comes back only where the card has room for it and for a step's
// history ahead (roomAhead) with nothing sent home (reserveKept), and the
// ask it is reclaimed for (fits) still fits: one that pushed the history it
// gave way to off the card, or the step's room, would be sent back by the
// same step, nor the room of the step's rows (rowsFit).
func (s *Instance) reclaim(pos int, fits func() bool) {
	if s.roomGen() == s.roomSeen {
		return
	}
	if s.moved != nil && s.listed(routeLanes) {
		s.reclaimBlocks(pos, fits)
		s.headReclaim()
	}
	if f, ok := s.ld.(nn.OptionalFormer); ok {
		f.FormOptional()
	}
	s.roomSeen = s.roomGen()
}

// reclaimBlocks is reclaim's offers of the blocks the device owes.
func (s *Instance) reclaimBlocks(pos int, fits func() bool) {
	ahead := s.roomAhead(pos)
	refused := uint64(math.MaxUint64)
	for li, was := range s.moved {
		if !was {
			continue
		}
		if s.devAt(li) {
			// Placed since by another call: owed nothing.
			s.moved[li] = false
			if s.declinedAt != nil {
				s.declinedAt[li] = false
			}
			continue
		}
		// A KV-sharing group comes back whole (kvSpan), as it left, where it
		// may not part across the CPU and a card (crossable). Every block of
		// the span the offer placed carries its history up, moved here or
		// brought home with its group (fixKVGroups).
		lo, hi := s.kvSpan(li)
		if s.crossable(li) {
			lo, hi = li, li+1
		}
		if s.offerRoom(lo, hi) >= refused {
			continue
		}
		was := make([]bool, hi-lo)
		for b := lo; b < hi; b++ {
			was[b-lo] = s.devAt(b)
		}
		s.offerRange(lo, hi)
		if !s.devAt(li) {
			refused = s.offerRoom(lo, hi)
			continue
		}
		ok := true
		for b := lo; b < hi && ok; b++ {
			if !was[b-lo] && s.devAt(b) {
				ok = s.migrateKV(b, s.pos, true) && s.migrateRec(b, true)
			}
		}
		if !ok || !s.reserveKept(ahead) || !fits() || !s.rowsFit() {
			// The blocks' history is still on the host (MigrateKV copies), so
			// giving them back loses nothing.
			for b := lo; b < hi; b++ {
				if !was[b-lo] && s.devAt(b) {
					s.ld.ReleaseLayers(b, b+1)
					s.unmarkOnDev(b)
				}
			}
			refused = s.offerRoom(lo, hi)
			continue
		}
		// A span counts as its block left: relocated, or declined at the
		// attach with the group fixKVGroups brought home beside it.
		reoffer := s.declinedAt != nil && s.declinedAt[li]
		for b := lo; b < hi; b++ {
			if !was[b-lo] && s.devAt(b) {
				s.moved[b] = false
				if s.declinedAt != nil {
					s.declinedAt[b] = false
				}
				if reoffer {
					s.devReoffered++
				} else {
					s.devReclaimed++
				}
			}
		}
	}
}

// headReclaim places the projection a squeeze took home (squeezeHeadHome) on
// the card the first block reclaim brought back sits on.
func (s *Instance) headReclaim() {
	nd, ok := s.ld.(nn.NamedDevice)
	if !s.headHome || s.head != nil || !ok {
		return
	}
	for li := s.lo; li < s.hi; li++ {
		if !s.devAt(li) {
			continue
		}
		if to, on := nd.DeviceOf(li); on {
			s.headBack(to)
		}
		return
	}
}

// offerRoom is what the blocks [lo, hi) take on a card: what each one's last
// offer asked of it (nn.RoomAsker), its weights (offerBytes) where none did.
func (s *Instance) offerRoom(lo, hi int) uint64 {
	ra, ok := s.ld.(nn.RoomAsker)
	var n uint64
	for b := lo; b < hi; b++ {
		if ok {
			if asked, was := ra.RoomAsked(b); was {
				n += asked
				continue
			}
		}
		n += s.offerBytes(b, b+1)
	}
	return n
}

// offerBytes is what the blocks [lo, hi) keep resident on a card: each
// block's bytes, its routed bank's left out where its experts page apart.
func (s *Instance) offerBytes(lo, hi int) uint64 {
	var n uint64
	for b := lo; b < hi; b++ {
		total, bank := s.m.BlockBytes(b)
		if s.pagesExpertsAt(b) {
			total -= bank
		}
		n += total
	}
	return n
}

// relocateFresh is what a sequence starting at position zero with a prompt of
// total positions does under SetRelocate: when blocks were relocated, the
// history the previous sequence grew is shrunk to what this one needs, and the
// room goes back to those blocks before the first chunk runs.
//
// Only a prompt that needs less gives room back, so a chat turn (which
// re-prefills the whole conversation) does not bounce blocks.
func (s *Instance) relocateFresh(total int) {
	if !s.relocate || s.ld == nil || s.pos != 0 || !slices.Contains(s.moved, true) || !s.callKeeps() {
		return
	}
	if t, ok := s.ld.(nn.KVTrimmer); ok {
		t.TrimKV(total)
	}
	s.relocateFor(total)
}

// reserveRows sizes the device's non-causal sets for a run of n rows over
// blocks [lo, hi) before
// any block runs (nn.RowsReserver), as relocateFor does a history: where the
// budget cannot hold the run's width, blocks go to the CPU device, the
// highest first, until it can, and reclaim offers them back when the device
// reports room. Where nothing may move, the run's first call reserves the
// rows itself and its refusal names room (embedTellOn).
func (s *Instance) reserveRows(lo, hi, n int) {
	s.rowsHeld = false
	rr := s.routes[routeView].resv
	if rr == nil || s.devCount() == 0 {
		return
	}
	s.relocateUntil(0, func() bool {
		for li := lo; li < hi; li++ {
			if s.devAt(li) && (li == lo || !s.devAt(li-1)) && !rr.ReserveRows(li, n) {
				return false
			}
		}
		s.rowsHeld = true
		return true
	})
}

// roomGen is the device's room report, or 0 from a device that makes none.
func (s *Instance) roomGen() uint64 {
	if s.ldRoom != nil {
		return s.ldRoom.RoomGen()
	}
	return 0
}

// relocationVictim is the block relocateFor hands to the CPU: the highest one
// on the device that refused, when the device can say which that was, and the
// highest placed block otherwise.
//
// On several cards the highest block is usually on the wrong one (blocks fill
// the fastest card first). Taking from the card that refused leaves a host
// block between two device runs, which costs no extra crossing: the residual
// already comes home between devices.
func (s *Instance) relocationVictim() int {
	li := -1
	if r, ok := s.ld.(nn.RefusalReporter); ok {
		for _, b := range r.Refused() {
			if s.devAt(b) && !s.pinnedOnDev(b) && b > li {
				li = b
			}
		}
	}
	if li < 0 {
		for li = len(s.blockRoutes) - 1; li >= 0 && (s.blockRoutes[li] != routeView || s.pinnedOnDev(li)); li-- {
		}
	}
	return li
}

// SetHeadOnDevice chooses whether the output norm and the vocabulary projection
// run in the same submission as the blocks, so a paired A/B can alternate the
// two in one process; the device keeps the weights resident either way.
func (s *Instance) SetHeadOnDevice(on bool) {
	if on {
		s.head = s.headReady
		return
	}
	s.head = nil
}

// HeadOnDevice reports whether the device is running the token's tail.
func (s *Instance) HeadOnDevice() bool { return s.head != nil }

// The KV layout and width are per model (modelOpts), set before the instances
// that use them are created, since the attention kernels bake the stride.

// KVIsF16 reports whether this state's cache is binary16. It can be false with
// the width forced to f16 (WithKVF16), when the model's head dimension has no
// generated attention kernel and the f32 fallbacks have to be able to read the
// cache.
func (s *Instance) KVIsF16() bool { return s.kvFmt == nn.KVF16 }

// attStride rounds a score row's stride up to a whole vector, so the padding
// the generated softmax writes stays inside the row it belongs to.
func attStride(maxSeq int) int { return (maxSeq + 15) &^ 15 }

// Devices is every device the placement runs blocks on.
func (s *Instance) Devices() []nn.BlockPlacer {
	var ds []nn.BlockPlacer
	for _, p := range s.places {
		if p != nil && !slices.Contains(ds, p) {
			ds = append(ds, p)
		}
	}
	return ds
}

// GPULayers is how many of the call's blocks a device took, which is the
// set and not the prefix: on a hybrid the two differ and the count is what
// a caller means. Outside a call they are the model's text blocks.
func (s *Instance) GPULayers() int { return s.devCount() }

// noteDecline records why one block did not go to a device.
func (s *Instance) noteDecline(why string) {
	if s.declines == nil {
		s.declines = map[string]int{}
	}
	s.declines[why]++
}

// DeviceDeclines is how many blocks each device refused, by reason, most
// numerous first. A placement is not explained by the blocks it took: without
// this, a capability gap and a memory gap look identical.
func (s *Instance) DeviceDeclines() []DeviceDecline {
	out := make([]DeviceDecline, 0, len(s.declines))
	for why, n := range s.declines {
		out = append(out, DeviceDecline{Why: why, Blocks: n})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Blocks != out[j].Blocks {
			return out[i].Blocks > out[j].Blocks
		}
		return out[i].Why < out[j].Why
	})
	return out
}

// DeviceDecline is one reason and how many blocks it cost.
type DeviceDecline struct {
	Why    string
	Blocks int
}

// DeviceBlocks names the placed blocks as the contiguous runs the submission
// uses; a count cannot say which ones, and whether the last block is placed
// decides whether the head can ride the same submission.
func (s *Instance) DeviceBlocks() [][2]int { return s.devRuns() }

// SetGPUTarget asks for n blocks on the device eventually, growing a little at
// a time instead of all at once.
//
// The seam walks toward the target one block per token, so the first token
// comes at CPU latency and each later one carries about one block's upload
// (just the upload, with PrewarmGPU). As measured it has not paid: each grown
// block also forces a graph re-capture, and the first-token cost it aimed at
// was not block preparation (see .notes/engineering-history/placement.md). It
// may pay with a cold page cache, a slow disk or large blocks.
//
// Zero disables growth. It does not shrink -- SetGPULayers does that,
// immediately, because giving memory back should not be gradual.
func (s *Instance) SetGPUTarget(n int) {
	if n > s.hi {
		n = s.hi
	}
	s.gpuTarget = n
}

// growStep adopts at most one block, called once per token.
//
// One block, not as many as are ready, so no single token carries the whole
// upload.
func (s *Instance) growStep() {
	if s.ld == nil || s.gpuTarget <= s.gpuLayers {
		return
	}
	was := s.gpuLayers
	got := s.SetGPULayers(was + 1)
	if got == was {
		if s.opt.growDebug {
			msg := ""
			if e, ok := s.ld.(nn.ErrReporter); ok {
				msg = e.Err()
			}
			fmt.Fprintf(os.Stderr, "grow: stuck at %d (target %d): %s\n", was, s.gpuTarget, msg)
		}
		s.gpuTarget = was // stop trying; the card refused
	}
}

// PrewarmGPU packs, off the main loop, the weights that growing the device's
// prefix to n blocks would need. It returns a channel closed when the packing
// finishes.
//
// The goroutine packs and the main loop uploads: the tier holds its mutex for
// a whole token and CUDA forbids allocation inside a Session, so nothing that
// touches the device can overlap decoding, while packing (most of the cost)
// can. A later SetGPULayers finds the packs waiting and only uploads. It is
// optional.
func (s *Instance) PrewarmGPU(n int) <-chan struct{} {
	done := make(chan struct{})
	if s.ldCand == nil || n <= s.gpuLayers {
		close(done)
		return done
	}
	if n > s.hi {
		n = s.hi
	}
	lo, c := s.gpuLayers, s.c
	go func() {
		defer close(done)
		for li := lo; li < n; li++ {
			l := s.layer(li)
			var vecs []nn.RoleVector
			var mats []nn.RoleWeight
			w := layerWeightsAt(l, nil, false, &vecs, &mats)
			if c.MoE() {
				// The same lazy marker offerRange sets: the routed bank is
				// unread, and this goroutine must not do the file I/O beside a
				// live submission, so the tier skips packing such a block and
				// the upload path ensures it.
				ow := s.offerWeights(li, false)
				w.Ensure, w.EnsureExperts = ow.Ensure, ow.EnsureExperts
				w.PrefetchExperts, w.SpeculateExperts = ow.PrefetchExperts, ow.SpeculateExperts
				w.ExpertUses = ow.ExpertUses
			}
			s.ldCand.PrewarmLayer(li, &s.plan, &w)
		}
	}()
	return done
}

// SetGPULayers moves the CPU/GPU seam at runtime: n blocks on the device, the
// rest on the host. It returns how many the device actually holds afterwards,
// which can be fewer than asked when growing.
//
// Shrinking is exact and growing is best-effort: giving memory back always
// succeeds, while growing needs room and PrepLayer may decline any block.
func (s *Instance) SetGPULayers(n int) int {
	if s.ld == nil {
		return 0
	}
	defer s.settleHist()
	// What an integrated GPU holds moved with the seam.
	defer s.followSystem()
	// The parts over rows go with their blocks.
	defer s.placeRows()
	// The seam is over the blocks keeping a history. The blocks past them
	// read an input and keep none: the placement puts them, and they stay
	// where it put them as the seam moves.
	total := s.hi
	if n < s.lo {
		n = s.lo
	}
	if n > total {
		n = total
	}
	// An explicit seam overrides what relocation remembers: the caller has
	// said where the blocks go.
	s.moved, s.declinedAt = nil, nil
	// Every placed block from n up, not the prefix: relocation can leave a
	// host block between two runs. A pinned one refuses the move.
	for _, li := range s.placedFrom(n) {
		if s.pinnedOnDev(li) {
			return s.gpuLayers
		}
	}
	if from := s.placedFrom(n); len(from) > 0 {
		// The head goes first, its copy given back, then the history comes
		// home while the device buffers still exist, then the blocks are freed.
		s.releaseHead()
		for _, li := range from {
			if !s.migrateKV(li, s.pos, false) || !s.migrateRec(li, false) {
				return s.gpuLayers // refuse rather than lose the history
			}
		}
		s.releaseHome(n, total)
		s.shrinkOnDev(n)
	}
	for k := range s.rowParts {
		if c := &s.rowParts[k]; c.self && c.block >= n && c.block < total {
			s.releaseRows(k)
		}
	}
	if n > s.gpuLayers {
		was := s.gpuLayers
		// Only the blocks this call places get their history sent up: one
		// already on a device past a hole holds the only copy of its own, and
		// the host's pages for it were never written.
		var fresh []int
		for li := was; li < n; li++ {
			if !s.devAt(li) {
				fresh = append(fresh, li)
			}
		}
		s.prepDeviceRange(was, n, fresh)
		if s.opt.growDebug && s.gpuLayers == was {
			fmt.Fprintf(os.Stderr, "grow: PrepLayer(%d) declined\n", was)
		}
	}
	return s.gpuLayers
}

// Workers is how many worker threads the placement's devices run on.
func (s *Instance) Workers() int {
	n := 0
	for _, p := range s.places {
		if t, ok := p.(nn.Threaded); ok {
			n += t.Workers()
		}
	}
	return n
}

// Pos is the number of positions already in the cache.
func (s *Session) Pos() int { return s.pos }

// PrefillRows is how many prompt rows this instance has run through its blocks
// since it was made: a prompt restored from a prefix cache adds none, and a
// one-row prompt (decode's path) adds one.
func (s *Session) PrefillRows() int { return s.promptRows }

// setKVFmt rebuilds an empty cache in format f, and the CPU's forms for it:
// what a served instance takes from the pool's first (Pool.Serve), so a
// session's history reads the same on every instance it leases.
func (s *Instance) setKVFmt(f nn.KVFmt) {
	s.kvFmt, s.kvl.fmt = f, f
	// Carry every caller-visible setting into the fresh cache (namespace and
	// budget); a forgotten one is silently lost.
	old := s.kv
	s.kv = newKVCacheRange(s.c, old.id, 1, s.kvl, old.store, s.opt.kvPage, s.lo, s.hi, old.view, s.storage().PagePool(), s.histOf, s.histMore, s.histPlanes(), s.winOf)
	s.kv.reserve(s.maxSeq)
	s.kv.ns, s.kv.budget, s.kv.measure = old.ns, old.budget, old.measure
	// The CPU's blocks read the new cache: its arenas, and forms for f32.
	if err := s.kv.useArenas(s.maxSeq, s.kvArenaFor); err != nil {
		s.notePrep(err)
	}
	s.placeLanes()
	s.Session.kvFormat = f
}

// seqPos and advance are the two places that know a position may be per row.
func (s *Instance) seqPos(slot int) int { return s.bpos[slot] }

func (s *Instance) advance(slot, n int) {
	s.useBlocks(n)
	s.bpos[slot] += n
	if s.bpos[slot] > s.pos {
		s.pos = s.bpos[slot] // the high water mark; see bpos
	}
	// Sealing is a consequence of the position moving, so it lives here. It
	// runs against the slowest row, not the furthest: a page holds every
	// row's slots.
	low := s.lowPos()
	s.kv.seal(low)
	// The recurrent half: it can only be captured AT a boundary, so it goes
	// through the position rather than through the page walk.
	s.sealRecurrent(low)
	s.kv.trim(low)
	// After the seal: a windowed layer's pages behind every row's window go
	// to its spare once the store has been offered them.
	s.kv.release(s.liveLow())
}

// liveLow is the slowest position among the rows that have history. A row at
// zero has none -- retired, or not yet admitted -- and whatever it writes it
// writes into pages of its own positions, which grow fresh if they were
// released; counting it would keep every page of the batch forever.
func (s *Instance) liveLow() int {
	low := -1
	for _, p := range s.bpos {
		if p > 0 && (low < 0 || p < low) {
			low = p
		}
	}
	return max(low, 0)
}

// lowPos is the slowest row's position -- the point before which no row can
// still write. It is what seal and trim are allowed to consider immutable.
func (s *Instance) lowPos() int {
	low := s.bpos[0]
	for _, p := range s.bpos[1:] {
		if p < low {
			low = p
		}
	}
	return low
}

// Reset clears the session without reallocating.
//
// It clears the pages and, on a hybrid, the recurrent summary, not only the
// positions: either left behind would give the next sequence the previous
// one's history.
func (s *Instance) Reset() {
	s.rewound(0)
	s.kv.retireTail(s.pos)
	s.pos = 0
	for i := range s.bpos {
		s.bpos[i] = 0
		s.rewindRope(i, -1)
	}
	s.ResetRecurrent(0)
	s.aliasMark(0, s.pos+1)
	s.kv.reset()
	s.kv.err.Store(nil)
	s.kvRoom = 0
	s.kvSkipped, s.kvPrompt = 0, 0
}

// ForwardEmbd is Forward with the token's embedding supplied rather than looked
// up: the decode half of the embedding seam a vision-language model splices
// image embeddings through.
//
// e is the residual stream, not a vocabulary row: EmbdScale is not applied
// here, so projected image features are not scaled twice. A caller reproducing
// the token path applies the scale itself (TestForwardEmbdMatchesForward).
func (s *Instance) ForwardEmbd(e []float32) ([]float32, error) {
	if len(e) != s.c.NEmbd {
		return nil, fmt.Errorf("model: ForwardEmbd: embedding is %d wide, want %d", len(e), s.c.NEmbd)
	}
	s.tok = -1
	return s.forward(func() error {
		st := &s.inScr
		st.tok1[0], st.pos1[0] = 0, s.pos
		if why := s.givenRows(s.resid(), s.ple, e, st.tok1[:], st.pos1[:], s.plane(1)); why != nn.DeclineServes {
			return s.embedDeclined(why)
		}
		s.trace(-1, "embd", s.x)
		return nil
	})
}

// Forward runs one token through the model and returns the logits. The token is
// appended at the current position and the position advances.
//
// The graph, in execution order (not the order the tensors appear in the
// file):
//
//	x  = embed(token) * embdScale
//	for each layer:
//	    h = rmsnorm(x, attn_norm) ; q,k,v = Wq h, Wk h, Wv h
//	    rope(q, pos) ; rope(k, pos) ; cache k,v at pos
//	    x += Wo · attention(q, K[0..pos], V[0..pos])
//	    h = rmsnorm(x, ffn_norm)
//	    x += Wdown · (act(Wgate h) * Wup h)
//	logits = Woutput · rmsnorm(x, output_norm)
func (s *Instance) Forward(token int32) ([]float32, error) {
	s.stepFrom, s.stepDecode = time.Now(), 1
	defer s.fr.Enter()()
	if err := s.marksHeld(); err != nil {
		return nil, err
	}
	if int(token) < 0 || int(token) >= s.c.NVocab {
		return nil, errToken{token, s.c.NVocab}
	}
	if err := s.retireErr; err != nil {
		s.retireErr = nil
		return nil, err
	}
	s.kv.note(s.bpos[0], token)
	s.tok = token
	s.tokFill = true
	l, err := s.forward(func() error { return s.embed(token) })
	s.tokFill = false
	return l, err
}

// embedOnDevice promises the token's row to the device that runs block 0,
// which gathers it itself (nn.EmbedDevice) where the front end states the
// step's input rows (nn.Head.Embed, which GatherRow answers). The host's
// fill runs only if the device fails the token.
func (s *Instance) embedOnDevice() bool {
	if !s.tokFill || s.ldEmbed == nil || s.head == nil || !s.head.GatherRow || s.lo != 0 || !s.devAt(0) {
		return false
	}
	// Input rows that write the per-layer inputs on the device leave the
	// host's unfilled: no block may run on the host.
	if s.inputsSide() && s.c.Streams() > 1 && !s.allOnDevice() {
		return false
	}
	// The card reads the per-layer inputs it writes back into the token's
	// own, handed before it runs.
	s.layerInputs(s.ple)
	s.tok1[0] = s.tok
	return s.ldEmbed.EmbedRows(s.tok1[:], s.pos, s.resid())
}

// ForwardGreedy is Forward for a caller that only wants the greedy next token:
// the argmax of the logits, lowest index on a tie. Where the output projection
// runs on a device it asks that device for the token alone
// (nn.Head.ArgmaxOnly), so the logits never cross the bus; everywhere else it
// is Greedy over Forward's logits. Either way the returned token is the same.
//
// It works under a final softcap too: the device head caps before its argmax
// (tanh saturates in float32 and can tie logits), so its token is Greedy over
// exactly the logits Forward would return.
func (s *Instance) ForwardGreedy(token int32) (int32, error) {
	h := s.head
	onDev := h != nil
	if onDev {
		h.ArgmaxOnly, h.Token = true, -1
		defer func() { h.ArgmaxOnly = false }()
	}
	logits, err := s.Forward(token)
	if err != nil {
		return 0, err
	}
	if onDev && h.Token >= 0 {
		return h.Token, nil
	}
	if tok, ok := s.greedy(logits); ok {
		return tok, nil
	}
	return 0, s.sampleDeclined("the greedy token")
}

// ForwardSample is Forward for a caller that only wants smp's next token.
// Where the output projection runs on a device and the draw is a top-k one
// (Sampler.Bounded), it asks that device for the k candidates alone
// (nn.Head.SampleK) -- the penalty and the selection run there -- and draws
// from them on the host (Sampler.SampleFrom), so k pairs cross the bus in
// place of the vocabulary's logits; everywhere else it is smp.Sample over
// Forward's logits. Either way the token is the one Sample would draw from
// the logits Forward returns: the device selects exactly the host's
// candidates, and the softmax, cuts and draw are the host sampler's own.
//
// A greedy smp is ForwardGreedy, and Forward and Sample where its penalties
// or DRY move the row.
func (s *Instance) ForwardSample(token int32, smp *Sampler) (int32, error) {
	if smp == nil || smp.Temp <= 0 {
		if !smp.greedyMoved() {
			return s.ForwardGreedy(token)
		}
		logits, err := s.Forward(token)
		if err != nil {
			return 0, err
		}
		return s.Sample(smp, logits)
	}
	h := s.head
	onDev := h != nil && smp.Bounded(s.c.NVocab) &&
		s.opt.devSample != DeviceSampleOff
	// The call's one uniform, whichever arm draws with it: the device's
	// walk, the device's candidates, the CPU's walk or the logits.
	u := float32(smp.uniform())
	xtc := smp.xtcDraw()
	if onDev && smp.TopK > 0 && smp.TopK <= MaxTopK {
		h.SampleK, h.SamplePenalty, h.Sampled = smp.TopK, smp.penalties(), false
		h.SampleWindow, h.SampleLog = nil, nil
		if !h.SamplePenalty.Off() {
			h.SampleWindow, h.SampleLog = smp.window(s.c.NVocab), smp.wlog
		}
		h.WalkArgs, h.Token = walkArgs(smp, u, xtc), -1
		defer func() { h.SampleK, h.Sampled = 0, false }()
	}
	logits, err := s.Forward(token)
	if err != nil {
		return 0, err
	}
	var tok int32
	switch {
	case onDev && h.Sampled:
		s.SampledOnDevice++
		tok = h.Token
	default:
		t, ok := s.draw(logits, smp, u, xtc)
		if !ok {
			return 0, s.sampleDeclined("the draw")
		}
		tok = t
	}
	return tok, nil
}

// walkArgs is a top-k draw's walk words (nn.Head.WalkArgs) for smp at the
// call's uniform u and XTC's chance xtc as they fell.
func walkArgs(smp *Sampler, u, xtc float32) [11]float32 {
	topp, minp := smp.cuts()
	walkXTC := float32(math.Inf(1))
	if xtc > 0 {
		walkXTC = xtc
	}
	rng, ex := smp.dyn()
	cutT := float32(1 / smp.Temp)
	if smp.TempLast {
		cutT = 1
	}
	return [11]float32{float32(smp.TopK), float32(1 / smp.Temp), topp, minp, u, smp.typical(), walkXTC, 1, rng, ex, cutT}
}

// greedyWalk is the walk words of a draw of the largest logit alone, k 1.
func greedyWalk() [11]float32 {
	inf := float32(math.Inf(1))
	return [11]float32{1, 1, inf, 0, 0, inf, inf, 1, 0, 1, 1}
}

// forward runs one decode step over whatever fill() puts in s.x.
//
// fill is a closure because the device-failure path calls it again to restart
// the token on the host (Layers may have written part of s.x).
func (s *Instance) forward(fill func() error) ([]float32, error) {
	s.touch()
	if p := s.pending; p != nil {
		p.ahead()
	}
	// The pool spins or parks for the next token by what this one did. A token
	// that paged weights in waits on reads between its regions, and a spinning
	// worker would burn a core through each; a token that read nothing runs its
	// regions back to back, and parking would cost a wake-up at every one.
	// Deciding by the model's size against the budget parked Qwen3-30B in a
	// 16 GiB cgroup for a run that read nothing after warm-up, at well under
	// half the spinning rate (scheduling-and-measurement.md, "What was left:
	// the pool spinning through a blocking read").
	// A token whose card called the CPU device waited on the card between
	// those calls, longer than the pool's budget: parked there, the workers
	// were woken one by one at every call (spinAcross).
	if pc := s.fr; pc != nil {
		in0, _ := pc.Faults()
		s.crossGap, s.crossEnd = 0, time.Time{}
		defer func() {
			in1, _ := pc.Faults()
			s.setSpinning(in1 == in0)
			if in1 == in0 {
				s.spinAcross()
			}
		}()
	}

	c := s.c
	if s.pos >= s.maxSeq {
		return nil, errFull{s.maxSeq, s.reqSeq}
	}
	s.relocateFor(s.pos + 1)
	if !s.embedOnDevice() {
		if err := fill(); err != nil {
			return nil, err
		}
	}

	// Each contiguous run of device blocks is one call (one upload, one
	// download, one drain), not one call per block.
	// The row's rotary tables are the CPU's to make where a block runs
	// there (oneTable); a device makes its own.
	s.oneFresh = false
	// With the last block on the device the projection rides the same
	// submission (folded); otherwise it is its own call below. Device runs sit
	// inside the block loop, and the residual crosses the seam once per run.
	folded := s.head != nil && s.routeAt(s.hi-1).run == nn.LayerRunner(s.ld) && !s.wantsResidual() && !s.cutAt(s.hi-1)
	// Not a defer inside the loop: one there takes every defer in this
	// function off the open-coded path, and a heap defer record costs a decode
	// token an allocation whenever the runtime's per-P pool runs dry.
	var hidden *nn.Head
	defer func() {
		s.closeRuns(nil)
		s.rows.unhide(hidden)
	}()
	for li := s.lo; li < s.hi; li++ {
		// A placement run on one device is one call, whichever device: the
		// residual crosses to it and back once.
		r := s.routeAt(li)
		hi := li + 1
		for hi < s.hi && s.routeAt(hi) == r {
			hi++
		}
		hi = s.runEnd(li, hi)
		var fold *nn.Head
		if folded && hi == s.hi {
			fold = s.head
			hidden = fold
			s.rows.hiddenOf(fold)
		}
		if err := s.openRun(r); err != nil {
			return nil, err
		}
		if err := s.crossRun(s.Session, s.routeOf(li), li, hi, 0, s.pos, s.pos+1); err != nil {
			return nil, err
		}
		s.cutFor(r, hi-1, 1)
		if !r.run.Layers(li, hi, s.pos, 1, s.resid(), s.cs, fold) {
			if err := s.runRefusal(r, li); err != nil {
				return nil, err
			}
			// A fault demotes everything and restarts the token on the
			// CPU device from the embeddings (Layers may have written part
			// of the residual), unless SetDeviceFallback(false) asked for
			// the error.
			if !s.fallsBack() {
				return nil, errDevice{li, s.devWhy()}
			}
			// A hybrid cannot restart once a placed linear block has
			// advanced its recurrence (the host would apply it twice). li is
			// where the run started, not where it failed, so the guard asks
			// the tier's step count rather than the position.
			if s.recurrent() && s.devLinear() && s.recStepped() != 0 {
				return nil, errRecurRetry{li, s.devWhy()}
			}
			if !s.demoteAll() {
				// The history could not be rescued, so falling back really
				// would attend to an empty cache. Fail loudly instead.
				return nil, errDevice{li, s.devWhy()}
			}
			if err := fill(); err != nil {
				return nil, err
			}
			// demoteAll cleared the placement, so the retry is pure host.
			// li = lo-1 and the loop's ++ restarts it at the first block.
			folded = false
			li = s.lo - 1
			continue
		}
		if s.cutAt(hi - 1) {
			if err := s.openRun(&s.routes[routeLanes]); err != nil {
				return nil, err
			}
			if err := s.cutRest(hi-1, s.pos, 1, s.resid(), s.cs); err != nil {
				return nil, err
			}
		}
		s.trace(hi-1, "ffn_resid", s.x)
		if fold != nil {
			// The device ran the output norm and the projection too, so the
			// token is finished and the residual never came home.
			s.countDevHead()
			s.advance(0, 1)
			// The token is complete, so it steps what every token steps:
			// a head on the device is no reason for the seam tuner or the
			// grow path to stop counting.
			s.hot.endToken()
			s.reap()
			s.growStep()
			s.seamStep()
			// A page the store could not return fails the request.
			if err := s.kvCheck(); err != nil {
				return nil, err
			}
			return s.logits, nil
		}
		li = hi - 1
	}
	// A step's row wanting its hidden state takes the residual before the
	// head's mix of its planes.
	if c.ResidStreams() {
		s.rows.tapStreams(s, s.xa, 1)
	}

	// The projection on the device under a partial seam: an empty block range
	// with a head, so the tier runs only the output norm and projection (the
	// same tail the folded path uses). A refusal falls through to the host,
	// which has the norm and the weights either way.
	done := false
	if s.head != nil && !folded {
		s.closeRuns(nil)
		if !c.ResidStreams() { // its hidden state is the residual, taken in tapStreams
			s.rows.hiddenOf(s.head)
			defer s.rows.unhide(s.head)
		}
		if s.ld.Layers(s.gpuLayers, s.gpuLayers, s.pos, 1, s.resid(), s.cs, s.head) {
			done = true
			s.countDevHead()
		} else if err := s.refusal(s.gpuLayers); err != nil {
			return nil, err
		} else if !s.fallsBack() {
			return nil, errDevice{s.gpuLayers, s.devWhy()}
		}
	}
	// The CPU's composed head applies every stage of the head's graph.
	if !done {
		var hidden []float32
		if s.rows != nil && !c.ResidStreams() {
			hidden = s.rows.hidden
		}
		if why := s.headRow(s.resid(), s.logits, hidden); why != nn.DeclineServes {
			return nil, s.headRefused(why)
		}
	}
	s.closeRuns(nil)
	// Through advance, not s.pos++: Prefill reads bpos, so a Prefill after a
	// Forward must see this token.
	s.advance(0, 1)
	s.hot.endToken()
	s.reap()
	s.growStep()
	s.seamStep()
	// A page the store could not return fails the request; see kvCache.faultIn.
	if err := s.kvCheck(); err != nil {
		return nil, err
	}
	return s.logits, nil
}

// errFull is the end of the context. It names newState's clamp when the caller
// asked for more positions than the model's context.
type errFull struct{ max, asked int }

func (e errFull) Error() string {
	s := "model: kv cache is full (" + model.Itoa(e.max) + " positions)"
	if e.asked > e.max {
		s += "; " + model.Itoa(e.asked) + " were requested and the model's context is " +
			model.Itoa(e.max)
	}
	return s
}

type errToken struct {
	tok    int32
	nVocab int
}

func (e errToken) Error() string {
	return "model: token " + model.Itoa(int(e.tok)) + " out of range for vocab " + model.Itoa(e.nVocab)
}

// Cand is one candidate token and its logit.
type Cand struct {
	ID    int32
	Logit float32
}

// TopK returns the k highest-scoring tokens, best first. Diagnostic only: the
// margin between the top two is what distinguishes float reassociation from a
// real disagreement with another implementation.
func TopK(logits []float32, k int) []Cand {
	out := make([]Cand, 0, k)
	for i, v := range logits {
		if len(out) < k {
			out = append(out, Cand{int32(i), v})
		} else if v > out[len(out)-1].Logit {
			out[len(out)-1] = Cand{int32(i), v}
		} else {
			continue
		}
		for j := len(out) - 1; j > 0 && out[j].Logit > out[j-1].Logit; j-- {
			out[j], out[j-1] = out[j-1], out[j]
		}
	}
	return out
}

// initTables makes the instance's rotary tables' rows: a row of each of
// the model's rotaries, the first its rotary width, each further one its
// own (graph.Rotary.NRot), refusing a model of more than a call carries.
func (s *Instance) initTables() error {
	if rs := s.rotaries(); len(rs) > nn.MaxRopeTables {
		return fmt.Errorf("model: %d rotary tables, past the %d a call carries", len(rs), nn.MaxRopeTables)
	}
	s.residMax = s.c.ResidW()
	for k := range s.parts {
		g := s.geomOf(k)
		s.parts[k].tabW = g.tableWidths()
		for i, w := range s.parts[k].tabW {
			s.tabMax[i] = max(s.tabMax[i], w)
		}
		s.residMax = max(s.residMax, g.c.ResidW())
	}
	for i, w := range s.parts[0].tabW {
		if w > 0 {
			s.cs[i] = make([]float32, w)
		}
	}
	return nil
}

// batchTables is the first n rows of each of the chunk's rotary tables, at
// the geometry the forward runs.
func (s *Instance) batchTables(n int) nn.RopeTables {
	var t nn.RopeTables
	tabW := &s.part().tabW
	for i, b := range s.bcs {
		if b != nil && tabW[i] > 0 {
			t[i] = b[:n*tabW[i]]
		}
	}
	return t
}

// ropeTabs is each rotary table's folded planes for a device
// (nn.LayerPlan.RopeTabs): the model's rotary at the call's context first,
// then each further rotary's, as many as the call has rows of tables for
// (initTables).
func (v blockGeom) ropeTabs() [][]float32 {
	first := v.axesPlanes()
	if first == nil {
		first = model.RopeTabPlanes(v.m.RopeFor(v.maxSeq), v.c.NRot)
	}
	out := [][]float32{first}
	rs := v.rotaries()
	for i := 1; i < nn.MaxRopeTables && i < len(rs) && rs[i].NRot > 0; i++ {
		out = append(out, v.m.CpuTablePlanes(i, v.maxSeq))
	}
	return out
}

// windowFor is the sliding window a device must apply in a session of maxSeq
// positions: none when the window is no shorter than the session, since then it
// never truncates anything and the windowed kernels would only cost a select.
func windowFor(wins []blockWindow, maxSeq int) int {
	if w := modelWindow(wins); w < maxSeq {
		return w
	}
	return 0
}

// narrow copies one run of f32 into the f32 cache.

// errDevice is a device failure the instance cannot continue past on the host.
// why is the device's own reason (nn.ErrReporter), so a refusal the backend
// names -- a kernel launched at a width it does not declare, say -- reaches the
// caller by that name rather than as "the accelerator failed".
type errDevice struct {
	layer int
	why   string
}

func (e errDevice) Error() string {
	return fmt.Sprintf("model: the accelerator failed on block %d; its KV cache is on the "+
		"device and cannot be continued on the CPU%s", e.layer, e.why)
}

// errRecurRetry is a device failure on a hybrid after a linear block advanced:
// restarting the token on the host would apply that block's recurrent update a
// second time. Snapshotting rconv/rstate at the head of each token would allow
// a restart; it is not built. why is as errDevice's.
type errRecurRetry struct {
	layer int
	why   string
}

func (e errRecurRetry) Error() string {
	return fmt.Sprintf("model: the accelerator failed on block %d and this model is a "+
		"hybrid: the linear blocks before it have already advanced their recurrent "+
		"state, so restarting on the host would apply them twice%s", e.layer, e.why)
}

// devWhy is the device's own reason for its last failure, as ": reason", or ""
// when it gives none.
func (s *Instance) devWhy() string {
	if e, ok := s.ld.(nn.ErrReporter); ok && e.Err() != "" {
		return ": " + e.Err()
	}
	return ""
}

// RecurrenceAdvanced reports whether the device call that just failed had
// already advanced one of this instance's linear blocks, so running its tokens
// again would apply them twice. It asks the instance's own device session, which
// is where the count lives: the GPU's own count is session 0's, and an instance
// steps on a session of its own. A joint step counts on the instance that led it,
// so a caller asks every instance in the step.
func (s *Instance) RecurrenceAdvanced() bool { return s.recurrent() && s.recStepped() != 0 }

// recStepped is how many placed linear blocks advanced during the submission
// that just failed. Zero means nothing moved and the host restart is sound; it
// is -1 when the tier cannot say, which is read as "assume it did". It is
// measured because both positional proxies (the run's start, or "any linear
// block placed") are wrong in one direction or the other.
func (s *Instance) recStepped() int {
	rs, ok := s.ld.(nn.RecStepper)
	if !ok {
		return -1 // a tier that cannot say; treat any failure as unsafe
	}
	return rs.RecSteps()
}

// devLinear reports that at least one linear block is on a device right now
// (the set, not the prefix), so a failed submission may have advanced a
// summary the host cannot rewind.
func (s *Instance) devLinear() bool {
	if !s.recurrent() {
		return false
	}
	for li := 0; li < len(s.blockRoutes); li++ {
		if s.blockRoutes[li] == routeView && s.keepsRec(li) {
			return true
		}
	}
	return false
}

// MaxSeq is how many positions this session preallocated its KV cache for.
func (s *Instance) MaxSeq() int { return s.maxSeq }

// ContextClamped reports whether the model's context is shorter than what was
// asked for, and by how much, so a caller can refuse rather than run short.
func (s *Instance) ContextClamped() (asked, got int, clamped bool) {
	return s.reqSeq, s.maxSeq, s.reqSeq > s.maxSeq
}

// setLD sets the instance's layer device and the optional faces a token and a
// step ask it for, asserted once here: an interface-to-interface assertion
// caches its answer in a heap object at a random later call, which made a
// decode token's allocation count nondeterministic.
func (s *Instance) setLD(ld nn.LayerDevice) {
	s.ld = ld
	s.routes[routeView] = newRoute(ld)
	s.setPlace(routeView, ld)
	s.ldRoom, _ = ld.(nn.RoomReporter)
	s.ldSpill, _ = ld.(nn.Spiller)
	s.ldKeep, _ = ld.(nn.HistoryKeeper)
	s.ldStep, _ = ld.(nn.SessionStepper)
	s.ldRows, _ = ld.(nn.RowsDevice)
	s.ldInputs, _ = ld.(nn.LayerInputDevice)
	s.ldPrompt, _ = ld.(nn.PromptDevice)
	s.ldMarks, _ = ld.(nn.RopeMarksDevice)
	s.rmarks.Sent = s.rmarks.Sent[:0]
	s.sendMarks()
	s.ldEmbed, _ = ld.(nn.EmbedDevice)
}

// layerInputs hands the device the rows' side inputs for the call about to
// be made (nn.LayerInputDevice): their per-layer embedding inputs, or their
// tap rows. Nothing where the model has none.
func (s *Instance) layerInputs(in []float32) {
	if s.ldInputs != nil && s.c.SideWidth() != 0 {
		s.ldInputs.SetLayerInputs(in)
	}
}

// setPlace makes d the device of route r.
func (s *Instance) setPlace(r int, d nn.BlockPlacer) {
	s.places[r] = d
	f, ok := d.(nn.FramesInPlace)
	s.fromFrames[r] = ok && f.RunsFromFrames()
	s.chunks[r], _ = d.(nn.ChunkLimiter)
}

// holdFrames keeps the frames of every block a device runs from them.
func (s *Instance) holdFrames() {
	s.framesHeld = true
	for li := s.heldLo; li < s.heldLo+len(s.layers); li++ {
		s.holdFrame(li, s.routeOf(li), 1)
	}
}

// holdFrame keeps (d > 0) or lets go of block li's frames where route r's
// device runs it from them.
func (s *Instance) holdFrame(li, r, d int) {
	if s.framesHeld && r >= 0 && s.fromFrames[r] && s.holdsBlock(li) {
		s.keep(li, li+1, d)
	}
}

// composeOnCards has the cards compose every block of [lo, hi) they do not
// hold, from its plan (nn.CodeComposer): a block moved onto one later
// composes nothing there.
func (s *Instance) composeOnCards(lo, hi int) {
	cc, ok := s.ld.(nn.CodeComposer)
	if !ok {
		return
	}
	lis := make([]int, 0, hi-lo)
	ps := make([]*nn.LayerPlan, 0, hi-lo)
	for li := lo; li < hi; li++ {
		if s.formOf(li) < 0 {
			lis, ps = append(lis, li), append(ps, s.planFor(li))
		}
	}
	cc.ComposeCode(lis, ps)
}

// keepsCode says device d holds block li's code from plan p (nn.CodeKeeper).
func keepsCode(d nn.BlockPlacer, li int, p *nn.LayerPlan) bool {
	k, ok := d.(nn.CodeKeeper)
	return ok && k.Keeps(li, p)
}

// handOver records block li's move from route from's device to route to's.
// A device that runs a block from the frames is handed its plan, lets it go
// here and holds the frames while it is there; a device with a copy of its
// own took the block from an offer and lets it go over the run it leaves.
func (s *Instance) handOver(li, from, to int) {
	if s.spilling == li+1 {
		return
	}
	if li < len(s.unprepped) {
		s.unprepped[li] = false
	}
	if s.fromFrames[from] {
		if _, keeps := s.places[from].(nn.CodeKeeper); !keeps {
			s.places[from].ReleaseLayers(li, li+1)
		}
		s.holdFrame(li, from, -1)
	}
	if s.fromFrames[to] {
		if p := s.planFor(li); !keepsCode(s.places[to], li, p) {
			s.places[to].PrepLayer(li, p, nil)
		}
		s.holdFrame(li, to, 1)
	}
}
