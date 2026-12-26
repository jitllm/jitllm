package engine

import (
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"time"
)

// RowsRunner runs a RowsPart over live rows: in the graph's input
// rows, a value of its inputs in order, out its output's, req the request's
// words, pos the positions' and toks the rows' tokens (each nil where the
// graph reads none); false where the device does not. PrepRows forms p and
// holds its tensors and a call's buffers, at placement, so no call forms
// it; false where the device does not serve it.
//
// PrepRows forms p at a placement; ReleaseRows lets one PrepRows of it go,
// the device giving back its form and tensors once no placement holds it.
type RowsRunner interface {
	RunRows(p *device.RowsPart, live int, req, pos, toks []uint32, out []float32, in ...[]float32) bool
	PrepRows(p *device.RowsPart) bool
	ReleaseRows(p *device.RowsPart)
}

// device.Layer runs a whole transformer block without returning the residual
// stream to the host between its matvecs.
//
// The unit is a block because a per-matvec seam costs a blocking round trip per
// matvec, and because it keeps the graph in model/: the device knows nothing
// beyond one repeating unit (no embedding lookup, sampling or tied weights).
// PrepLayer is per block and may decline, so a model that does not fit runs
// its first N blocks on one device and the rest on another -- the CPU device
// is one -- with no separate mechanism for the seam.
// KVDefaulter is a device that keeps a session's history in its own memory
// in a format of its choosing where the caller forces none.
type KVDefaulter interface{ DefaultKV() cpudev.KVFmt }

// PageQuota is a device that budgets a model's frames by the instances
// holding it there: SetPageQuota is this instance's quota in bytes, of which
// the device it attached holds held of the host's memory.
type PageQuota interface{ SetPageQuota(bytes, held uint64) }

// DecodeSharer is a device several instances decode on at once: Decoding
// records that this one decodes now, OthersDecoding whether another does.
type DecodeSharer interface {
	Decoding()
	OthersDecoding() bool
}

// PrepReporter is a device that says why it could not prepare something it
// was offered: the first error it met forming or binding it, nil for none.
type PrepReporter interface{ PrepErr() error }

// PrepNoter is a device told of an error preparing what it holds for the
// placement (a session's history in its memory), which its PrepErr reports.
type PrepNoter interface{ NotePrep(error) }

// Spinner is a device whose idle threads may spin between calls: told after
// each step whether the step read anything from storage, it spins only when
// it did not. SpinFor has them spin for d before parking, until the next
// SetSpinning: across a wait longer than their own budget that uses none of
// them, another device's work between two of this one's calls in a step.
type Spinner interface {
	SetSpinning(bool)
	SpinFor(d time.Duration)
}

// Threaded is a device that runs its blocks on threads of its own.
type Threaded interface{ Workers() int }

// ModelScratch keeps a value beside a model on a device for every instance
// of it there, made by mk on the first ask, gone with the model's last hold.
type ModelScratch interface {
	Attached(model uint64, mk func() any) any
}

// FrameKeeper is a device whose memory holds a model's pages: the frames its
// instances page blocks into, made by mk on the first ask, and each
// instance's quota of them, registered before the frames are read; Frames
// is the quota's own view of them, its budget and order.
type FrameKeeper interface {
	NewQuota(model, bytes uint64) *cpudev.Quota
	Frames(q *cpudev.Quota, model uint64, mk func(...jlm.FramesOption) (*jlm.Frames, error)) (*jlm.Frames, error)
}

// ExecutionAttacher attaches an instance's execution to a device.
type ExecutionAttacher interface {
	AttachExecution(cpudev.ExecutionSetup) device.BlockPlacer
}

// ExecutionDevice is a device an instance runs its lanes on, as the instance
// opens it.
type ExecutionDevice interface {
	device.ModelOwner
	ModelScratch
	FrameKeeper
	ExecutionAttacher
	Close()
}

// HistoryStorage is the storage a device whose memory holds sessions'
// history keeps for the model it runs: the pool of pages closed sessions
// gave back, each block's arena of slots, and the numbering of histories.
// The policy over them (residency, sharing, the store) is the engine's.
type HistoryStorage interface {
	PagePool() *cpudev.PagePool
	ArenaFor(li, pp int, latent bool, slots func() int) (*cpudev.Arena, error)
	NextSequence() int64
}

// FramesInPlace is a device that runs a placed block from the instance's
// frames rather than from a copy of its own: it is handed the block's plan
// alone, and the frames stay while the block is there.
type FramesInPlace interface{ RunsFromFrames() bool }

// CodeKeeper is a device that keeps a block's code when the block leaves it,
// so a block coming back runs on what was composed at the instance: Keeps
// says the code it holds for block li is plan p's.
type CodeKeeper interface {
	Keeps(li int, p *device.LayerPlan) bool
}

// FormReleaser is a device that can give blocks back without keeping their
// code (CodeKeeper): a block offered again at once in another form, streamed
// where it was resident or resident again, runs none of what it was composed
// as, and that code would hold room the new form needs.
type FormReleaser interface {
	ReleaseForms(lo, hi int)
}

// CodeComposer is a device that composes the code of each block of lis from
// its plan in ps alone, where it does not hold the block: its weights bind
// when the block is placed there.
type CodeComposer interface {
	ComposeCode(lis []int, ps []*device.LayerPlan)
}

// CodeWarmer is a device that composes the code of the blocks of lis from their
// plans in ps side by side, ahead of the offers that place them one at a time:
// those offers then meet every form composed. The blocks' weights bind when
// they are placed.
type CodeWarmer interface {
	WarmCode(lis []int, ps []*device.LayerPlan)
}

// EmbedDevice is an optional device.Layer that fills residual rows from token
// ids on the card: dst's rows become the step's input rows (Head.Embed) of
// the tokens ids at positions pos, pos+1, ..., gathered from the tables the
// device holds (the head where it is the embedding, Head.TokEmbd and
// Head.PosEmbd otherwise). True is a promise, not a write: the device gathers
// the rows into the next Layers call whose x is dst, without the rows
// crossing the bus, and makes them real in dst first if anything else
// reaches it. So the caller hands dst to Layers next and does not read it
// before. False means nothing was promised and the caller looks the rows up
// itself.
//
// It exists because a host lookup in the packed layout is a cache miss per
// word: one row's words sit a vocabulary's width apart.
type EmbedDevice interface {
	EmbedRows(ids []int32, pos int, dst []float32) bool
}

// GridCellsDevice is an optional device.Layer that computes a non-causal
// call's rotary table itself, from each row's cell of a grid (the plan's
// grid table, LayerPlan.GridPlanes): cells is the live count then a row's
// cell, width the grid's, for the Layers calls that follow until replaced.
// Layers' cs is then not read. False is a device that holds no grid table.
type GridCellsDevice interface {
	SetGridCells(cells []uint32, width int) bool
}

// KeyRunDevice is an optional device.Layer that takes the key runs of the
// Layers calls that follow, until replaced. full is the runs a causal call's
// rows widen to (positions of the sequence); windowed is the windows a
// NonCausal call's Windowed blocks attend inside ([Lo, Hi) row pairs that
// partition the call's rows). nil for both restores plain attention. A call
// whose rows cut a full run is refused, since no row of a run can be computed
// before every row's key is in the cache; false is a device that cannot take
// the runs, and the caller fails the call rather than running it unmasked.
type KeyRunDevice interface {
	SetKeyRuns(full, windowed []device.KeyRun)
}

// RowWindowDevice is an optional device.Layer that takes one window a row for
// the NonCausal calls that follow, until replaced: row r attends inside
// wins[r] on its Windowed blocks (an attention stating RowWindows); the rows'
// windows may overlap, so they are not a partition KeyRunDevice can state. A
// window an attention states with Bidir is not this: the block's form clips
// each row's keys to it. No windows (nil) is every row over its call. It
// replaces the windowed runs SetKeyRuns gave and keeps its full runs, which
// a block that states no windows reads; false is a device that cannot take
// them.
type RowWindowDevice interface {
	SetRowWindows(wins []device.KeyRun)
}

// RowsReserver is an optional device.Layer whose NonCausal blocks are built for
// the rows of the calls they run rather than for their plan's MaxSeq (the
// tower's largest grid): ReserveRows makes the set block li runs in -- the
// call's first block's -- able to take a call of n rows, moving what that
// costs from outside any call, and reports false -- having kept nothing it
// allocated -- when the device's budget cannot hold it. The caller moves
// blocks off the device until it can. A device that does not implement it is
// built for MaxSeq.
type RowsReserver interface {
	ReserveRows(li, n int) bool
}

// RowChunker is an optional RowsReserver whose non-causal set may take a
// picture in row chunks when the whole does not fit (paging is the design):
// RowsChunk, read after ReserveRows, is the rows a call takes (0: the
// picture goes whole). Such a picture runs block by block, every chunk's
// phase 1 (its k and v written at its rows of keys) before any chunk's phase
// 2 (its queries over every key, and the rest of the block on its rows).
type RowChunker interface {
	RowsChunk() int
	LayersPhase(lo, hi, pos, n, keys, phase int, x []float32, cs graph.RopeTables) bool
}

// LayerInputDevice is an optional device.Layer that takes a side input for
// every row beside the residual (LayerPlan.SideW floats a row, row-major),
// which each block reads its slice of. The caller sets them before every Layers or
// LayersRows call whose rows they belong to; the device reads them during
// that call only.
type LayerInputDevice interface {
	SetLayerInputs(in []float32)
}

// RopeMarksDevice is an optional device.Layer told a sequence's rotary marks
// where they change (graph.OpRopePos): slot's count, then its marks of
// graph.MarkWords words. Its rotary tables turn each row by its cache
// position and its sequence's marks, so no call states a row's positions.
type RopeMarksDevice interface {
	SetSeqMarks(slot int, block []uint32) error
}

// PromptDevice is an optional device.Layer told that the calls that follow
// are a prompt's until it is told they are not: every call of a chunked
// prompt (a prompt of tokens or of mixed spans, an embedding run, and a
// speculation step's rows when they go as a prompt chunk) -- its chunks, a
// chunk's rows retried one at a time, the head over its last row -- and a
// batch slot's prompt, its last token's one-row step included. A one-row
// call is not a step by its width alone. A prompt the instance runs as decode
// steps, a token at a time, is steps.
type PromptDevice interface {
	SetPrompt(on bool)
}

// RowsDevice is an optional device.Layer that runs ONE decode step for several
// independent sequences at once, so the weights are read once for all of them.
//
// It runs blocks [lo, hi), which may be a run of a split placement: the host or
// another device runs the blocks around it, and x carries the residual in and
// out. head is non-nil only when hi is the last block and this device holds
// the projection.
//
// Row r is a sequence at position pos[r] whose history occupies cache slots
// slot[r]-pos[r] .. slot[r]; the step writes its key and value at slot[r].
// seqLen is the slots one sequence spans: row r is sequence
// (slot[r]-pos[r])/seqLen of the session's batch, which is where a recurrent
// block keeps its state. x is len(pos) rows of the residual stream, cs one
// rotary table per row of each table the model states (RopeTables). With a head, head.Tokens gets each row's greedy token,
// and with head.RowLogits set head.Logits gets each row's logits. Rows may
// belong to one sequence, as long as they are its next positions, each once
// and in any row order: a prompt laid out as rows at positions p..p+L-1 of the
// same slots is a causal prefill, because every row's key and value are
// written before any row attends and a recurrent block steps a sequence's
// rows in position order. False means nothing ran, and the device's Err
// (ErrReporter) says why.
type RowsDevice interface {
	LayersRows(lo, hi int, pos, slot []int, seqLen int, x []float32, cs graph.RopeTables, head *device.Head) bool
}

// RowsWidther is a RowsDevice that states how many rows one LayersRows call
// can take: RowsWidth(want) is the widest step of at most want rows whose
// batched scratch every device holding a block holds or can build in its
// budget now, 0 when not even the narrowest fits. A caller filling steps
// (engine.Scheduler) keeps under it, since a step wider than the scratch is
// refused rather than split.
type RowsWidther interface {
	RowsWidth(want int) int
}

// RowsRoomer is a RowsDevice that says, before a step runs, whether every
// device holding a block has room for it: the scratch a step of rows rows
// runs in and a recurrent state for each of seqs sequences, built or grown
// now within the device's budget, and with head -- the head the step will hand
// LayersRows, nil when the host projects -- the per-row head on the device
// holding it. A step it has no room for is refused before anything runs, so a
// caller asks first and moves its blocks to the CPU rather than fail the step. An
// error is a step whose scratch does not build whatever the room -- a kernel
// the device refused, the head not on it -- which no move gives room: the
// caller returns it.
type RowsRoomer interface {
	RowsRoom(rows, seqs int, head *device.Head) (bool, error)
}

// KVShareDevice is a device whose KV pages the prefix cache can name and map
// (engine/device/gpu/kvshare.go): PublishKV names the session's page of block li
// by key, held by the session; MapKV puts the page key names into the
// session's page, the sequence then written to end at least, no byte moved,
// and is false when no page answers to key. A write into a named page copies
// it first. Each li is a HistoryKey: a history past a block's rows is named
// on the device holding the block.
type KVShareDevice interface {
	PublishKV(li, page int, key string) bool
	MapKV(li, page int, key string, end int) bool
	// PublishKVs is PublishKV for many names in one call: name i is block
	// lis[i]'s page pages[i] by keys[i]. False when any was refused.
	PublishKVs(lis, pages []int32, keys []string) bool
	// SharePage is the positions one of block li's pages holds on the device, 0
	// where it names none: a page is named by the caller's key only where
	// the two cut the history alike.
	SharePage(li int) int
}

// KVHomeDevice is a KVShareDevice whose named pages go home with their
// block: ReleaseLayersHome is ReleaseLayers, and every page a block gives up
// that the device names, and every restore point it keeps (RecShareDevice),
// is handed to home first; UploadKV writes such a page into the session's
// page of block li and names it key there, the sequence then written to end
// at least, the pages below it the session's.
type KVHomeDevice interface {
	ReleaseLayersHome(lo, hi int, home gpu.Homer)
	UploadKV(li, page int, key string, k, v []float32, end int) bool
}

// RecShareDevice is a device that keeps a linear block's restore points where
// its state lives (engine/device/gpu/recshare.go): SnapRec copies the session's
// state of block li into the snapshot named key, at the store index n the
// host keeps such a point under, HasRec says one is kept, and LoadRec copies
// it into the session's state. Nothing crosses the bus.
type RecShareDevice interface {
	SnapRec(li, n int, key string) bool
	// SnapRecs is SnapRec for every block of lis at one point, in one call.
	SnapRecs(lis []int32, n int, key string) bool
	HasRec(li int, key string) bool
	LoadRec(li int, key string) bool
}

// device.Named is an optional device.Layer made of several named devices (the
// names -devices gives them; see DeviceName). It places a block or the head on
// the device a placement names, says where each went, and pins a block where
// it is.
// KVPrewarmer is a device whose paged KV pool can grow ahead of the history
// written into it. PrewarmKV makes room for positions more positions in every
// placed block's pool where the device's budget has it free -- without paging
// weights out and without giving the pages to any sequence -- so the first
// prompt an instance runs does not grow the pool inside its own time.
type KVPrewarmer interface {
	PrewarmKV(positions int)
}

// KVRoomer is a device that says how many more positions of attention
// history it takes without evicting a page, and the positions a page holds:
// a sequence takes whole pages (gpu.GPU.KVRoom).
type KVRoomer interface {
	KVRoom() (positions, page int)
}

// KVExpecter is a device whose paged KV pool can grow ahead for one prompt.
// ExpectKV makes room for positions more positions in every pool of a block
// the caller's history is on, as PrewarmKV does, and keeps none ahead past
// them: a prompt of many chunks grows each pool once rather than doubling it
// chunk after chunk.
type KVExpecter interface {
	ExpectKV(positions int)
}

// BlockMover is a device.Named that moves a placed block to another of its
// devices itself, the session's history copied from the source's pages into
// the target's without a round trip through host memory (gpu.GPU, move.go).
type BlockMover interface {
	// StageBlock prepares block li on the named device -- weights uploaded,
	// kernels built, room for positions of history -- without routing it
	// there. It is safe beside the
	// session's own steps on the block's current device, so a move's
	// preparation overlaps the tokens before it. False means not staged.
	StageBlock(li int, to string, p *device.LayerPlan, w *device.LayerWeights, positions int) bool
	// StageHead prepares the output projection on the named device the same
	// way, for a move that will leave none of the session's blocks beside it.
	StageHead(to string, h *device.Head) bool
	// Unstage frees what StageBlock prepared on blocks [lo, hi), and what
	// StageHead prepared, that no move committed.
	Unstage(lo, hi int)
	// MoveBlock routes block li to the named device with the session's
	// history at pos positions, between steps. Moved false with no error is
	// the target refusing the block, which stays where it was. An error that
	// is ErrNotDirect changed nothing: the caller moves the block itself. w
	// nil asks for the staged copy, and ErrNotStaged says there is none.
	MoveBlock(li int, to string, p *device.LayerPlan, w *device.LayerWeights, pos int) (gpu.BlockMoved, error)
	// RetireMoved frees what the MoveBlocks since the last call left on their
	// sources, after the caller has moved what it is moving.
	RetireMoved()
	// TakenStaged counts the blocks StageBlock prepared that the session's
	// commits took as they were (MoveBlock, or an offer of the block to the
	// device it was staged on), never preparing them again.
	TakenStaged() int
}

// The optional capabilities a device.Layer may have, asked for by type
// assertion. One method each: test devices implement some and not others.

// ActWindower takes the activation amax window the session's scale choice
// uses (SetActWindow).
type ActWindower interface{ SetActWindow(n int) }

// ModelCloser is a ModelOwner told when an instance holding it closes: the
// last such release gives back everything the model placed, the pages the
// prefix cache names there too, handing each to home first when it is set.
// ForgetModel is an instance that let the device go while it lived
// (ReleaseModel), and so kept what the pages the prefix cache name there,
// no longer keeping it: it holds the model again, or it is closing. Once no
// instance holds the model and none that let it go lives, what they kept
// goes, as CloseModel's last release does.
type ModelCloser interface {
	CloseModel(model uint64, home gpu.Homer)
	ForgetModel(model uint64, home gpu.Homer)
}

// ModelTier is a device that serves several models by handing each its own
// tier over the same hardware: ForModel is the device model's blocks are
// offered to, the same one for every instance of the model.
type ModelTier interface {
	ForModel(model uint64) device.Layer
}

// ErrReporter says why the device's last call refused. A session's says why
// its own last call did, never another session's.
type ErrReporter interface{ Err() string }

// CutDevice is a device holding one half of a block cut in two
// (graph.Cut, LayerPlan.Cut): the next call's cut row, its rows' crossing
// values end to end -- written by the call whose last block is a first half,
// read by the call whose first block is a second half.
type CutDevice interface{ SetCut(cut []float32) }

// FormDevice is a device whose code for a call of rows is chosen by its
// rows, told the rows of the call whose code the next prompt calls run
// (0 for each call's own): a restored prompt's rows run as the chunk that
// computed them in a fresh pass, so they sum in its order.
type FormDevice interface{ SetForm(rows int) }

// SplitPlacer composes a block's routed experts apart, the graph
// graph.SplitRouted makes, beside the block's own form.
type SplitPlacer interface {
	PrepSplit(li int, p *device.LayerPlan) bool
}

// SplitRunner runs a block's routed experts apart over one row: row what
// they read, sum what it writes their weighted sum to, picks the experts
// it runs in place of the selection the block makes, which must be want:
// agreed is false, having written nothing, where it is not.
type SplitRunner interface {
	RunSplit(li, pos int, sum, row []float32, want, picks []uint32) (agreed, ok bool)
}

// TokenReader takes the tokens of the rows the next call runs, for the
// blocks that read them (an n-gram block's hash).
type TokenReader interface{ SetTokens(toks []int32) }

// TableReader reads the call's rotary tables (RopeTables) rather than making
// its own from the positions.
type TableReader interface{ ReadsTables() bool }

// RunFailer is a device whose last call failed with an error of its own (a
// page that could not be read), which the step returns as it is.
type RunFailer interface{ RunErr() error }

// PromptRows is a device told which rows a prompt chunk's call (Layers with
// n > 1) runs: the sequence slot names, the chunk's first row base in the
// prompt (-1 for none), and whether the prompt's rows attend both ways.
type PromptRows interface {
	SetPromptRows(slot, base int, bidir bool)
}

// Fuser is a device that runs a run of its blocks as one fused region,
// on or off (SetFusion), counting the runs it fused (FusedRuns).
type Fuser interface {
	SetFusion(on bool)
	FusedRuns() int64
}

// PrefillPhases is a device whose workers run a prompt as a phase of their
// own: BeginPrefill starts one, on its efficiency cores where e asks for them
// and it has them (and says so), EndPrefill ends it.
type PrefillPhases interface {
	BeginPrefill(e bool) bool
	EndPrefill()
}

// KVMigrator is a device's half of moving block li's history of pos
// positions to or from another device (device.Layer.MigrateKV): toDevice takes
// k and v into its history, else gives its history into them.
type KVMigrator interface {
	MigrateKV(li int, k, v []float32, pos int, toDevice bool) bool
}

// KVRangeMigrator is a KVMigrator that moves part of a history: positions
// [from, pos), their rows in k and v from position from. A move copies the
// positions a block will not write again ahead of its commit and the rest
// at it. False is a range the device cannot move on its own; the caller
// moves the whole history.
type KVRangeMigrator interface {
	MigrateKVRange(li, from, pos int, k, v []float32, toDevice bool) bool
}

// HistoryMigrator is a device's half of moving block li's history h past
// its rows' (history 0, KVMigrator's) with them: e holds the entries pos
// positions closed, in order, one each period positions the block's graph
// appends at; toDevice takes them into the device's history h, else gives
// it into e.
type HistoryMigrator interface {
	MigrateHistory(li, h int, e []float32, pos int, toDevice bool) bool
}

// HistoryCopier is a device keeping copies of histories the CPU device
// writes, for blocks placed on it that read them, and reading its own
// blocks' histories for the CPU device's copies of them: a history read
// across the CPU and a card. Block li's history h is its rows' (h 0) or one
// past them (graph.Graph.KeptHistories). A rows' history crosses as rows,
// [n][kvRow] float32 in k and v, the first row from's; one past them as its
// entries in k alone, each its keys and then, where its values are not its
// keys, its values, the first entry the one at or past from
// (cpudev.History.MigrateHistory's layout). Each side pages its copy at its
// own page size.
type HistoryCopier interface {
	// CopyFrom is the first position of the sequence at base of block li's
	// history h that the copies of it here lack, at most start and at the
	// start of the page it falls in there; false where no copy of it is
	// held here.
	CopyFrom(li, h, base, start int) (int, bool)
	// CopyRows writes positions [from, to) of that history, from a position
	// CopyFrom gave or one no call reads below, into every copy of it here;
	// start is where the call about to run writes from.
	CopyRows(li, h, base, from, start, to int, k, v []float32) bool
	// ReadRows reads positions [from, to) of block li's history h, the
	// device's own, into k and v.
	ReadRows(li, h, base, from, to int, k, v []float32) bool
}

// RecMigrator is a device's half of moving block li's recurrent state
// (device.Layer.MigrateRec): toDevice takes conv and state, else gives its own
// into them.
type RecMigrator interface {
	MigrateRec(li int, conv, state []float32, toDevice bool) bool
}

// RunCloser is a device that keeps a region open across its calls (the CPU's
// fused pool region); CloseRun closes it before another device runs.
type RunCloser interface{ CloseRun() }

// HostReserver is how many bytes of the host's memory the device holds now (an
// integrated GPU's blocks, KV and scratch), which the host's page and expert
// budgets leave room for. It moves with placement, so the instance attaching
// it re-reads it whenever a block moves (Instance.SetPageBudget,
// Instance.SetMemBudget).
type HostReserver interface{ HostReserved() uint64 }

// Attacher hands out a view carrying one session's own history (a session).
type Attacher interface{ Attach() device.Layer }

// Placer brackets a instance's whole offer sequence, so two placing at once do
// not interleave against one budget.
type Placer interface {
	BeginPlacement()
	EndPlacement()
}

// BlockPlanner is told how many blocks a placement will offer, so a model that
// fits is spread across the devices rather than filling the first.
type BlockPlanner interface {
	// PlanBlocks says n blocks are about to be offered, and what the
	// placement must leave room for besides their weights: history, what the
	// session's context will hold on them, and head, the output projection
	// with the input rows' tables beside it, which one device holds whole.
	// It answers whether some device could hold the head with none of the
	// placement's blocks on it.
	PlanBlocks(n int, history, head uint64) bool
}

// RunPlacer places the runs a placement's plan steers to its devices side by
// side: each device's run offered from a goroutine of its own between
// BeginRuns and EndRuns, where an offer goes to its run's device alone and
// declines rather than trying another. What a run declined, and the rest of
// that run, the caller offers one block at a time after EndRuns.
type RunPlacer interface {
	// PlannedRuns is blocks [lo, hi) cut into the runs the plan (PlanBlocks)
	// steers to one device each, in order, every device in one run at most:
	// nil where the plan does not cover them yet, or names one device.
	PlannedRuns(lo, hi int) [][2]int
	// BeginRuns takes the devices for model's offers side by side; false
	// where it cannot, and nothing is held.
	BeginRuns(model uint64) bool
	EndRuns()
}

// PagePlanner is told the whole bytes of each block a placement will offer,
// in order, after PlanBlocks, and answers whether its devices hold every one
// whole beside the history and the head PlanBlocks named. Where they do
// not, the pages every token reads -- the head, the dense blocks, the
// mixtures' bases -- take the room first, and the routed experts' pages
// share what is left: the caller offers every mixture block with its
// experts paged (LayerPlan.PageExperts).
type PagePlanner interface {
	PlanPages(blocks []uint64) bool
}

// SpaceSizer is a device whose expert page spaces take what a placement
// leaves once everything that outranks them has its room: the head, the
// code composed beside the blocks, the history grown ahead. SizeSpaces
// makes a space the placement's later charges gave back again from what is
// left.
type SpaceSizer interface {
	SizeSpaces()
}

// RefusalReporter lists the blocks the caller runs on the device whose last
// reservation for it refused, so room is made there.
type RefusalReporter interface{ Refused() []int }

// Spiller moves a block onto a later device when the one holding it is full.
type Spiller interface{ SpillAfter(li int) bool }

// RoomReporter moves whenever any device may have gained room.
type RoomReporter interface{ RoomGen() uint64 }

// RoomAsker says what block li's last offer asked of a card, placed or
// refused -- its weights, its history or recurrent state, its norms -- and
// whether it was offered one: what a block takes on a card, which its
// weights alone do not order.
type RoomAsker interface{ RoomAsked(li int) (uint64, bool) }

// OptionalFormer forms again the optional parts a device gave back for room
// (the rows' walks), where the room they take is left past its blocks and
// the history's next growth, as a placement forms them.
type OptionalFormer interface{ FormOptional() }

// Squeezer is a device whose budget a floor on its free memory lowered below
// what it holds: until its blocks leave, Squeezed is true and it refuses the
// history a step reserves, so the caller relocates them. A caller with
// nowhere to move them calls SettleSqueeze, and the device pages its weights
// out to the lowered budget instead.
type Squeezer interface {
	Squeezed() bool
	SettleSqueeze()
}

// KVTrimmer shrinks a session's device history to what pos needs.
type KVTrimmer interface{ TrimKV(pos int) bool }

// HistoryKeeper is a device that keeps a session's history on it when asked:
// ReserveKVKept is ReserveKV answered by growth alone, no history sent to
// host memory for it, HistoryBack brings the session's history in host
// memory back, reporting whether none is left there, and HistoryAway is how
// many of its pages, per block, are in host memory.
type HistoryKeeper interface {
	ReserveKVKept(pos int) bool
	HistoryBack() bool
	HistoryAway() int
}

// SessionStepper runs one step for rows that belong to different sessions of
// one device, row i being sess[i]'s sequence at pos[i]: every block's weights
// are read once for all of them. sess are the views Attach handed out; each
// row's history stays its own session's. A session may take several rows --
// a prompt chunk riding beside the others' decoding -- as long as they are its
// next positions, each once, in any row order; they see each other causally,
// as RowsDevice's rows of one sequence do. x is the rows' residual and cs and
// cs their rotary rows, as RowsDevice's; the head, when set, works as for RowsDevice.LayersRows,
// LogitRows included.
type SessionStepper interface {
	LayersSessions(lo, hi int, sess []device.LayerRunner, pos []int, x []float32, cs graph.RopeTables, head *device.Head) bool
}

// RowTokens is a SessionStepper whose head, with RowLogits off, sets Tokens
// to each wanted row's greedy token (Head.LogitRows): a step whose rows take
// their largest logit alone reads no logits back.
type RowTokens interface{ RowTokens() bool }

// Pipeliner says how many devices a prompt chunk crosses. A device that
// answers more than one takes chunks wider than MaxDevicePrefillChunk and runs
// them in pieces of it, each piece one device behind the next, so the cards
// work at once instead of in turn.
type Pipeliner interface{ PipelineDepth() int }

// ChunkLimiter says how many rows of one prompt one device call takes, 0 for
// the device's own width: a device configured to take one row at a time
// answers 1, and the caller cuts its chunks to that.
type ChunkLimiter interface{ ChunkRows() int }

// ExpertHolder says whether the device holding block li holds its routed
// bank, so the host may give the bank's expert pages back with the block's
// page. A block whose experts run off the card (streamed, hybrid) does not.
type ExpertHolder interface{ HoldsExperts(li int) bool }

// FramesHolder is a tier whose devices page the blocks placed on them into
// frames of their own: FramesOf is the named device's over f, nil where it
// holds none.
type FramesHolder interface {
	FramesOf(dev string, f *jlm.File) *jlm.Frames
}

// FrameBudgeter is a tier whose devices' frames over f are capped by a page
// quota (LayerPlan.FrameBudget at placement): SetFrameBudget is a new one,
// 0 for unlimited, which every device holding frames over f is re-sized to.
type FrameBudgeter interface {
	SetFrameBudget(f *jlm.File, bytes uint64)
}

// HostPageReleaser says a placed block's host page can be given back.
type HostPageReleaser interface{ ReleasesHostPage(li int) bool }

// BlockHolder says block li is already placed for another session: offering it
// again shares the device's copy, so the caller need not read its weights.
type BlockHolder interface{ HoldsBlock(li int) bool }

// RecStepper counts the linear blocks whose recurrent state advanced in the
// last call, which decides whether a failed step may restart on the host.
type RecStepper interface{ RecSteps() int }

type RecRewinder interface {
	RecMark()
	RecRewind() bool
}

// RecRowKeeper is a device whose linear blocks keep a session's recurrent
// state after each of a call's first rows (RecKeepRows; zero keeps none) and
// can return it to any of them (RecRestoreRow): a speculation's rollback to
// its last accepted row, with no row run again.
type RecRowKeeper interface {
	RecKeepRows(rows int)
	RecRestoreRow(row int) bool
}

// RecKeepPreparer is a RecRowKeeper that prepares before its calls keep
// their rows: the forms that store them and room for calls of up to rows
// rows (RecKeepPrep), when a speculation starts -- never at a step.
type RecKeepPreparer interface {
	RecKeepPrep(rows int) error
}

// SizeDecliner is an optional device.Layer that can answer from a block's
// size alone that no device could hold it, before the caller reads it. total
// is every byte the block keeps resident; bank is the routed expert banks'
// share of it, which a device that streams the bank does not keep. A
// mixture block on a large model is gigabytes, so the read this saves is
// the whole cost of a refusal.
type SizeDecliner interface {
	DeclineSize(li int, total, bank uint64) string
}
