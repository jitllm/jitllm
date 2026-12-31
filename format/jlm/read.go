package jlm

import (
	"fmt"
	"os"
	"slices"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/jitllm/jitllm/internal/offheap"
)

// ReadThreads is how many concurrent ReadAt calls one page-in issues.
//
// A page fault is a queue of one. An NVMe is not saturated by one reader
// however large the request; it needs several requests outstanding, which one
// mmap fault cannot produce. Measured on an NVMe with 586 MiB pages: one
// ReadAt reaches under half the rate of sixteen concurrent ones, and an mmap
// fault falls between them. That ratio is why this package reads rather than
// maps.
const ReadThreads = 16

// File is an open container.
//
// It is read, not mapped: besides the rate above, mapping left residency to
// the kernel and to madvise's alignment rules (MADV_DONTNEED refuses an
// unaligned start and fails the whole call). Explicit reads make residency a
// decision this package makes and can be asked about.
type File struct {
	Path string
	H    *Header
	FP   Fingerprint
	// pages are the block pages' offsets and slots (Header.PagesOff).
	pages []pageEntry
	// reads counts readAt calls, the quantity the pager is priced in. Atomic
	// because EnsureRanges' run goroutines call it unlocked.
	reads int64
	// peakIO and readBytes are ReadConcurrency's and ReadBytes' counters:
	// the most requests ever outstanding at once, and the bytes asked for.
	peakIO, readBytes atomic.Int64
	// busyMu guards inIO, the requests outstanding now, and the wall the
	// file has had one outstanding (ReadBusy): busyNs closed stretches, and
	// busySince when the open one began.
	busyMu    sync.Mutex
	inIO      int64
	busyNs    time.Duration
	busySince time.Time
	// pagedBytes and pageFaults are what every frames over the file filled
	// and faulted (PagedBytes, PageFaults).
	pagedBytes, pageFaults atomic.Int64
	// readHook stands in for the file read, for a gate that holds or counts
	// reads; nil reads the file.
	readHook func(dst []byte, off int64) error
	// closers run at Close, before the handles go: the page cache's
	// frames over the file (onClose).
	closeMu sync.Mutex
	closers []func()
	// private is Private's value, under closeMu.
	private any
	// routerOnce, routerID and routerErr are RouterDigest's.
	routerOnce sync.Once
	routerID   string
	routerErr  error
	// seen marks, per page, the chunks read once already, under seenMu;
	// pageReads and readAgain count the reads and the bytes read again
	// (noteRead).
	seenMu               sync.Mutex
	seen                 [][]bool
	pageReads, readAgain atomic.Int64

	f *os.File
	// direct is a second handle opened O_DIRECT, used for page reads only (see
	// openDirect). nil when the filesystem refuses O_DIRECT, in which case
	// everything falls back to the buffered handle.
	direct *os.File
	meta   []byte // header through fingerprint; decodeKV slices Raw out of it
	// extent[i] is how much of page i its tensors use, rounded up to Align:
	// what a frame for it holds and what the budget is charged. A block
	// page's slot is its own block's already; an expert page's is the widest
	// bank's, so a narrower bank's tail is padding nothing reads. Nil means
	// every page is its slot.
	extent []uint64
	// expOwner[i] is the block page whose routed bank expert page i holds,
	// -1 for an expert page no bank reaches (WeightsPage). Filled beside
	// the extents, from the same walk of the table.
	expOwner []int32

	tab  []Entry
	byID map[tensorID]int
	cfg  *Config
	voc  *Vocab
}

// Frames is the memory a container's pages are read into: its frames, its
// budget and resident set, the dense region and the expert pages'
// reservation, and the read service that fills them. The File is the
// container itself -- its header, its table and where every page lies -- and
// reads into memory it is handed; it holds none of this.
type Frames struct {
	*frameCore
	// bit is this view's bit in each page's holders, asked the byte cap it
	// was given (0 unlimited), budget the share of it the pages may hold --
	// the always-resident dense region is held too and comes off the top
	// (pageShare) -- held the bytes of the pages it retains, recent the block
	// it used most recently (its MRU victim, -1 for none), and used and tick
	// its own order: when it last claimed each page.
	bit    uint64
	asked  uint64
	budget uint64
	held   uint64
	recent int
	used   []uint64
	tick   uint64
	// vict is the expert pages this view retains, in eviction order.
	vict victims
	// chunksIn is the chunks this view read from the file (ChunksIn).
	chunksIn int64
}

// frameCore is what every view of a model's frames shares: the pages and
// their frames, the readers, the pins and the free frames. holders[i] is the
// views retaining page i, views every view made.
type frameCore struct {
	sourceCore
	lockCore
	holders []uint64
	views   []*Frames
	// cache is the process's page cache these frames are its core of, and
	// cacheView its view, the pages no instance retains that it keeps
	// (PageCache.Frames); nil for frames no cache serves. heat is each
	// expert page's uses and uses the block pages' by class (every token's,
	// their own uses, prediction), class each page's; all of them atomic, so a token
	// counts without a lock. seen marks the pages read once already
	// (CacheStats.RereadBytes), under mu. inCache, cUsed and cLeaving are
	// the cache's books on this file's pages -- which it retains, in its
	// use order, and which are marked to go at their unpin -- and closing
	// that the file is closing; under cache.mu. ahead is the read aheads
	// admitting a page into cacheView, each added under cache.mu while the
	// file is not closing, so a close waits for them before the view goes.
	// instHeld is the bytes the instance views retain, published for the
	// cache's arithmetic.
	cache     *PageCache
	cacheView *Frames
	// loc is where these frames are (At).
	loc   Location
	heat  []atomic.Uint32
	uses  [3]atomic.Uint64
	class []uint8
	// reads0, paged0 and again0 are the file's read counts when the cache
	// took it, for CacheStats.
	reads0, paged0, again0 int64
	inCache                []bool
	cSize                  []uint64
	cUsed                  []uint64
	cLeaving               []bool
	closing                bool
	ahead                  sync.WaitGroup
	instHeld               atomic.Uint64
	// use is the readers' lock (Enter): shared while the frames fit, held
	// alone while they evict. leave and leaveShared are the releases, bound
	// once so Enter hands back the same func every call. inside counts the
	// readers in, shared those holding use shared, and refit says a budget
	// changed while one was; all three under mu.
	use                sync.RWMutex
	leave, leaveShared func()
	inside, shared     int
	refit              bool
	// file is the container these are the frames of; closed is that Close
	// ran.
	file   *File
	closed bool
	// denseLazy is DenseOnDemand's, and denseOf each dense entry read so far.
	denseLazy bool
	denseOf   map[*Entry][]byte
	// preStop and preDone are StartPreload's read behind the caller, and
	// preErr its error once preDone is closed.
	preStop, preDone chan struct{}
	preErr           error
	// forCache says the page cache is making these frames its own view,
	// which keeps only what its size admits: a preload asked of them waits
	// in preAsk for the first view an instance pages through (View), and
	// preView is the view it runs on.
	forCache bool
	preAsk   int
	preView  *Frames

	// mu is the one lock over residency: two States decoding on a container
	// that evicts would otherwise race in claim(). It guards pages, filled,
	// free, resident, recent, pins, pageTotal and the counters, and not the file
	// reads: EnsureRanges claims and pins under it, drops it, reads, and marks at
	// the end. On a model that fits it is one uncontended pair per block per
	// token.
	mu sync.Mutex
	// noHuge and nodeMask are this File's Placement; see SetPlacement.
	noHuge   bool
	nodeMask []uint64
	// nodes is a one-node mask for each of Placement.Nodes when they spread
	// the memory: expert page x is bound whole to nodes[x%len(nodes)]
	// (claim), the rest interleaved.
	nodes [][]uint64
	// pins[b] is how many leases hold block b resident. A pinned page is never
	// a victim; see Hold.
	pins []int
	// kept[b] is how many instances run block b from host memory; see Keep.
	kept []int
	// chunk is this File's fill granularity: the header's, or SetChunk's. It
	// is per-File because the residency bitmap is sized from it.
	chunk uint64
	// inPages and peakPages are PreloadDepth's: pages Preload has in flight.
	inPages, peakPages atomic.Int64
	// preloadRead stands in for EnsurePage in Preload, for a gate that holds
	// a page mid-read; nil is EnsurePage.
	preloadRead func(i int) error
	// preN counts running Preloads, for SetBudget to wait out
	// (settlePreload), under preMu; preCond is signalled as each ends.
	preMu   sync.Mutex
	preCond sync.Cond
	preN    int
	// waitNs is wall time a caller spent blocked in EnsureRanges waiting for
	// its runs to land: serial time on the decode path, which is what a
	// prefetch would have to hide. It is the only exposed-I/O number on the
	// host path; a rate over a wall that includes compute is only a floor.
	waitNs int64
	// filled[b][c] says chunk c of block b's page holds real bytes. A resident
	// page is not necessarily a FILLED page: see EnsureRanges.
	filled [][]bool
	// busy[b][c] says chunk c of block b is being read by a caller that
	// planned it (planRunsBusy); landed wakes the callers that joined it.
	busy   [][]bool
	landed sync.Cond
	// landedGen counts the landings landed broadcast (and Close), under mu:
	// a reader waits for it to move past the one its plan saw (awaitLanded).
	landedGen uint64
	// specOn, specHeld and specCap are the speculative occupancy (readsvc.go),
	// guarded by mu; spec is the queue and its workers.
	specOn   []bool
	specHeld int
	specCap  int
	spec     specSvc
	// demand reads a demanded selection's pages beside its caller
	// (readsvc.go).
	demand demandSvc

	rowReads atomic.Int64
	chunkIn  int64
	// spanBuf is planRuns' scratch for the chunk spans it sorts. Guarded by
	// f.mu, which planRuns holds for its whole body, so one array serves every
	// caller and a mixture's 24-range plan allocates nothing per token.
	spanBuf []run
	// dense holds every non-block weight and is always resident: the
	// embedding, the output projection and the norms. It is not small beside
	// the pages -- 217.8 MB against 38.9 MB pages on Llama-3.2-1B-Q4_K_M, and
	// a large vocabulary with an f32 head is most of a decode token's traffic
	// -- so every budget is charged for it before a page is read (pageShare).
	dense []byte
	pages [][]byte // one per block, nil when that page is not resident
	// offHeap and mapped are where frames and the dense region live (see
	// OnHeap): mapped is every live anonymous mapping, by its first byte,
	// each unmapped when the File lets go of it (release) and the rest at
	// Close. mem is the memory the frames were given (WithFrameMemory), and
	// memMapped every buffer of it they hold, by its first byte.
	offHeap   bool
	mapped    map[*byte][]byte
	mem       FrameMemory
	memMapped map[*byte][]byte
	// exp is the expert pages' reservation (exparena.go), nil before the
	// first expert page-in or where there is none; expNone says there is
	// none.
	exp     []byte
	expNone bool
	// expCom commits and drops the reservation's frames.
	expCom  offheap.Committer
	expHeld uint64
	// recycle is told the address range of every buffer whose bytes stop being
	// the ones a caller may have copied (OnRecycle), and recycled holds those
	// buffers until f.mu is dropped: the callback is not run under the lock.
	recycle  func(p unsafe.Pointer, n uintptr)
	recycled [][]byte
	// recycledSpare is the array flushRecycled handed back, kept for the next
	// retire so a page-in does not grow a fresh one. Guarded by mu.
	recycledSpare [][]byte
	// flushMu orders flushRecycled's callers, so the two arrays they swap
	// are never both out and a third made.
	flushMu sync.Mutex
	// fillFlat and busyFlat are every page's validity and busy maps, page b's
	// chunks at mapOff[b]..mapOff[b+1], made once for mapChunk's chunk size
	// (chunkMaps): a page-in takes its maps from them and allocates none.
	// Guarded by mu.
	fillFlat, busyFlat []bool
	mapOff             []int
	mapChunk           uint64
	// io is the page reader's worker pool (pageio.go), started on the first
	// page-in and stopped at Close.
	io pageIO

	// Frames are the page budget, and they are reused buffers. "The model fits"
	// means the budget holds every page, so nothing is ever evicted; below that
	// a page-in takes a free frame or evicts one. A frame is recycled rather than
	// reallocated so the resident set is this budget's, not the allocator's, and
	// the GC is not handed a page of garbage per fault.
	//
	// The budget is bytes, not a frame count, because pages differ in size
	// (the page table states each): each view's, and the frames' bound their
	// sum (bound).
	//
	// pageTotal is every page's size added up, computed once: page sizes are
	// fixed at conversion, so CanEvict does not re-walk them per token.
	pageTotal uint64
	// frameOf is the frame each block page takes while the budget is below
	// the pages (frameFor), computed with pageTotal: the largest page of its
	// size class, the block pages within half of that class's largest.
	// classFrames is one frame of each class added up, and topFrame the
	// largest.
	frameOf               []uint64
	classFrames, topFrame uint64
	// canEvict is "the budget is smaller than the pages", published so a caller
	// can ask once per token without taking f.mu. Written under it.
	canEvict atomic.Bool
	resident uint64 // page bytes currently held
	// free lists buffers by size so a page-in reuses rather than reallocates:
	// a fresh frame costs its page faults, a reused one none. freeBytes is
	// their total, and resident+freeBytes never exceeds the budget (take,
	// SetBudget); TrimFree hands every one back once a burst of page-ins ends.
	free      map[uint64][][]byte
	freeBytes uint64
	// fresh counts frames take allocated rather than reused: a page-in that
	// found no free frame of its size and paid for a new one's faults.
	fresh  int64
	faults int64
	// evicted counts the pages the budget made room by (evictOne), dropped
	// those given up while it had room: a block a device copied (DropPage),
	// a view let go (Release).
	evicted, dropped int64
	// expFaults and expEvicted are faults and evictions of expert pages alone.
	expFaults, expEvicted int64
}

// Open reads and validates a container's metadata. No page is read.
//
// Every offset in the file is checked before it slices anything (RULE 9).
func Open(path string) (*File, error) { return openAt(path) }

// FramesOption is a choice NewFrames makes for the frames it makes.
type FramesOption func(*framesOpts)

type framesOpts struct {
	offHeap, denseOnDemand bool
	mem                    FrameMemory
	budget                 uint64
	loc                    Location
	forCache               bool
}

// cacheView says the page cache makes the frames its own view.
func cacheView() FramesOption { return func(o *framesOpts) { o.forCache = true } }

// At says the frames are a device's at loc (a card's staging): where the
// page cache sends their pages (PageCache.Source).
func At(loc Location) FramesOption { return func(o *framesOpts) { o.loc = loc } }

// Budget is the frames' budget from the start (SetBudget), before a page is
// read: frames whose first reads -- a preload's among them -- come before a
// later SetBudget would read past it. 0 is unlimited.
func Budget(bytes uint64) FramesOption { return func(o *framesOpts) { o.budget = bytes } }

// DenseOnDemand leaves the dense region unread at NewFrames: a dense
// entry's bytes are read into the frames the first time a Span asks for
// them. For a device that takes blocks and not the embedding or the head --
// a card's frames -- the region would be the model's largest read for
// nothing.
func DenseOnDemand() FramesOption { return func(o *framesOpts) { o.denseOnDemand = true } }

// OnHeap keeps the frames and the dense region on the Go heap: the control
// arm for a measurement (see offheap.go). Expert pages stay in their
// reservation, where a bank is one view (exparena.go). The budget it is sized
// against keeps its collector reserve (sched.GCPlan.OnHeap).
func OnHeap() FramesOption { return func(o *framesOpts) { o.offHeap = false } }

// NewFrames is f's frames, the dense region read in: no page is.
func NewFrames(f *File, opts ...FramesOption) (*Frames, error) {
	o := framesOpts{offHeap: true}
	for _, opt := range opts {
		opt(&o)
	}
	h := f.H
	fr := &Frames{frameCore: &frameCore{file: f, offHeap: o.offHeap, mem: o.mem, denseLazy: o.denseOnDemand, loc: o.loc, forCache: o.forCache}, bit: 1}
	fr.views = []*Frames{fr}
	// The dense region is resident from here, unless it is read entry by
	// entry (DenseOnDemand).
	if fr.denseLazy {
		fr.denseOf = map[*Entry][]byte{}
	} else if fr.offHeap {
		fr.dense = fr.buf(int(h.DenseLen))
	} else {
		fr.dense = make([]byte, h.DenseLen)
	}
	// The default Placement, before the read faults the pages in; a model's own
	// SetPlacement re-places it afterwards.
	placeMemory(fr.dense, false, nil)
	if h.DenseLen > 0 && !fr.denseLazy {
		if err := f.readAt(fr.dense, int64(h.DenseOff)); err != nil {
			fr.dense = nil
			fr.unmapAll()
			return nil, fmt.Errorf("jlm: reading the dense region of %s: %w", f.Path, err)
		}
	}
	// One page space: the block pages 0..NBlocks-1, then the expert pages,
	// so the pager, residency map, chunk bitmap and eviction policy are
	// written once. Only pageAt knows.
	fr.pages = make([][]byte, f.NPages())
	fr.holders = make([]uint64, len(fr.pages))
	fr.used = make([]uint64, len(fr.pages))
	fr.free = map[uint64][][]byte{}
	fr.recent = -1
	// The container's own granularity (decodeHeader already validated it);
	// SetChunk overrides it before the first page is read.
	fr.chunk = h.Chunk
	fr.leave, fr.leaveShared = fr.exit, fr.exitShared
	if o.budget > 0 {
		fr.SetBudget(o.budget)
	}
	return fr, nil
}

// File is the container these frames hold the pages of.
func (f *Frames) File() *File { return f.file }

// openAt is Open. There is one version a container may be: a chain of
// migrations would be the only reason to read another, and there is none
// (migrate.go), so nothing below Version is read rather than refused.
func openAt(path string) (*File, error) {
	fh, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	st, err := fh.Stat()
	if err != nil {
		fh.Close()
		return nil, err
	}
	// The page handle. nil is supported (tmpfs and some network filesystems
	// refuse O_DIRECT) and costs only the second copy.
	direct := openDirect(path)
	size := uint64(st.Size())
	if size < HeaderBytes {
		fh.Close()
		closeDirect(direct)
		return nil, fmt.Errorf("jlm: %s is %d bytes, shorter than a header", path, size)
	}
	f := &File{Path: path, f: fh, direct: direct}

	hb := make([]byte, HeaderBytes)
	if _, err := fh.ReadAt(hb, 0); err != nil {
		fh.Close()
		closeDirect(direct)
		return nil, fmt.Errorf("jlm: reading the header of %s: %w", path, err)
	}
	h, err := decodeHeader(hb, size, Version)
	if err != nil {
		fh.Close()
		closeDirect(direct)
		return nil, err
	}
	f.H = h

	// One read for everything between the header and the dense region: the KV
	// block, the tensor table and the fingerprint are contiguous by construction
	// (Convert lays them out that way) and together are a few hundred KiB.
	metaEnd := h.DenseOff
	if metaEnd < HeaderBytes || metaEnd > size {
		fh.Close()
		closeDirect(direct)
		return nil, fmt.Errorf("jlm: metadata ends at %d in a %d-byte file", metaEnd, size)
	}
	f.meta = make([]byte, metaEnd)
	copy(f.meta, hb)
	if metaEnd > HeaderBytes {
		if _, err := fh.ReadAt(f.meta[HeaderBytes:], HeaderBytes); err != nil {
			fh.Close()
			closeDirect(direct)
			return nil, fmt.Errorf("jlm: reading the metadata of %s: %w", path, err)
		}
	}
	if f.pages, err = decodePages(f.meta[h.PagesOff:h.PagesOff+pageTableBytes(h.NBlocks)], h, size); err != nil {
		fh.Close()
		closeDirect(direct)
		return nil, err
	}
	if f.cfg, err = decodeConfig(f.meta[h.CfgOff : h.CfgOff+h.CfgLen]); err != nil {
		fh.Close()
		closeDirect(direct)
		return nil, err
	}
	if err = f.weightPagesValid(); err != nil {
		fh.Close()
		closeDirect(direct)
		return nil, err
	}
	if f.voc, err = decodeVocab(f.meta[h.VocOff : h.VocOff+h.VocLen]); err != nil {
		fh.Close()
		closeDirect(direct)
		return nil, err
	}
	if f.tab, err = decodeTable(f.meta[h.TabOff:h.TabOff+h.TabLen], h.NTensors, size); err != nil {
		fh.Close()
		closeDirect(direct)
		return nil, err
	}
	if err = f.verbatimBlocksValid(); err != nil {
		fh.Close()
		closeDirect(direct)
		return nil, err
	}
	if h.FPLen > 0 {
		if f.FP, err = decodeFP(f.meta[h.FPOff : h.FPOff+h.FPLen]); err != nil {
			fh.Close()
			closeDirect(direct)
			return nil, err
		}
	}
	// The index is keyed by identity and a duplicate is a refusal: an
	// unreachable weight is a model that loads and is wrong.
	f.byID = make(map[tensorID]int, len(f.tab))
	for i := range f.tab {
		e := &f.tab[i]
		id := tensorID{e.Role, e.Block, e.Index}
		if j, dup := f.byID[id]; dup {
			fh.Close()
			closeDirect(direct)
			return nil, fmt.Errorf("jlm: %v block %d index %d appears twice (%q and %q)",
				e.Role, e.Block, e.Index, f.tab[j].Name, e.Name)
		}
		f.byID[id] = i
	}
	if f.cfg != nil {
		if err := f.cfg.CheckQKNorm(f.historyBlocks(), func(r Role, b int32) bool {
			return f.Has(r, int32(f.cfg.PageOf(int(b))), -1)
		}); err != nil {
			fh.Close()
			closeDirect(direct)
			return nil, fmt.Errorf("%w (%s)", err, path)
		}
		// A prediction block is found by the statement; one it leaves out
		// would be weights nothing runs.
		if blocks, _ := f.cfg.statedBlocks(); len(f.cfg.Blocks.Of) != 0 {
			for i := range f.tab {
				if e := &f.tab[i]; e.Role == RolePredictProj && int(e.Block) >= blocks {
					fh.Close()
					closeDirect(direct)
					return nil, fmt.Errorf("jlm: %s: block %d stores a prediction block's projection past the %d blocks its graphs state",
						path, e.Block, blocks)
				}
			}
		}
	}
	// Every span is bounds-checked once, here, so a page-in on the hot path
	// is a read and a slice, not a validation.
	for i := range f.tab {
		e := &f.tab[i]
		qs, d, sc, err := spans(e.Type, e.Dims, e.NDim)
		if err != nil {
			fh.Close()
			closeDirect(direct)
			return nil, fmt.Errorf("jlm: %s: %w", e.Name, err)
		}
		// A split bank is checked sheet by sheet: its planes are NExpert spans
		// ExpPageSize apart, each inside the expert page it starts in.
		if expertPaged(e) {
			if err := h.checkSheets(e); err != nil {
				fh.Close()
				closeDirect(direct)
				return nil, fmt.Errorf("jlm: %s: %w", e.Name, err)
			}
			continue
		}
		for _, s := range [3]openAtRow{{e.QSOff, qs}, {e.DOff, d}, {e.SCOff, sc}} {
			if s.n == 0 {
				continue
			}
			if s.off+s.n > size || s.off+s.n < s.off {
				fh.Close()
				closeDirect(direct)
				return nil, fmt.Errorf("jlm: %s: span [%d,%d) past the %d-byte file",
					e.Name, s.off, s.off+s.n, size)
			}
		}
	}

	if err := f.measureExtents(); err != nil {
		fh.Close()
		closeDirect(direct)
		return nil, fmt.Errorf("jlm: %s: %w", path, err)
	}
	return f, nil
}

type openAtRow struct{ off, n uint64 }

// pageAt is where block li's page starts in the file and how many bytes it
// occupies: the bytes its tensors reach, at most its slot.
func (f *File) pageAt(li int) (off, size uint64) {
	off, size = f.pageSlot(li)
	if f.extent != nil && li < len(f.extent) && f.extent[li] > 0 {
		size = f.extent[li]
	}
	return off, size
}

// pageSlot is page li's offset in the file and its slot there, padding
// included: a block page's as the page table states it, an expert page's at
// the expert array's size.
func (f *File) pageSlot(li int) (off, size uint64) {
	if nb := int(f.H.NBlocks); li >= nb {
		return f.H.ExpDataOff + uint64(li-nb)*f.H.ExpPageSize, f.H.ExpPageSize
	}
	return f.pages[li].off, f.pages[li].size
}

// PageOff and PageSize are block page b's offset in the file and its slot
// there, padding included.
func (f *File) PageOff(b int) uint64  { return f.pages[b].off }
func (f *File) PageSize(b int) uint64 { return f.pages[b].size }

// BlockPageBytes is every block page's slot, padding included.
func (f *File) BlockPageBytes() uint64 {
	n := uint64(0)
	for _, p := range f.pages {
		n += p.size
	}
	return n
}

// LargestPage is the largest block page's slot, 0 for none.
func (f *File) LargestPage() uint64 {
	n := uint64(0)
	for _, p := range f.pages {
		n = max(n, p.size)
	}
	return n
}

// measureExtents fills f.extent from the tensor table: for each page, the
// furthest byte any of its tensors reaches, rounded up to Align so a page-in
// stays a direct read. Every expert page of a block holds that block's
// sheets, so its extent is the block's; the expert page size is the widest
// bank's, and a block of narrower formats leaves the rest of its pages unread.
func (f *File) measureExtents() error {
	ext := make([]uint64, f.NPages())
	own := make([]int32, f.H.NExpPages)
	for i := range own {
		own[i] = -1
	}
	for i := range f.Entries() {
		e := &f.Entries()[i]
		if e.Block < 0 || e.Role.Expanded() {
			continue
		}
		if expertPaged(e) {
			if err := f.sheetExtents(e, ext, own); err != nil {
				return err
			}
			continue
		}
		li := f.BlockOf(e)
		if li < 0 || li >= int(f.H.NBlocks) {
			continue
		}
		base, slot := f.pageSlot(li)
		qs, d, sc, err := spans(e.Type, e.Dims, e.NDim)
		if err != nil {
			return err
		}
		for _, s := range [3]openAtRow{{e.QSOff, qs}, {e.DOff, d}, {e.SCOff, sc}} {
			if s.n == 0 || s.off < base {
				continue
			}
			end := s.off + s.n - base
			if end > slot {
				return fmt.Errorf("%s ends %d bytes into a %d-byte page", e.Name, end, slot)
			}
			ext[li] = max(ext[li], end)
		}
	}
	for i := range ext {
		ext[i] = (ext[i] + Align - 1) &^ (Align - 1)
	}
	f.extent, f.expOwner = ext, own
	return nil
}

// sheetExtents raises the extent of each of bank e's expert pages to the
// end of its sheets there, and records in own which block page each of
// those expert pages belongs to.
func (f *File) sheetExtents(e *Entry, ext []uint64, own []int32) error {
	first := f.ExpertPage(e, 0)
	if first < 0 {
		return nil
	}
	nq, nd, nsc, sheets, err := sheetPlanes(e)
	if err != nil {
		return err
	}
	base, slot := f.pageSlot(first)
	var end uint64
	for _, s := range [3]openAtRow{{e.QSOff, nq}, {e.DOff, nd}, {e.SCOff, nsc}} {
		if s.n > 0 {
			end = max(end, s.off+s.n-base)
		}
	}
	if end > slot {
		return fmt.Errorf("%s ends %d bytes into a %d-byte expert page", e.Name, end, slot)
	}
	nb := int(f.H.NBlocks)
	for x := range int(sheets) {
		ext[first+x] = max(ext[first+x], end)
		own[first+x-nb] = int32(f.BlockOf(e))
	}
	return nil
}

// ExpertPageBytes is what one of block li's expert pages takes in a frame,
// the extent of its sheets, or 0 where the block has no expert pages.
func (f *File) ExpertPageBytes(li int) uint64 {
	if p := f.FirstExpertPage(li); p >= 0 {
		_, n := f.pageAt(p)
		return n
	}
	return 0
}

// FirstExpertPage is the page holding block li's expert 0, expert x's being
// x pages on, or -1 where the block has no expert pages.
func (f *File) FirstExpertPage(li int) int {
	b := f.PageOf(li)
	for i := range f.tab {
		e := &f.tab[i]
		if int(e.Block) != b {
			continue
		}
		if p := f.ExpertPage(e, 0); p >= 0 {
			return p
		}
	}
	return -1
}

// expertPage reports whether page index li is in the expert array.
func (f *File) expertPage(li int) bool { return li >= int(f.H.NBlocks) }

// ExpertPage is the page index holding expert x's sheet of bank entry e, or
// -1 when e is not split into expert pages or x is out of range. Pass it to
// EnsurePage, Hold and Sheet.
func (f *File) ExpertPage(e *Entry, x int) int {
	if !expertPaged(e) || f.H.ExpPageSize == 0 || e.QSOff < f.H.ExpDataOff {
		return -1
	}
	sheets, _ := sheetsOf(e.Dims, e.NDim)
	if x < 0 || uint64(x) >= sheets {
		return -1
	}
	p := int((e.QSOff-f.H.ExpDataOff)/f.H.ExpPageSize) + x
	if p >= int(f.H.NExpPages) {
		return -1
	}
	return int(f.H.NBlocks) + p
}

// WeightsPage is the block page whose blocks read page p: p itself where p
// is one of the block arrays' pages, and the bank's block page where p is an
// expert page of it, -1 where it is an expert page no bank reaches.
//
// It is the page and not a block because blocks may share one
// (Config.WeightsOf): PageOf names which blocks read it. It is the inverse a
// caller holding a page and asking whose it is needs -- a residency hook,
// which has a page and must find the blocks -- where ExpertPage runs the
// other way.
func (f *File) WeightsPage(p int) int {
	if p < 0 || p >= f.NPages() {
		return -1
	}
	if !f.expertPage(p) {
		return p
	}
	x := p - int(f.H.NBlocks)
	if x >= len(f.expOwner) {
		return -1
	}
	return int(f.expOwner[x])
}

// ExpertPaged reports whether e's sheets live in expert pages, which is when
// Span returns nothing for it and Sheet is how its bytes are reached.
func (f *File) ExpertPaged(e *Entry) bool { return expertPaged(e) && f.H.NExpPages > 0 }

// Sheet is expert x's sheet of bank entry e, three planes cut from its expert
// page, or nils when that page is not resident. Like Span, the slices belong
// to a frame the pager reuses: hold the page (Hold) for as long as they are
// read.
func (f *Frames) Sheet(e *Entry, x int) (qs, d, sc []byte) {
	li := f.file.ExpertPage(e, x)
	if li < 0 {
		return nil, nil, nil
	}
	buf := f.Page(li)
	if buf == nil {
		return nil, nil, nil
	}
	nq, nd, nsc, _, err := sheetPlanes(e)
	if err != nil {
		return nil, nil, nil
	}
	base, _ := f.file.pageAt(li)
	x0 := uint64(x) * f.file.H.ExpPageSize
	cut := func(off, n uint64) []byte {
		off += x0
		if n == 0 || off < base || off+n > base+uint64(len(buf)) {
			return nil
		}
		o := off - base
		return buf[o : o+n : o+n]
	}
	return cut(e.QSOff, nq), cut(e.DOff, nd), cut(e.SCOff, nsc)
}

// SheetRanges appends to rs the file ranges expert x's sheet of bank entry e
// occupies in its expert page: the planes Sheet cuts, and nothing else of the
// page.
//
// An expert page holds every bank's sheet for that expert -- gate, up and
// down side by side -- so a reader after one bank's sheet wants a part of the
// page. Taking the page whole read the other banks' bytes too, and a walk
// bank by bank over a staging too small to keep the page read every page
// once per bank.
//
// It returns rs unchanged for an entry whose sheets are not in expert pages,
// whose bytes Span reaches instead.
func (f *File) SheetRanges(e *Entry, x int, rs []Range) []Range {
	if !f.ExpertPaged(e) || f.ExpertPage(e, x) < 0 {
		return rs
	}
	nq, nd, nsc, _, err := sheetPlanes(e)
	if err != nil {
		return rs
	}
	base, size := f.pageAt(f.ExpertPage(e, x))
	x0 := uint64(x) * f.H.ExpPageSize
	for _, pl := range [3][2]uint64{{e.QSOff, nq}, {e.DOff, nd}, {e.SCOff, nsc}} {
		off := pl[0] + x0
		// The bound Sheet cuts to: a plane that leaves the page is read by
		// neither, so the device meets an empty plane rather than another
		// expert's bytes.
		if pl[1] > 0 && off >= base && off+pl[1] <= base+size {
			rs = append(rs, Range{Off: off, N: pl[1]})
		}
	}
	return rs
}

// PageBounds is block i's page offset and size, for a caller that needs to
// reason about where a tensor sits inside its page.
func (f *File) PageBounds(li int) (off, size uint64) { return f.pageAt(li) }

// StreamGroups is how many pieces a streamed block's routed selection should be
// uploaded in, as the converter computed it. Zero means the container predates
// the field and the caller should pick its own.
func (f *File) StreamGroups() int {
	if f == nil || f.H == nil {
		return 0
	}
	return int(f.H.StreamGroups)
}

// BlockOf is the page an entry's bytes live in, DenseBlock for an entry of
// no page.
func (f *File) BlockOf(e *Entry) int { return int(e.Block) }

// InDense reports whether e's bytes are in the dense region, which is read once
// and stays at one address until Close. Every other span is in a page frame,
// and the pager reuses a frame for another block's bytes once its page is out.
func (f *File) InDense(e *Entry) bool {
	return e.QSOff >= f.H.DenseOff && e.QSOff < f.H.DenseOff+f.H.DenseLen
}

// verbatimBlocksValid refuses a blocked tensor an older converter stored
// verbatim where this one packs it: an IQ4_NL tensor that is no row table
// (TypeIQ4), and a Retired type. It is reconverted rather than read.
func (f *File) verbatimBlocksValid() error {
	for i := range f.tab {
		e := &f.tab[i]
		switch {
		case e.Type == TypeIQ4NL && !f.RowTable(e):
			return fmt.Errorf("jlm: %v is IQ4_NL stored verbatim outside a row table, as converters before TypeIQ4 wrote it: reconvert the model", e.Role)
		case Retired(e.Type):
			return fmt.Errorf("jlm: %v is %v, a type older converters wrote and this reader refuses: reconvert the model", e.Role, e.Type)
		}
	}
	return nil
}

// RowTable says e is a row table, as its converter stored it
// (Tensor.RowTable): rows read one at a time from the file, never resident
// whole and never in the dense region or a page. A model-level tensor is
// in the dense region unless it is one, which sits after every page array,
// verbatim and row-major, so row r is RowBytes(e) bytes at
// QSOff + r*RowBytes(e). Qwen3.8-Flash-Next's n-gram table is one: 320
// million rows, of which a token reads sixteen.
func (f *File) RowTable(e *Entry) bool { return e.Block == DenseBlock && !f.InDense(e) }

// NPages is how many block pages this container has, both arrays together, and
// PageBytes how big one of them is.
func (f *File) NPages() int { return int(f.H.NBlocks) + int(f.H.NExpPages) }
func (f *File) PageBytes(li int) uint64 {
	if li < 0 || li >= f.NPages() {
		return 0
	}
	_, size := f.pageAt(li)
	return size
}

// ChunkBytes is the fill granularity the container states (Header.Chunk),
// Chunk where it states none. Frames fill at it unless told otherwise
// (Frames.SetChunk).
func (f *File) ChunkBytes() uint64 {
	if f.H == nil || f.H.Chunk == 0 {
		return Chunk
	}
	return f.H.Chunk
}

// frameFor is the frame block page b of size bytes takes, and what a page-in
// of it is charged: its own size where the budget holds every page, its size
// class's largest page while it is below them. Blocks differ in size (a
// Q4_K_M mixes Q6_K into some, a mixture's first blocks are dense, a
// picture's blocks are narrower than the text's), and a page-in under a
// budget takes the frame its victim left: frames of one size per class are
// what let every page-in reuse one rather than map a fresh frame and unmap
// another. An expert page takes its own size, from the expert arena where it
// has one. Callers hold f.mu.
//
// A budget too small to hold a frame of every class at once takes one class,
// the largest page's: a page-in of one class would otherwise evict the frame
// of another and map its own, on every page-in that crosses classes.
func (f *Frames) frameFor(b int, size uint64) uint64 {
	if f.file.expertPage(b) || !f.canEvict.Load() || b >= len(f.frameOf) {
		return size
	}
	if bd := f.bound(); bd > 0 && bd < f.classFrames {
		return max(size, f.topFrame)
	}
	return max(size, f.frameOf[b])
}

// sizeClasses is each block page's frame under a budget below the pages.
// The sizes from the largest down open a class wherever one is under half
// the last class opened, and a page's frame is its class's largest: at most
// twice the page, every page of a class in one frame size.
func sizeClasses(sizes []uint64) (class, tops []uint64) {
	desc := slices.Clone(sizes)
	slices.Sort(desc)
	desc = slices.Compact(desc)
	slices.Reverse(desc)
	for _, n := range desc {
		if len(tops) == 0 || n*2 < tops[len(tops)-1] {
			tops = append(tops, n)
		}
	}
	class = make([]uint64, len(sizes))
	for i, n := range sizes {
		for _, t := range tops {
			if t >= n {
				class[i] = t
			}
		}
	}
	return class, tops
}

// take is a frame of at least frame bytes for a page of size, cut to size: a
// free one of exactly size, else the smallest free one up to frame, else the
// smallest larger one the budget has room for, else a fresh one of frame
// bytes. Aligned, because an unaligned frame silently demotes its page-in to
// buffered I/O. Callers hold f.mu and made room for frame bytes.
func (f *Frames) take(size, frame uint64) []byte {
	if l := f.free[size]; len(l) > 0 {
		b := l[len(l)-1]
		f.free[size] = l[:len(l)-1]
		f.freeBytes -= size
		return b
	}
	bd := f.bound()
	if frame > size {
		best := uint64(0)
		for n, l := range f.free {
			if len(l) == 0 || n <= size || best != 0 && n >= best {
				continue
			}
			if n <= frame || (f.budget == 0 || f.held+n <= f.budget) && (bd == 0 || f.resident+n <= bd) {
				best = n
			}
		}
		if best > 0 {
			l := f.free[best]
			b := l[len(l)-1]
			f.free[best] = l[:len(l)-1]
			f.freeBytes -= best
			return b[:size]
		}
	}
	// Free frames no page-in can take give way first, so a mixture evicting
	// expert pages to fit a block page does not hold both.
	if bd > 0 && f.resident+f.freeBytes+frame > bd && f.resident+frame <= bd {
		f.trimFree(bd - f.resident - frame)
	}
	f.fresh++
	b := f.buf(int(frame))
	placeMemory(b, f.noHuge, f.nodeMask)
	return b[:size]
}

// FreshFrames is how many frames page-ins allocated rather than reused.
func (f *Frames) FreshFrames() int64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.fresh
}

// evictOne drops the most recently used resident block and returns its bytes to
// the free list. See EnsurePage for why MRU rather than LRU.
func (f *Frames) evictOne() bool {
	// The order is EvictsBefore, every pager's: expert pages first, least
	// recently used (vict), then the most recently used block page.
	victim := f.vict.first(f)
	if victim < 0 {
		victim = f.blockVictim()
	}
	if victim < 0 {
		return false
	}
	if gone, cached := f.unretainKept(victim); gone || cached {
		f.evicted++
		if f.file.expertPage(victim) {
			f.expEvicted++
		}
	}
	if f.recent == victim {
		f.recent = -1
	}
	return true
}

// blockVictim is the block page EvictsBefore takes first of those this view
// retains unpinned, -1 for none. Callers hold f.mu.
func (f *Frames) blockVictim() int {
	victim := -1
	var best Evictable
	for i := range min(f.nBlockPages(), len(f.pages)) {
		f.vict.visited++
		if !f.retains(i) || f.pinned(i) {
			continue
		}
		c := Evictable{ID: i}
		if i == f.recent {
			c.Far = 1
		}
		if victim < 0 || EvictsBefore(c, best) {
			victim, best = i, c
		}
	}
	return victim
}

// nBlockPages is the pages before the first expert page: every block page.
func (o *frameCore) nBlockPages() int { return int(o.file.H.NBlocks) }

// heldExpert puts page i, now retained by view v, in v's victims where it
// is an expert page. Callers hold f.mu.
func (v *Frames) heldExpert(i int) {
	if i >= v.nBlockPages() && v.used != nil {
		v.vict.add(v.used, len(v.pages), i)
	}
}

// stamp is page i claimed by this view now, in its use order. Callers hold
// f.mu.
func (f *Frames) stamp(i int) {
	f.tick++
	if f.used != nil {
		f.used[i] = f.tick
		f.vict.fix(f.used, i)
	}
}

// Visited is the pages this view's victim searches have read: a fault
// reads its few least recently used expert pages, not the file's.
func (f *Frames) Visited() int64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.vict.visited
}

// retains says this view holds page i. Callers hold f.mu.
func (f *Frames) retains(i int) bool { return f.pages[i] != nil && f.holders[i]&f.bit != 0 }

// retain charges resident page i to this view, where it is not already.
// Callers hold f.mu.
func (f *Frames) retain(i int) {
	if f.holders[i]&f.bit != 0 {
		return
	}
	n := uint64(cap(f.pages[i]))
	switch cv := f.cacheView; {
	case cv == nil:
	case f == cv:
		f.cache.add(f.frameCore, i, n)
	case f.holders[i]&cv.bit != 0:
		// The cache's page, now this view's: a bit, never a copy.
		f.holders[i] &^= cv.bit
		cv.held -= min(cv.held, n)
		cv.vict.remove(cv.used, i)
		f.cache.remove(f.frameCore, i, n, true)
	}
	f.holders[i] |= f.bit
	f.heldExpert(i)
	f.held += n
	f.noteInst()
}

// unretain gives page i up for this view; the frame goes back when no view
// retains it, which it reports. Callers hold f.mu.
func (f *Frames) unretain(i int) bool {
	gone, _ := f.unretainKept(i)
	return gone
}

// unretainKept is unretain, and also reports whether the cache kept the
// page no view retains now rather than its frame going back. Callers hold
// f.mu.
func (f *Frames) unretainKept(i int) (gone, cached bool) {
	if f.holders[i]&f.bit == 0 {
		return false, false
	}
	n := uint64(cap(f.pages[i]))
	f.holders[i] &^= f.bit
	f.vict.remove(f.used, i)
	f.held -= min(f.held, n)
	if f.isCache() {
		f.cache.remove(f.frameCore, i, n, false)
	}
	if f.holders[i] != 0 {
		f.noteInst()
		return false, false
	}
	if !f.isCache() && f.offerCache(i) {
		return false, true
	}
	f.unhold(i)
	return true, false
}

// bound is what the frames hold at most: every view's budget, 0 where one
// is unlimited. Callers hold f.mu.
func (c *frameCore) bound() uint64 {
	t := uint64(0)
	for _, v := range c.views {
		switch {
		case v == c.cacheView:
			t += v.held
		case v.budget == 0:
			return 0
		default:
			t += v.budget
		}
	}
	return t
}

// makeRoom evicts until size more bytes fit, or until nothing is left to evict.
// One page always fits: a budget below a single page is a configuration error
// the caller cannot recover from mid-token, and thrashing one page is strictly
// better than failing the read.
func (f *Frames) makeRoom(li int, size uint64) {
	// A shared reader's other readers hold spans of every page: what it reads
	// over a budget that narrowed goes when the last of them leaves (out).
	if f.budget == 0 || f.shared > 0 {
		if f.shared > 0 && f.held+size > f.budget && f.budget > 0 {
			f.refit = true
		}
		return
	}
	for f.held+size > f.budget {
		save := f.pages[li]
		f.pages[li] = nil // never evict the block being faulted in
		ok := f.evictOne()
		f.pages[li] = save
		if !ok {
			return
		}
	}
}

// pageShare is the bytes of pages a budget of asked leaves once the
// always-resident dense region is charged against it: those bytes are held
// too, so a budget spent entirely on pages is not a bound on anything.
// Unlimited (0) stays unlimited, and a budget at or below the region leaves
// the one-frame floor makeRoom keeps -- a budget below a single page is a
// configuration the caller cannot recover from mid-token either way.
//
// Frames that read the region entry by entry (DenseOnDemand) hold none of it
// here: what their Spans read is a device's staging for one upload, dropped
// at its end (DropDense), and charging it would shrink a card's staging
// budget while the card is uploading into it. Callers hold f.mu.
func (c *frameCore) pageShare(asked uint64) uint64 {
	if asked == 0 {
		return 0
	}
	if d := uint64(len(c.dense)); d < asked {
		return asked - d
	}
	return 1
}

// SetBudget caps how many BYTES the frames may hold at once: the block pages
// and the always-resident dense region together.
//
// It is the only knob: a budget that holds every page is the fully-resident
// configuration, and there is no paging-off mode. It is bytes because the
// page arrays have different sizes.
//
// The dense region comes off the top (pageShare), so the figure bounds the
// process rather than one of its two parts; a budget below the region leaves
// the pages their one-frame floor.
//
// Residency survives a re-budget (it is called twice on a normal load), so
// widening is free and narrowing evicts exactly the excess; nilling every
// page here once meant loading the model twice.
func (f *Frames) SetBudget(bytes uint64) {
	// After everything, unlocked: a preload's in-flight pages are pinned and
	// only leave once their reads land.
	defer f.settlePreload()
	// Deferred first, so it runs after the unlock: see flushRecycled.
	defer f.flushRecycled()
	f.mu.Lock()
	defer f.mu.Unlock()
	f.asked, f.budget = bytes, f.pageShare(bytes)
	f.setCanEvict()
	if bytes == 0 {
		return
	}
	// A reader in holds spans of pages it has not finished with: what they
	// leave over the budget goes when the last of them leaves.
	if f.inside > 0 {
		f.refit = true
		return
	}
	f.fit()
}

// Budget is the byte cap this view was given, 0 when unlimited, and
// ResidentBytes what its pages hold against it. The dense region holds the
// rest of it (PageBudget).
func (f *Frames) Budget() uint64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.asked
}

// PageBudget is the share of Budget left for pages once the always-resident
// dense region is charged against it (pageShare), 0 when unlimited.
func (f *Frames) PageBudget() uint64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.budget
}

// DenseHeld is the always-resident dense region these frames hold: the bytes
// every budget is charged for before a page is read. Frames that read the
// region entry by entry hold none of it here (DenseOnDemand).
func (f *Frames) DenseHeld() uint64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	return uint64(len(f.dense))
}

func (f *Frames) ResidentBytes() uint64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.resident
}

// ResidentPages is how many block pages are in memory.
func (f *Frames) ResidentPages() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	n := 0
	for i := range f.pages {
		if f.pages[i] != nil {
			n++
		}
	}
	return n
}

// RetainedPages is how many pages this view retains.
func (f *Frames) RetainedPages() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	n := 0
	for i := range f.pages {
		if f.retains(i) {
			n++
		}
	}
	return n
}

// ExpertFaults is Faults for expert pages alone.
func (f *Frames) ExpertFaults() (in, out int64) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.expFaults, f.expEvicted
}

// Faults is what the budget has cost: pages read in, pages evicted to make
// room for them.
func (f *Frames) Faults() (in, out int64) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.faults, f.evicted
}

// Dropped is the pages given up with the budget's room to keep them: a
// block's page once its device holds a copy (DropPage), a view's pages at
// its Release. A page read again after it was dropped is a page-in the
// budget did not cause.
func (f *Frames) Dropped() int64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.dropped
}

// readAt fills dst from off with ReadThreads concurrent requests. See the
// constant: the depth IS the rate on an NVMe.
func (f *File) readAt(dst []byte, off int64) error {
	// The direct handle only takes aligned work: page reads are aligned by
	// construction (DataOff, PageSize and alignedBuf frames), metadata is not,
	// and an unaligned O_DIRECT read returns EINVAL. Calls are counted because a
	// pread is priced per call, not per byte: a chunk dose that cut the bytes
	// 16x left the decode rate unchanged.
	f.countRead()
	if f.readHook != nil {
		return f.readHook(dst, off)
	}
	h := f.f
	if f.direct != nil && directOK(off, len(dst)) && aligned(dst) {
		h = f.direct
	}
	// The metadata reads above go through here too, unsplit.
	g := pieces(len(dst))
	if g < 2 {
		f.ioStart(len(dst))
		defer f.ioEnd()
		_, err := h.ReadAt(dst, off)
		return err
	}
	chunk := (len(dst) + g - 1) / g
	// Every worker's slice must also be aligned for the direct handle, so the
	// chunk is rounded up to a block.
	if h == f.direct {
		chunk = (chunk + Align - 1) &^ (Align - 1)
	}
	errs := make([]error, g)
	var wg sync.WaitGroup
	for w := 0; w < g; w++ {
		lo := w * chunk
		hi := min(lo+chunk, len(dst))
		if lo >= hi {
			continue
		}
		wg.Add(1)
		go func(w, lo, hi int) {
			defer wg.Done()
			f.ioStart(hi - lo)
			defer f.ioEnd()
			_, errs[w] = h.ReadAt(dst[lo:hi], off+int64(lo))
		}(w, lo, hi)
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}

// EnsurePage makes block i resident, reading it if it is not.
//
// The victim is the most recently used page, deliberately. Blocks are visited
// 0..N-1 every token, so on a cyclic scan through more blocks than frames LRU
// or a clock evicts the page needed soonest and faults every block every
// token. Belady's optimum
// evicts the page whose next use is furthest away, which on a cyclic scan is
// the one just used, giving N-F faults per token instead of N. This follows
// from model/'s ascending visit order; another order would degrade it toward
// the clock, not make it wrong.
func (f *Frames) EnsurePage(i int) error {
	if i < 0 || i >= len(f.pages) {
		return fmt.Errorf("jlm: block %d of %d", i, len(f.pages))
	}
	// The whole page is a plan of one range through EnsureRanges, which also
	// fills a frame that an earlier EnsureRanges left partially filled (an early return on
	// "already allocated" would not).
	//
	// The kernel's page cache is kept: posix_fadvise(DONTNEED) was tried and
	// measured several times slower on a large mixture, because the cache
	// serves the page-ins a token takes.
	off, size := f.file.pageAt(i)
	return f.EnsureRanges(i, []Range{{Off: off, N: size}})
}

// ReleasePages gives back every page AND the frame buffers behind them, so a
// container that is finished with its weights stops costing what it holds.
//
// DropPage alone frees nothing when there is a frame pool: nilling
// f.pages[i] only forgets which block is in a buffer the pool still owns. The
// budget is remembered, so a later page-in refills the same pool. The caller
// must re-bind anything pointing into a page afterwards; every span it
// handed out is now nil.
func (f *Frames) ReleasePages() {
	defer f.flushRecycled()
	f.mu.Lock()
	defer f.mu.Unlock()
	for i := range f.pages {
		if f.pages[i] == nil {
			continue
		}
		f.release(f.pages[i])
		f.pages[i] = nil
		f.dropFilled(i)
	}
	f.resident = 0
	for _, v := range f.views {
		v.held, v.recent = 0, -1
	}
	f.specOn, f.specHeld, f.busy = nil, 0, nil
	f.trimFree(0)
	if c := f.cache; c != nil {
		for i := range f.pages {
			c.remove(f.frameCore, i, 0, false)
		}
	}
	f.noteInst()
}

// DropPage releases block i's memory. The next Span on it reads nil until
// EnsurePage runs again. A held page stays: its frame is being read, and
// handing it to the next claim would put another page's bytes under the
// reader. So does a kept one (Keep).
func (f *Frames) DropPage(i int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if i < 0 || i >= len(f.pages) || f.pages[i] == nil || f.pinned(i) || (i < len(f.kept) && f.kept[i] > 0) {
		return
	}
	switch {
	case f.holders[i] == 0:
		if !f.offerCache(i) {
			f.unhold(i)
			f.dropped++
		}
	case f.isCache():
		// The cache's page goes by its own policy alone (Settle, letGo).
	case f.unretain(i):
		f.dropped++
	}
	if f.recent == i {
		f.recent = -1
	}
}

// dropFilled forgets page i's validity map. Callers hold f.mu.
func (f *Frames) dropFilled(i int) {
	if f.filled != nil {
		f.filled[i] = nil
	}
}

// chunkMaps makes the flat maps for the chunk size in force, once.
// Callers hold f.mu.
func (f *Frames) chunkMaps() {
	if f.mapOff != nil && f.mapChunk == f.chunkSize() {
		return
	}
	f.mapChunk = f.chunkSize()
	f.mapOff = make([]int, len(f.pages)+1)
	for b := range f.pages {
		f.mapOff[b+1] = f.mapOff[b] + f.chunksFor(b)
	}
	n := f.mapOff[len(f.pages)]
	f.fillFlat, f.busyFlat = make([]bool, n), make([]bool, n)
	f.busy = nil
}

// fillMap is page b's validity map, cleared. Callers hold f.mu.
func (f *Frames) fillMap(b int) []bool {
	f.chunkMaps()
	m := f.fillFlat[f.mapOff[b]:f.mapOff[b+1]:f.mapOff[b+1]]
	clear(m)
	return m
}

// unhold moves page i's frame to the free list and refunds what it was
// charged: the frame's capacity, which take may have given a page smaller
// than itself. Callers hold f.mu.
func (f *Frames) unhold(i int) {
	b := f.pages[i]
	f.unspec(i)
	if f.inExp(b) {
		f.dropExp(b)
	} else {
		f.putFree(uint64(cap(b)), b[:cap(b)])
	}
	f.forget(i)
}

// forget is page i no longer held by any view, its frame gone wherever the
// caller sent it. Callers hold f.mu.
func (f *Frames) forget(i int) {
	n := uint64(cap(f.pages[i]))
	for _, v := range f.views {
		if f.holders[i]&v.bit != 0 {
			v.held -= min(v.held, n)
			v.vict.remove(v.used, i)
		}
	}
	if cv := f.cacheView; cv != nil && f.holders[i]&cv.bit != 0 {
		f.cache.remove(f.frameCore, i, n, false)
	}
	defer f.noteInst()
	f.holders[i] = 0
	f.pages[i] = nil
	f.dropFilled(i)
	if f.resident >= n {
		f.resident -= n
	} else {
		f.resident = 0
	}
}

// pinned, hold and drop are the pin count. Callers hold f.mu.
//
// A pin is also how a read runs unlocked: EnsureRanges pins the block, drops
// the lock, reads into the frame and unpins, so the frame cannot be taken.
func (f *Frames) pinned(i int) bool { return i < len(f.pins) && f.pins[i] > 0 }

// Keep moves by d the count of instances that run block page i from host
// memory, which read its spans between their page-ins unpinned. A kept page
// is not dropped (DropPage): an instance placing the block on a device gives
// the page back only once no other runs it from here. It is still evicted
// under the budget like any unpinned page, which serialises its readers
// (CanEvict).
func (f *Frames) Keep(i, d int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if i < 0 || i >= len(f.pages) {
		return
	}
	if f.kept == nil {
		f.kept = make([]int, len(f.pages))
	}
	f.kept[i] = max(f.kept[i]+d, 0)
}

// Kept reports whether an instance keeps block page i (Keep).
func (f *Frames) Kept(i int) bool {
	if f == nil {
		return false
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	return i >= 0 && i < len(f.kept) && f.kept[i] > 0
}

func (f *Frames) hold(i int) {
	if f.pins == nil {
		f.pins = make([]int, len(f.pages))
	}
	if i >= 0 && i < len(f.pins) {
		f.pins[i]++
	}
}

func (f *Frames) drop(i int) {
	if i >= 0 && i < len(f.pins) && f.pins[i] > 0 {
		f.pins[i]--
		// A cached page its policy let go while it was pinned leaves now.
		if cv := f.cacheView; f.pins[i] == 0 && cv != nil && f.holders[i] == cv.bit && f.cache.leavingNow(f.frameCore, i) {
			cv.evictCached(i, false)
		}
	}
}

// Lease holds a block's page resident until it is released.
//
// Every span this package hands out is a slice of a reused frame, so a
// caller that keeps one across anything that can evict reads whichever block
// was faulted in next: fluent and wrong. Making bytes readable and using them
// are two steps, and a lease closes the window between them (a streamed
// expert bank ensures k sheets and uploads them one at a time).
//
// A zero Lease is valid and releases nothing, so a caller need not branch.
type Lease struct {
	f *Frames
	b int
}

// Hold makes rs readable in block b and pins the page until Release. Passing no
// ranges pins without reading, which is what a caller wants when the bytes are
// already there and only the frame is at risk.
func (f *Frames) Hold(b int, rs []Range) (Lease, error) {
	if f == nil || b < 0 || b >= len(f.pages) {
		return Lease{}, fmt.Errorf("jlm: block %d of %d", b, len(f.pages))
	}
	// The pin is taken before the read, and the order is the gate: the read
	// drops f.mu, so pinning afterwards could pin a recycled buffer claim()
	// handed back after an eviction. evictOne and makeRoom skip a pinned page,
	// so the frame the read fills is the frame the lease returns.
	f.mu.Lock()
	err := f.claim(b)
	if err == nil {
		f.hold(b)
	}
	f.mu.Unlock()
	f.flushRecycled()
	if err != nil {
		return Lease{}, err
	}
	if len(rs) > 0 {
		if err := f.EnsureRanges(b, rs); err != nil {
			f.mu.Lock()
			f.drop(b)
			f.mu.Unlock()
			return Lease{}, err
		}
	}
	return Lease{f: f, b: b}, nil
}

// Claim gives block b a frame, read into no further than it already was and
// pinned by nothing: where the block's tensors lie (Span) is known before
// their bytes are, as a device deciding whether to take the block needs.
// EnsureRanges fills it; until then its unread chunks hold whatever the frame
// held last.
func (f *Frames) Claim(b int) error {
	if f == nil || b < 0 || b >= len(f.pages) {
		return fmt.Errorf("jlm: block %d of %d", b, len(f.pages))
	}
	defer f.flushRecycled()
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.claim(b)
}

// HoldFilled pins block b and reports true when its whole page is already
// resident, and does nothing and reports false otherwise. It is Hold of the
// full page without the read, decided under one lock so the page cannot be
// evicted between the check and the pin -- which is what lets a caller take
// the warm pages inline and send only the cold ones out as reads in flight.
func (f *Frames) HoldFilled(b int) (Lease, bool) {
	if f == nil || b < 0 || b >= len(f.pages) {
		return Lease{}, false
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.holdFilled(b)
}

// HoldHeld is HoldFilled of a page this view holds already: it takes none
// from another view, so it evicts nothing. A selection pins the pages its
// view holds with it before it claims any other, so no claim of the
// selection's evicts a page the selection is about to read.
func (f *Frames) HoldHeld(b int) (Lease, bool) {
	if f == nil || b < 0 || b >= len(f.pages) {
		return Lease{}, false
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.pages[b] == nil || !f.retains(b) {
		return Lease{}, false
	}
	return f.holdFilled(b)
}

// holdFilled is HoldFilled under f.mu.
func (f *Frames) holdFilled(b int) (Lease, bool) {
	if f.pages[b] == nil || f.filled == nil || f.filled[b] == nil {
		return Lease{}, false
	}
	for _, ok := range f.filled[b] {
		if !ok {
			return Lease{}, false
		}
	}
	if f.claim(b) != nil {
		return Lease{}, false
	}
	f.hold(b)
	return Lease{f: f, b: b}, true
}

// HoldResident pins block b and reports true when it has a frame, however
// much of its page is read in -- a cut block's frame holds only the ranges
// its host share reads (Model.PageInRanges) -- and does nothing and reports
// false otherwise: a page nobody brought in is not claimed for the pin.
func (f *Frames) HoldResident(b int) (Lease, bool) {
	if f == nil || b < 0 || b >= len(f.pages) {
		return Lease{}, false
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.pages[b] == nil || f.claim(b) != nil {
		return Lease{}, false
	}
	f.hold(b)
	return Lease{f: f, b: b}, true
}

// Release drops the pin. It is idempotent so a deferred Release is safe beside
// an early one.
func (l *Lease) Release() {
	if l.f == nil {
		return
	}
	f, b := l.f, l.b
	l.f = nil
	defer f.flushRecycled()
	f.mu.Lock()
	defer f.mu.Unlock()
	f.drop(b)
}

// CanEvict reports whether this container's budget is smaller than its pages,
// which is the only state in which a page-in takes someone else's frame.
//
// It is the condition a caller serialises on: when the model fits, sessions
// read spans concurrently forever and no frame changes hands; below that, one
// session's page-in can take a frame another is reading, and no lock here
// can help because the spans were handed out earlier. It is an atomic
// because it changes only in SetBudget and is asked once per token.
func (f *Frames) CanEvict() bool { return f != nil && f.canEvict.Load() }

// Enter is a reader coming in, and returns its release, so every caller is
// one deferred line. Every span the frames hand out is a slice of a frame a
// page-in may reuse, and a reader holds its spans across a block's whole
// compute, which f.mu does not cover. Readers of frames that hold every page
// share the lock and run at once; readers of evicting frames hold it alone,
// one coarse lock over every such window (the CPU device's loop, a device's
// upload from them, a streamed expert's fill, a block's pass). While any reader is
// in, a budget change evicts nothing (SetBudget), and a shared reader's
// page-in never evicts: the last reader to leave fits the frames to the
// budget. Readers of different frames -- instances on two CPU devices --
// never wait on each other. It is not reentrant: an instance takes it once,
// at the entry a token, a prompt or a step comes in by. The releases are
// bound once at NewFrames: a method value written here is one heap object a
// token.
func (f *Frames) Enter() func() {
	if f == nil {
		return stayed
	}
	if !f.CanEvict() {
		f.use.RLock()
		if !f.CanEvict() {
			f.in(true)
			return f.leaveShared
		}
		f.use.RUnlock()
	}
	f.use.Lock()
	f.in(false)
	return f.leave
}

// stayed is Enter's release for no frames.
func stayed() {}

func (f *Frames) in(shared bool) {
	f.mu.Lock()
	f.inside++
	if shared {
		f.shared++
	}
	f.mu.Unlock()
}

// out is a reader leaving; the last one fits the frames to a budget that
// changed while readers were in.
func (f *Frames) out(shared bool) {
	// Deferred first, so it runs after the unlock: see flushRecycled.
	defer f.flushRecycled()
	f.mu.Lock()
	defer f.mu.Unlock()
	f.inside--
	if shared {
		f.shared--
	}
	if f.inside == 0 && f.refit {
		f.refit = false
		for _, v := range f.views {
			v.fit()
		}
	}
}

func (f *Frames) exit()       { f.out(false); f.use.Unlock() }
func (f *Frames) exitShared() { f.out(true); f.use.RUnlock() }

// fit evicts down to the budget and gives back the free frames beyond it.
// Callers hold f.mu, with no reader in.
func (f *Frames) fit() {
	if f.budget == 0 {
		return
	}
	for f.held > f.budget {
		if !f.evictOne() {
			break
		}
	}
	if !f.canEvict.Load() {
		f.dropSlack()
	}
	if b := f.bound(); b > 0 && f.resident < b {
		f.trimFree(b - f.resident)
	} else if b > 0 {
		f.trimFree(0)
	}
}

// dropSlack lets go of every page held in a frame larger than itself, frame
// and all, once the budget holds every page. A budget below the pages lends a
// page such a frame (take), and with every page fitting nothing evicts it, so
// the slack a squeeze left would stay: the frames would settle above where
// they were before it. Read again, each page comes back in a frame of its own
// size. Callers hold f.mu, with no reader in.
func (f *Frames) dropSlack() {
	for i, b := range f.pages {
		if b == nil || f.holders[i] == 0 || f.pinned(i) || f.inExp(b) {
			continue
		}
		if _, size := f.file.pageAt(i); uint64(cap(b)) <= size {
			continue
		}
		for _, v := range f.views {
			if v.recent == i {
				v.recent = -1
			}
		}
		f.unspec(i)
		f.forget(i)
		f.release(b)
		f.dropped++
	}
}

// setCanEvict recomputes the flag. Callers hold f.mu.
func (f *Frames) setCanEvict() {
	// Summed once: page sizes are fixed at conversion.
	if f.pageTotal == 0 {
		for i := range f.pages {
			_, size := f.file.pageAt(i)
			f.pageTotal += size
		}
		sizes := make([]uint64, min(len(f.pages), int(f.file.H.NBlocks)))
		for i := range sizes {
			_, sizes[i] = f.file.pageAt(i)
		}
		var tops []uint64
		f.frameOf, tops = sizeClasses(sizes)
		for _, t := range tops {
			f.classFrames += t
			f.topFrame = max(f.topFrame, t)
		}
	}
	evicts := false
	for _, v := range f.views {
		evicts = evicts || v != f.cacheView && v.budget != 0 && v.budget < f.pageTotal
	}
	f.canEvict.Store(evicts)
}

func (f *File) countRead() { atomic.AddInt64(&f.reads, 1) }

// Reads is how many readAt calls the pager has issued, the quantity a
// page-in is priced in; see readAt.
func (f *File) Reads() int64 { return atomic.LoadInt64(&f.reads) }

// PagedBytes is the bytes every frames over the file has filled, at each
// one's granularity, and PageFaults the pages they faulted: the model's
// reads on every device that pages it.
func (f *File) PagedBytes() uint64 { return uint64(f.pagedBytes.Load()) }
func (f *File) PageFaults() int64  { return f.pageFaults.Load() }

// ReadPayload is entry e's payload plane read from the file into memory of
// its own: a vector, read once by a model that holds no frames. A dense
// entry's other planes stay in the file.
func (f *File) ReadPayload(e *Entry) ([]byte, error) {
	nq, _, _, err := spans(e.Type, e.Dims, e.NDim)
	if err != nil {
		return nil, err
	}
	b := make([]byte, nq)
	if err := f.readAt(b, int64(e.QSOff)); err != nil {
		return nil, fmt.Errorf("jlm: %s: %v: %w", f.Path, e.Role, err)
	}
	return b, nil
}

// ReadWait is how long callers have been blocked in EnsureRanges waiting for
// reads. It is exposed serial time, not device busy time: two sessions
// waiting on the same I/O count it twice, as each really did stop.
func (f *Frames) ReadWait() time.Duration {
	if f == nil {
		return 0
	}
	return time.Duration(atomic.LoadInt64(&f.waitNs))
}

// Resident reports whether block i's page is in memory.
func (f *Frames) Resident(i int) bool {
	if f == nil {
		return false
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	return i >= 0 && i < len(f.pages) && f.pages[i] != nil
}

// Filled reports whether block i's whole page is in memory: Resident, and no
// range of it left unread by a partial EnsureRanges.
func (f *Frames) Filled(i int) bool {
	if f == nil {
		return false
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if i < 0 || i >= len(f.pages) || f.pages[i] == nil || f.filled == nil || f.filled[i] == nil {
		return false
	}
	for _, ok := range f.filled[i] {
		if !ok {
			return false
		}
	}
	return true
}

// LoadAll makes every block resident, reading the pages concurrently.
//
// It is a configuration, not a mode (paging is always on and a model that
// fits never evicts), and the baseline the paging curve is measured against.
func (f *Frames) LoadAll() error {
	// Pages are read one at a time and each is already split ReadThreads ways,
	// so the queue is full without a second level of fan-out competing for it.
	// The count is read once: pages is allocated at Open and only its
	// elements change.
	n := f.file.NPages()
	for i := 0; i < n; i++ {
		if err := f.EnsurePage(i); err != nil {
			return err
		}
	}
	return nil
}

// Close closes the container's handles. Its frames are closed apart
// (Frames.Close), first.
func (f *File) Close() error {
	f.closeMu.Lock()
	cs := f.closers
	f.closers = nil
	f.closeMu.Unlock()
	for _, fn := range cs {
		fn()
	}
	if f.f == nil {
		return nil
	}
	h, d := f.f, f.direct
	f.f, f.direct = nil, nil
	closeDirect(d)
	return h.Close()
}

// onClose has fn run when f closes.
func (f *File) onClose(fn func()) {
	f.closeMu.Lock()
	defer f.closeMu.Unlock()
	f.closers = append(f.closers, fn)
}

// Close gives back every frame, the dense region and the expert pages'
// reservation, and stops the read service. It is not concurrent with use:
// the slice header of f.pages is read without the lock on the hot path, so
// the elements are cleared and the header left immutable for the frames'
// life.
func (f *Frames) Close() {
	f.stopPreload()
	f.stopSpec()
	f.stopDemand()
	f.mu.Lock()
	l := f.locker
	f.mu.Unlock()
	f.UnlockExperts(l)
	defer f.flushRecycled()
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return
	}
	f.closed = true
	f.stopIO()
	// Every buffer goes, and the next allocation in this process may land on
	// any of these addresses: the dense region, the pages and the free frames.
	f.retire(f.dense)
	for _, b := range f.denseOf {
		f.retire(b)
	}
	for i := range f.pages {
		if f.pages[i] != nil {
			f.retire(f.pages[i])
		}
		f.pages[i] = nil
	}
	for _, l := range f.free {
		for _, b := range l {
			f.retire(b)
		}
	}
	// free is emptied rather than nilled: evictOne writes to it, and a write
	// to a nil map panics.
	f.filled, f.resident, f.recent = nil, 0, -1
	f.specOn, f.specHeld, f.busy = nil, 0, nil
	f.landedGen++
	if f.landed.L != nil {
		f.landed.Broadcast()
	}
	f.free, f.freeBytes = map[uint64][][]byte{}, 0
	f.dense, f.denseOf = nil, nil
	f.unmapAll()
	f.unmapExp()
}

// Config and Vocab are the container's own sections: everything a
// caller needs to know what this model is, in no other format's vocabulary.
func (f *File) Config() *Config { return f.cfg }

// TakesPictures reports whether a program of the container's front table
// reads a picture's pixels.
func (f *File) TakesPictures() bool { return f.cfg.Front.Reads(FrontInputPixels) }

func (f *File) Vocab() *Vocab { return f.voc }

// Find resolves a tensor by what it is: (role, block, index). index is -1 for
// every role but the per-expert ones.
func (f *File) Find(role Role, block, index int32) (*Entry, bool) {
	if i, ok := f.byID[tensorID{role, block, index}]; ok {
		return &f.tab[i], true
	}
	return nil, false
}

// tensorID is the addressing triple.
type tensorID struct {
	role  Role
	block int32
	index int32
}

// Has reports whether a role is present at all, which is how the reading side
// asks questions like "is the head tied" without a nil dance.
func (f *File) Has(role Role, block, index int32) bool {
	_, ok := f.Find(role, block, index)
	return ok
}

// Entries is every tensor, in file order.
func (f *File) Entries() []Entry { return f.tab }

// SpanLenOf is how many bytes a tensor's three regions occupy, without a File
// or the page: every length is arithmetic on the entry. Measuring with
// len(Span(e)) instead silently reports zero for an absent page.
func SpanLenOf(e *Entry) (qs, d, sc uint64) {
	nq, nd, nsc, err := spans(e.Type, e.Dims, e.NDim)
	if err != nil {
		return 0, 0, 0
	}
	return nq, nd, nsc
}

// SpanLen is SpanLenOf as a File method.
func (f *File) SpanLen(e *Entry) (qs, d, sc uint64) {
	nq, nd, nsc, err := spans(e.Type, e.Dims, e.NDim)
	if err != nil {
		return 0, 0, 0
	}
	return nq, nd, nsc
}

// Span returns a tensor's three device-layout regions.
//
// It returns nil for a block whose page is out: residency is explicit, so a
// caller that has not paged the block in gets nothing rather than a stall.
func (f *Frames) Span(e *Entry) (qs, d, sc []byte) {
	// A split bank is not one span: its sheets are in expert pages, one page
	// per expert. Sheet is how they are reached.
	if f.file.ExpertPaged(e) {
		return nil, nil, nil
	}
	nq, nd, nsc, err := spans(e.Type, e.Dims, e.NDim)
	if err != nil {
		return nil, nil, nil
	}
	var base uint64
	var buf []byte
	// The region is decided by the offset, not the block index: a block's
	// norms are stored in the dense region (alwaysResident), and looking for
	// them in a page that may be out would return nil.
	if f.file.InDense(e) && f.denseLazy {
		if base, buf = f.denseEntry(e, nq, nd, nsc); buf == nil {
			return nil, nil, nil
		}
	} else if f.file.InDense(e) {
		base, buf = f.file.H.DenseOff, f.dense
	} else {
		li := f.file.BlockOf(e)
		// One locked read of the frame pointer, not Resident followed by an
		// unlocked index, which could slice a page another caller nilled.
		if buf = f.Page(li); buf == nil {
			return nil, nil, nil
		}
		base, _ = f.file.pageAt(li)
	}
	cut := func(off, n uint64) []byte {
		if n == 0 || off < base || off+n > base+uint64(len(buf)) {
			return nil
		}
		o := off - base
		return buf[o : o+n : o+n]
	}
	return cut(e.QSOff, nq), cut(e.DOff, nd), cut(e.SCOff, nsc)
}

// DropDense lets dense entry e's bytes read on demand (DenseOnDemand) go: a
// device that copied them into memory of its own needs them no more, and the
// next Span of e reads them again. Frames that read the region whole keep it.
func (f *Frames) DropDense(e *Entry) {
	// Deferred first, so it runs after the unlock: see flushRecycled.
	defer f.flushRecycled()
	f.mu.Lock()
	defer f.mu.Unlock()
	b, ok := f.denseOf[e]
	if !ok {
		return
	}
	delete(f.denseOf, e)
	f.release(b)
}

// denseEntry is dense entry e's planes, read into the frames the first time
// and kept: the offset its buffer starts at and the buffer, or a nil buffer
// where the read failed.
func (f *Frames) denseEntry(e *Entry, nq, nd, nsc uint64) (uint64, []byte) {
	lo, hi := ^uint64(0), uint64(0)
	for _, s := range [3]openAtRow{{e.QSOff, nq}, {e.DOff, nd}, {e.SCOff, nsc}} {
		if s.n > 0 {
			lo, hi = min(lo, s.off), max(hi, s.off+s.n)
		}
	}
	if hi <= lo {
		return 0, nil
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if b, ok := f.denseOf[e]; ok {
		return lo, b
	}
	b := f.buf(int(hi - lo))
	if src := f.source.Load(); src != nil && src.copyDense(b, lo) {
		f.sourced.Add(int64(len(b)))
		f.denseOf[e] = b
		return lo, b
	}
	if err := f.file.readAt(b, int64(lo)); err != nil {
		f.release(b)
		return 0, nil
	}
	f.denseOf[e] = b
	return lo, b
}

// copyDense fills dst with the dense region's bytes from off where these
// frames hold the region whole, and reports whether they did. Callers hold
// the lock of the frames copying; this takes f's inside it, and nothing
// holding f's takes theirs.
func (f *Frames) copyDense(dst []byte, off uint64) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	base := f.file.H.DenseOff
	if f.closed || f.dense == nil || off < base || off-base+uint64(len(dst)) > uint64(len(f.dense)) {
		return false
	}
	copy(dst, f.dense[off-base:])
	return true
}

// Page is block i's whole page, or nil when it is not resident.
//
// The slice is a frame the pager reuses; holding it across anything that
// can evict reads whichever block was faulted in next. Hold(i, nil) is how a
// caller says it will still be reading.
func (f *Frames) Page(i int) []byte {
	f.mu.Lock()
	defer f.mu.Unlock()
	if i < 0 || i >= len(f.pages) {
		return nil
	}
	return f.pages[i]
}

// U32Bytes views a packed word slice as bytes without copying it.
func U32Bytes(v []uint32) []byte {
	if len(v) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4)
}

// Direct reports whether page reads bypass the kernel's page cache.
//
// It changes what a budget means: with buffered I/O every byte is resident
// twice (our frame and the kernel's cache, charged to the same cgroup), which
// sched.MemBudget's eight-tenths fraction leaves room for. Direct reads have
// no shadow, so that headroom can be spent on weights.
func (f *File) Direct() bool { return f != nil && f.direct != nil }

// checkSheets validates a split bank: every plane of expert 0's sheet lies
// inside one expert page, and the bank's last expert is still inside the
// expert array -- which bounds every sheet between, since they are the same
// offsets ExpPageSize apart.
func (h *Header) checkSheets(e *Entry) error {
	nq, nd, nsc, sheets, err := sheetPlanes(e)
	if err != nil {
		return err
	}
	if h.NExpPages == 0 || h.ExpPageSize == 0 {
		return fmt.Errorf("an expert bank in a container with no expert pages")
	}
	if e.QSOff < h.ExpDataOff {
		return fmt.Errorf("sheet at %d is before the expert pages at %d", e.QSOff, h.ExpDataOff)
	}
	first := (e.QSOff - h.ExpDataOff) / h.ExpPageSize
	start := h.ExpDataOff + first*h.ExpPageSize
	for _, s := range [3]openAtRow{{e.QSOff, nq}, {e.DOff, nd}, {e.SCOff, nsc}} {
		if s.n == 0 {
			continue
		}
		if s.off < start || s.off+s.n > start+h.ExpPageSize || s.off+s.n < s.off {
			return fmt.Errorf("plane [%d,%d) leaves its expert page [%d,%d)",
				s.off, s.off+s.n, start, start+h.ExpPageSize)
		}
	}
	if sheets == 0 || first+sheets > uint64(h.NExpPages) {
		return fmt.Errorf("%d sheets from expert page %d run past the %d pages", sheets, first, h.NExpPages)
	}
	return nil
}

// View is another view of f's frames, an instance's: it pages within its
// own budget (0 unlimited) in its own order over the pages every view
// shares, reading only a page no view holds, and a frame leaves only when
// no view retains it. Release gives the view's pages up.
func (f *Frames) View(budget uint64) (*Frames, error) {
	v, ask, err := f.view(budget, true)
	if ask > 0 {
		v.StartPreload(ask)
	}
	return v, err
}

// QuietView is View for an instance whose host pages nothing of the model,
// its blocks on cards that read their own: it reads nothing ahead, and a
// preload asked of f waits for the next View.
func (f *Frames) QuietView(budget uint64) (*Frames, error) {
	v, _, err := f.view(budget, false)
	return v, err
}

func (f *Frames) view(budget uint64, preload bool) (*Frames, int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return nil, 0, fmt.Errorf("jlm: the frames of %s are closed", f.file.Path)
	}
	used := uint64(0)
	for _, v := range f.views {
		used |= v.bit
	}
	bit := uint64(0)
	for k := range 64 {
		if used&(1<<k) == 0 {
			bit = 1 << k
			break
		}
	}
	if bit == 0 {
		return nil, 0, fmt.Errorf("jlm: %s has 64 views of its frames", f.file.Path)
	}
	v := &Frames{frameCore: f.frameCore, bit: bit, asked: budget, budget: f.pageShare(budget), recent: -1, used: make([]uint64, len(f.pages))}
	f.views = append(f.views, v)
	f.setCanEvict()
	if !preload {
		return v, 0, nil
	}
	ask := f.preAsk
	f.preAsk = 0
	return v, ask, nil
}

// Release gives up every page this view retains, and a view made by View
// with them: a page no other view retains goes back to the free frames. The
// frames' own view stays theirs.
func (f *Frames) Release() {
	f.mu.Lock()
	running := f.preView == f
	f.mu.Unlock()
	if running {
		f.stopPreload()
	}
	f.release1()
	if f.cache != nil {
		f.cache.idle(f.frameCore)
	}
}

func (f *Frames) release1() {
	defer f.flushRecycled()
	f.mu.Lock()
	defer f.mu.Unlock()
	for i := range f.pages {
		if f.retains(i) && !f.pinned(i) && f.unretain(i) {
			f.dropped++
		}
	}
	for k, v := range f.views {
		if v == f && k > 0 {
			f.views = append(f.views[:k], f.views[k+1:]...)
			break
		}
	}
	f.setCanEvict()
}

// Closed reports that the frames were closed.
func (f *Frames) Closed() bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.closed
}

// Shares says f and g are views of one model's frames: one set of pages,
// each page read once whichever view reads it.
func (f *Frames) Shares(g *Frames) bool { return g != nil && f.frameCore == g.frameCore }

// Held is the bytes of the pages this view retains.
func (f *Frames) Held() uint64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.held
}
