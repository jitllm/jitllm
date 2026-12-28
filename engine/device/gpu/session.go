package gpu

import (
	"slices"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/nn"
)

// A session is one sequence; a tier is one model. The per-sequence state (the
// KV cache, the recurrent state) belongs to the session, so several model.instances
// can share one tier's weights without writing each other's history. See
// .notes/design/device-sessions.md.
//
// nn.LayerDevice does not grow a session argument: model.State obtains its
// device through a type assertion, so Attach hands back a view that satisfies
// the same interface and carries the session with it.
//
// Sessions step on one device at once. A step (Layers, LayersRows, EmbedRows,
// ReserveKV and the like) takes the call locks of the devices it reaches
// shared (step), runs in a lane of its own (devsess.go) and submits on its
// own queue where the device has them, beside any other session's; what it
// changes of the device's -- pages, pool growth, a page-in -- is under the
// device's g.mu and waits for the submissions in flight where they could
// read it (inflight.go). Everything else -- placement, a release, a
// migration, the head -- changes what every step reads, takes the call locks
// exclusively (enter) and so runs with no step on any device.

// Attach returns a device view bound to a fresh session. Every instance that wants
// its own attention history calls it; two views on one GPU share the model's
// weights and kernels and nothing else.
//
// The zero session -- a caller that uses *GPU directly -- still works and is
// exactly the single-instance behaviour every existing gate measures.
func (g *GPU) Attach() nn.LayerDevice {
	s := &gpuSession{g: g, sid: g.sessions.Add(1)}
	// GPU is the nn.LayerDevice a caller gets, and a session the same device
	// bound to its own history.
	var (
		_ nn.LayerDevice   = g
		_ nn.NamedDevice   = g
		_ nn.RecRowsDevice = g
		_ nn.ModelOwner    = g
		_ nn.Ledger        = g
		_ nn.NamedDevice   = s
		_ nn.SplitDevice   = s
		_ nn.Session       = s
		_ nn.RecRowsDevice = s
		_ nn.ModelOwner    = s
		_ nn.Ledger        = s
	)
	return s
}

type gpuSession struct {
	g   *GPU
	sid uint64
	// held is enter's snapshot of the devices, kept between calls so taking it
	// allocates nothing; nil while a call holds it (guarded by g.mu). excl
	// says the call holding it took the call locks exclusively.
	held []*devTier
	excl bool
	// waits says the session has yet to take its recurrent state (RecOnUse).
	waits bool
	// sidBuf and slotBuf are LayersSessions' row lists, reused.
	sidBuf  []uint64
	slotBuf []int
	// rows is the session's rows calls' own state (rowsCall).
	rows rowsCall
	// ple is the rows' per-layer inputs for the next call (SetLayerInputs).
	ple []float32
	// prompt says the calls are a prompt's (SetPrompt).
	prompt bool
	// toks is the rows' tokens for the next call (SetTokens).
	toks []int32
	// req is the request words the next calls' blocks read (SetRequest).
	req []uint32
	// cut is the cut rows the next call's first half writes (SetCut).
	cut []float32
	// split is what a split step fills (SetSplit).
	split *nn.SplitOut
	// form is the rows of the call whose codes the next prompt calls run
	// (SetForm).
	form int
	// runs is what BeginRuns holds for the runs' offers, nil outside them:
	// set before the runs' goroutines start and cleared after they end.
	runs *heldRuns
}

// heldRuns is BeginRuns' hold: the devices taken, and the admission.
type heldRuns struct {
	ds   []*devTier
	done func()
}

// SetPrompt says whether the session's calls that follow are a prompt's
// (nn.PromptDevice), handed to every device a call holds with its inputs.
func (s *gpuSession) SetPrompt(on bool) { s.prompt = on }

// PlanBlocks forwards the placement's block count; see GPU.PlanBlocks.
func (s *gpuSession) PlanBlocks(n int, history, head uint64) bool {
	return s.g.PlanBlocks(n, history, head)
}

// PlanPages forwards the placement's blocks; see GPU.PlanPages.
func (s *gpuSession) PlanPages(blocks []uint64) bool { return s.g.PlanPages(blocks) }

// SizeSpaces forwards to GPU.SizeSpaces.
func (s *gpuSession) SizeSpaces() { s.g.SizeSpaces() }

// BeginPlacement/EndPlacement bracket a session's whole offer sequence, so two
// sessions placing at once do not interleave their offers and each see a
// budget the other is spending. The lock is on the router, not a device,
// because which device takes a block is the decision being serialised.
func (s *gpuSession) BeginPlacement() { s.g.place.Lock() }
func (s *gpuSession) EndPlacement() {
	defer s.g.place.Unlock()
	// The blocks paging their experts get the card's page space from the
	// room placement left (GPU.endPlacement), before another session can
	// place.
	s.g.endPlacement()
}

// enter takes the tier's call lock and every device's exclusively, for a
// call that changes what every step reads: no step of any session is on a
// device while it runs. The session itself travels as an argument (s.sid)
// to whatever the call runs. It returns the devices it locked, for leave.
func (s *gpuSession) enter() []*devTier { return s.take() }

// step takes, shared, the tier's call lock and the call locks of the
// devices the session's call runs on and may page out (stepDevs):
// other sessions' steps run beside it, a call that took them exclusively
// waits for them, and a block staged on a device the call does not reach
// (holdBetweenSteps) does not hold it up.
func (s *gpuSession) step() []*devTier { return s.stepFor(nil, false) }

// stepFor is step for a call whose rows are sessions sids' beside s's, and
// with copies one reaching the devices holding a history's host copies
// (histhost.go). The tier's call lock keeps the routes the devices were
// picked from as they are until leave, and the devices are taken in the
// order enter takes them.
func (s *gpuSession) stepFor(sids []uint64, copies bool) []*devTier {
	g := s.g
	g.calls.RLock()
	// The call lock is leave's to let go once this returns; a panic before
	// that lets it go here.
	took := false
	defer func() {
		if !took {
			g.calls.RUnlock()
		}
	}()
	g.lockFault("step")
	var buf [ownersStack]*devTier
	ds := s.heldOf(g.stepDevs(s.sid, sids, copies, buf[:0]))
	for _, d := range ds {
		d.busy.RLock()
	}
	s.excl = false
	took = true
	return ds
}

// heldOf is the devices of want in the tier's order, in the slice leave
// kept (held).
func (s *gpuSession) heldOf(want []*devTier) []*devTier {
	s.g.mu.Lock()
	defer s.g.mu.Unlock()
	ds := s.held[:0]
	s.held = nil
	for _, d := range s.g.devs {
		if slices.Contains(want, d) {
			ds = append(ds, d)
		}
	}
	return ds
}

// take is enter. Every caller takes the devices in one order, so two calls
// cannot each hold one and wait for the other.
// A call holding a device exclusively is the session the device's own view
// records a reason as (devTier.fail).
func (s *gpuSession) take() []*devTier {
	g := s.g
	g.calls.Lock()
	// What it takes is leave's to let go once this returns; a panic before
	// that lets it go here.
	var ds []*devTier
	n, took := 0, false
	defer func() {
		if took {
			return
		}
		for i := n - 1; i >= 0; i-- {
			ds[i].exclSess.Store(nil)
			ds[i].busy.Unlock()
		}
		g.calls.Unlock()
	}()
	g.lockFault("take")
	ds = s.heldAll()
	for _, d := range ds {
		d.busy.Lock()
		n++
		d.exclFor(s.sid)
	}
	s.excl = true
	took = true
	return ds
}

// heldAll is every device of the tier in its order, in the slice leave
// kept (held).
func (s *gpuSession) heldAll() []*devTier {
	s.g.mu.Lock()
	defer s.g.mu.Unlock()
	ds := append(s.held[:0], s.g.devs...)
	s.held = nil
	return ds
}

// offer is enter for a call offering the device something it may decline:
// the session's reasons start empty, its rows call's and its own on each
// device (devSess.own), so Err reads this call's.
func (s *gpuSession) offer() []*devTier {
	ds := s.enter()
	s.g.mu.Lock()
	s.rows.err = ""
	s.g.mu.Unlock()
	for _, d := range ds {
		d.exclSess.Load().setOwn("")
	}
	return ds
}

// leave releases what enter or step took, in reverse, and keeps the snapshot
// for the next call.
func (s *gpuSession) leave(ds []*devTier) {
	for i := len(ds) - 1; i >= 0; i-- {
		if s.excl {
			ds[i].exclSess.Store(nil)
			ds[i].busy.Unlock()
		} else {
			ds[i].busy.RUnlock()
		}
	}
	s.g.mu.Lock()
	s.held = ds
	s.g.mu.Unlock()
	if s.excl {
		s.g.calls.Unlock()
	} else {
		s.g.calls.RUnlock()
	}
}

// RecOnUse is nn.RecOnUser.
func (s *gpuSession) RecOnUse() {
	s.waits = true
	ds := s.enter()
	defer s.leave(ds)
	for _, d := range ds {
		d.awaitRec(s.sid)
	}
}

// awaitRec records session sid as waiting for its recurrent state here, for a
// caller not holding g.mu.
func (g *devTier) awaitRec(sid uint64) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.recWaits == nil {
		g.recWaits = map[uint64]bool{}
	}
	g.recWaits[sid] = true
}

// claimRecOf is claimRec for a caller not holding g.mu.
func (g *devTier) claimRecOf(sid uint64) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.claimRec(sid)
}

// RecWaits is nn.RecOnUser.
func (s *gpuSession) RecWaits() bool { return s.waits }

// claim takes the waiting session's seats before a call that reads or writes
// its recurrent state, with no other session's call on the devices. It
// reports whether every seat was had; one that was not is asked again at
// the next call.
func (s *gpuSession) claim() bool {
	if !s.waits {
		return true
	}
	ds := s.enter()
	defer s.leave(ds)
	ok := true
	for _, d := range ds {
		ok = d.claimRecOf(s.sid) && ok
	}
	s.waits = !ok
	return ok
}

func (s *gpuSession) Layers(lo, hi, pos, n int, x []float32, cs nn.RopeTables, head *nn.Head) bool {
	if !s.claim() {
		return false
	}
	ds := s.step()
	defer s.leave(ds)
	s.inputsTo(ds)
	return s.g.layersFor(s.sid, lo, hi, pos, n, x, cs, head)
}

func (s *gpuSession) PrepLayer(li int, p *nn.LayerPlan, w *nn.LayerWeights) bool {
	if s.runs != nil {
		return s.g.prepPlanned(s.sid, li, p, w)
	}
	defer s.leave(s.offer())
	return s.g.prepLayer(s.sid, li, p, w)
}

// PlannedRuns, BeginRuns and EndRuns are nn.RunPlacer: the runs' offers
// hold the devices and the admission once, as every PrepLayer takes them
// in turn, so no step of another session is on a device while they run.
func (s *gpuSession) PlannedRuns(lo, hi int) [][2]int { return s.g.plannedRuns(s.sid, lo, hi) }

func (s *gpuSession) BeginRuns(model uint64) (began bool) {
	ds := s.offer()
	defer func() {
		if !began {
			s.leave(ds)
		}
	}()
	done, ok := s.g.beginRuns(model)
	if !ok {
		return false
	}
	s.runs = &heldRuns{ds: ds, done: done}
	return true
}

func (s *gpuSession) EndRuns() {
	r := s.runs
	if r == nil {
		return
	}
	s.runs = nil
	defer s.leave(r.ds)
	defer r.done()
	s.g.noteCopies(s.sid)
}

func (s *gpuSession) PrewarmLayer(li int, p *nn.LayerPlan, w *nn.LayerWeights) bool {
	// Deliberately not under enter: PrewarmLayer must be safe to call while
	// Layers is running, and it touches only the host-side pack.
	return s.g.PrewarmLayer(li, p, w)
}

// PublishKV and MapKV are the tier's for this session's sequence
// (nn.KVShareDevice, kvshare.go).
func (s *gpuSession) PublishKV(li, page int, key string) bool {
	defer s.leave(s.enter())
	return s.g.publishKV(s.sid, li, page, key)
}

func (s *gpuSession) MapKV(li, page int, key string, end int) bool {
	defer s.leave(s.enter())
	return s.g.mapKV(s.sid, li, page, key, end)
}

// SnapRec, HasRec and LoadRec are the tier's for this session's state
// (nn.RecShareDevice, recshare.go).
func (s *gpuSession) SnapRec(li, n int, key string) bool {
	if !s.claim() {
		return false
	}
	defer s.leave(s.enter())
	return s.g.recShare(s.sid, li, n, key, 0)
}

func (s *gpuSession) SnapRecs(lis []int32, n int, key string) bool {
	if !s.claim() {
		return false
	}
	defer s.leave(s.enter())
	return s.g.snapRecs(s.sid, lis, n, key)
}

// SharePage is the tier's page of block li for this session (nn.KVShareDevice).
func (s *gpuSession) SharePage(li int) int {
	defer s.leave(s.enter())
	return s.g.kvPageOf(s.sid, li)
}

func (s *gpuSession) PublishKVs(lis, pages []int32, keys []string) bool {
	defer s.leave(s.enter())
	return s.g.publishKVsBatch(s.sid, lis, pages, keys)
}

func (s *gpuSession) HasRec(li int, key string) bool {
	defer s.leave(s.enter())
	return s.g.recShare(s.sid, li, 0, key, 1)
}

func (s *gpuSession) LoadRec(li int, key string) bool {
	if !s.claim() {
		return false
	}
	defer s.leave(s.enter())
	return s.g.recShare(s.sid, li, 0, key, 2)
}

func (s *gpuSession) MigrateKV(li int, k, v []float32, pos int, toDevice bool) bool {
	defer s.leave(s.enter())
	return s.g.migrateKV(s.sid, li, k, v, pos, toDevice)
}

// MigrateKVRange is nn.KVRangeMigrator's; see GPU.migrateKVFrom.
func (s *gpuSession) MigrateKVRange(li, from, pos int, k, v []float32, toDevice bool) bool {
	defer s.leave(s.enter())
	return s.g.migrateKVFrom(s.sid, li, from, k, v, pos, toDevice)
}

func (s *gpuSession) MigrateHistory(li, h int, e []float32, pos int, toDevice bool) bool {
	defer s.leave(s.enter())
	return s.g.migrateHistory(s.sid, li, h, e, pos, toDevice)
}

// PerSequenceKV forwards the tier's answer (nn.SeqKVDevice); it carries no
// per-sequence state.
func (s *gpuSession) PerSequenceKV() bool { return s.g.PerSequenceKV() }

// Squeezed forwards GPU.Squeezed: the budget is the device's, not the
// session's.
func (s *gpuSession) Squeezed() bool { return s.g.Squeezed() }

// SettleSqueeze is GPU.SettleSqueeze with no step on the devices.
func (s *gpuSession) SettleSqueeze() {
	defer s.leave(s.enter())
	s.g.SettleSqueeze()
}

// A reservation of no positions is a history's move with nothing to move:
// it claims no seat.
func (s *gpuSession) ReserveKVSeqs(bases, ends []int) bool {
	if anyOver(ends, 0) && !s.claim() {
		return false
	}
	defer s.leave(s.step())
	return s.g.reserveKVSeqs(s.sid, bases, ends)
}

func (s *gpuSession) MigrateKVSeq(li, base int, k, v []float32, pos int, toDevice bool) bool {
	defer s.leave(s.enter())
	return s.g.migrateKVSeq(s.sid, li, base, k, v, pos, toDevice)
}

// RecSteps forwards the device's count; see devTier.recSteps. It takes no
// session lock because the caller reads it immediately after its own Layers
// call returned, on the same goroutine.
func (s *gpuSession) RecSteps() int { return s.g.recStepsOf(s.sid) }

// PipelineDepth forwards the GPU's answer (nn.Pipeliner).
func (s *gpuSession) PipelineDepth() int { return s.g.PipelineDepth() }

// ChunkRows forwards the GPU's answer (nn.ChunkLimiter).
func (s *gpuSession) ChunkRows() int { return s.g.ChunkRows() }

// HoldsBlock is the tier's answer on the device this session runs block li
// on (nn.BlockHolder).
func (s *gpuSession) HoldsBlock(li int) bool { return s.g.holdsBlock(s.sid, li) }

// MigrateRec is the tier's for this session's state. A state going home
// claims no seat: a block the session holds none in has no state on the
// card to read.
func (s *gpuSession) MigrateRec(li int, conv, state []float32, toDevice bool) bool {
	if toDevice && !s.claim() {
		return false
	}
	defer s.leave(s.enter())
	return s.g.migrateRec(s.sid, li, conv, state, toDevice)
}

func (s *gpuSession) ReserveKV(pos int) bool {
	if pos > 0 && !s.claim() {
		return false
	}
	defer s.leave(s.step())
	return s.g.reserveKV(s.sid, pos, false)
}

func (s *gpuSession) ReserveKVKept(pos int) bool {
	if pos > 0 && !s.claim() {
		return false
	}
	defer s.leave(s.step())
	return s.g.reserveKV(s.sid, pos, true)
}

func (s *gpuSession) HistoryBack() bool {
	defer s.leave(s.step())
	return s.g.historyBack(s.sid)
}

func (s *gpuSession) HistoryAway() int { return s.g.historyAway(s.sid) }

// ExpectKV grows the pools of the devices this session's blocks are on; see
// GPU.ExpectKV.
func (s *gpuSession) ExpectKV(positions int) {
	defer s.leave(s.step())
	s.g.expectKV(s.sid, positions)
}

// Refused forwards the tier's answer; see GPU.Refused.
func (s *gpuSession) Refused() []int { return s.g.refusedBlocks(s.sid) }

// SpillAfter forwards; see GPU.SpillAfter.
func (s *gpuSession) SpillAfter(li int) bool { return s.g.spillAfter(li, s.sid) }

// RoomGen forwards the tier's counter; see GPU.RoomGen.
func (s *gpuSession) RoomGen() uint64 { return s.g.RoomGen() }

// RoomAsked forwards to GPU.RoomAsked.
func (s *gpuSession) RoomAsked(li int) (uint64, bool) { return s.g.RoomAsked(li) }

// FormOptional forwards to GPU.FormOptional.
func (s *gpuSession) FormOptional() { s.g.FormOptional() }

// TrimKV shrinks the history on the devices this session is alone on; see
// devTier.TrimKV.
func (s *gpuSession) TrimKV(pos int) bool {
	defer s.leave(s.step())
	return s.g.trimKV(s.sid, pos)
}

// Detach gives back everything this session holds on every device -- its
// attention history and its recurrent state on every block -- and leaves the
// model's weights for the sessions still using them. Without it a closed instance
// would keep its history on the card for the life of the tier.
func (s *gpuSession) Detach() {
	defer s.leave(s.enter())
	s.g.mu.Lock()
	ds := append([]*devTier(nil), s.g.devs...)
	s.g.mu.Unlock()
	for _, d := range ds {
		d.dropSession(s.sid)
	}
	s.g.dropRoutes(s.sid)
}

// SetKeyRuns records the runs for this session's calls that follow; see
// GPU.SetKeyRuns.
func (s *gpuSession) SetKeyRuns(full, windowed []nn.KeyRun) {
	defer s.leave(s.step())
	s.g.setKeyRuns(s.sid, full, windowed)
}

// SetRowWindows records one window a row for this session's calls that
// follow; see GPU.SetRowWindows.
func (s *gpuSession) SetRowWindows(wins []nn.KeyRun) {
	defer s.leave(s.step())
	s.g.setRowWindows(s.sid, wins)
}

// HeldBytes is this session's history on every device (nn.Session).
func (s *gpuSession) HeldBytes() uint64 {
	s.g.mu.Lock()
	ds := append([]*devTier(nil), s.g.devs...)
	s.g.mu.Unlock()
	var n uint64
	for _, d := range ds {
		n += d.heldBy(s.sid)
	}
	return n
}

func (s *gpuSession) ReleaseLayers(lo, hi int) {
	defer s.leave(s.enter())
	s.g.releaseLayers(s.sid, lo, hi, true, nil)
}

// ReleaseLayersHome and UploadKV are the tier's for this session
// (nn.KVHomeDevice).
func (s *gpuSession) ReleaseLayersHome(lo, hi int, home nn.Homer) {
	defer s.leave(s.enter())
	s.g.releaseLayers(s.sid, lo, hi, true, home)
}

func (s *gpuSession) UploadKV(li, page int, key string, k, v []float32, end int) bool {
	defer s.leave(s.enter())
	return s.g.uploadKV(s.sid, li, page, key, k, v, end)
}

// ReleaseForms is nn.FormReleaser for this session.
func (s *gpuSession) ReleaseForms(lo, hi int) {
	defer s.leave(s.enter())
	s.g.releaseLayers(s.sid, lo, hi, false, nil)
}

// EmbedRows is nn.EmbedDevice: the rows are gathered on the card holding the
// head, under this session's device locks like any other call.
func (s *gpuSession) EmbedRows(ids []int32, pos int, dst []float32) bool {
	// The session's inputs first: whether its calls are a prompt's decides
	// whose gather a row is.
	ds := s.step()
	defer s.leave(ds)
	s.inputsTo(ds)
	return s.g.embedRows(s.sid, ids, pos, dst)
}

func (s *gpuSession) PrepHead(h *nn.Head) bool {
	defer s.leave(s.offer())
	return s.g.prepHead(s.sid, h)
}

// SetActWindow forwards the activation window (nn.ActWindower): a JIT that
// offers its matvecs to the session sets it here, and the window is the
// tier's, as GPU.SetActWindow keeps it.
func (s *gpuSession) SetActWindow(w int) { s.g.SetActWindow(w) }

// The rest is the tier's, not the session's: capability and accounting queries
// carry no per-sequence state and must not queue behind another session's token.

// Reserve sizes the shared scratch: a model property, not a sequence's.
func (s *gpuSession) Reserve(maxRows, maxK int) bool {
	defer s.leave(s.enter())
	return s.g.Reserve(maxRows, maxK)
}

// Err is why the session's last call refused, its own: its rows call's
// reason, or the one a device recorded for it, never another session's.
func (s *gpuSession) Err() string {
	s.g.mu.Lock()
	e := s.rows.err
	s.g.mu.Unlock()
	if e != "" {
		return e
	}
	for i := 0; ; i++ {
		d := s.g.dev(i)
		if d == nil {
			return ""
		}
		if e := d.ownErr(s.sid); e != "" {
			return e
		}
	}
}

func (s *gpuSession) PrepLayerOn(name string, li int, p *nn.LayerPlan, w *nn.LayerWeights) (bool, error) {
	defer s.leave(s.offer())
	return s.g.prepLayerOn(s.sid, name, li, p, w)
}

func (s *gpuSession) PrepHeadOn(name string, h *nn.Head) (bool, error) {
	defer s.leave(s.offer())
	return s.g.prepHeadOn(s.sid, name, h)
}

func (s *gpuSession) ReleaseHead() {
	defer s.leave(s.enter())
	s.g.releaseHead(s.sid)
}

// StageBlock is nn.BlockMover's: deliberately not under enter, since it runs
// beside this session's steps on the block's current device (GPU.stageBlock).
func (s *gpuSession) StageBlock(li int, to string, p *nn.LayerPlan, w *nn.LayerWeights, positions int) bool {
	return s.g.stageBlock(s.sid, li, to, p, w, positions)
}

// RetireMoved is nn.BlockMover's; see GPU.RetireMoved.
func (s *gpuSession) RetireMoved() { s.g.RetireMoved() }

// TakenStaged is nn.BlockMover's; see GPU.takenStaged.
func (s *gpuSession) TakenStaged() int { return s.g.takenStaged(s.sid) }

func (s *gpuSession) StageHead(to string, h *nn.Head) bool { return s.g.stageHead(to, h) }

func (s *gpuSession) Unstage(lo, hi int) {
	defer s.leave(s.enter())
	s.g.Unstage(lo, hi)
}

func (s *gpuSession) MoveBlock(li int, to string, p *nn.LayerPlan, w *nn.LayerWeights, pos int) (nn.BlockMoved, error) {
	defer s.leave(s.enter())
	return s.g.moveBlock(s.sid, li, to, p, w, pos)
}

func (s *gpuSession) DeviceOf(li int) (string, bool) { return s.g.deviceOf(s.sid, li) }
func (s *gpuSession) HeadDeviceName() (string, bool) { return s.g.headDeviceName(s.sid) }
func (s *gpuSession) Pin(li int, on bool) bool       { return s.g.pin(s.sid, li, on) }
func (s *gpuSession) Stream(li int, on bool) bool    { return s.g.Stream(li, on) }
func (s *gpuSession) StreamOn(name string, li int, on bool) error {
	return s.g.StreamOn(name, li, on)
}

// HoldsExperts forwards to the tier (nn.ExpertHolder), ReleasesHostPage
// (nn.HostPageReleaser) and FramesOf (nn.FramesHolder) likewise.
func (s *gpuSession) HoldsExperts(li int) bool                 { return s.g.holdsExperts(s.sid, li) }
func (s *gpuSession) ReleasesHostPage(li int) bool             { return s.g.releasesHostPage(s.sid, li) }
func (s *gpuSession) SetFrameBudget(f *jlm.File, bytes uint64) { s.g.SetFrameBudget(f, bytes) }

func (s *gpuSession) FramesOf(dev string, f *jlm.File) *jlm.Frames {
	return s.g.FramesOf(dev, f)
}

// anyOver reports whether any of v is above n.
func anyOver(v []int, n int) bool {
	return slices.ContainsFunc(v, func(x int) bool { return x > n })
}
