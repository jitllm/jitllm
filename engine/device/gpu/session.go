package gpu

import (
	"slices"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/format/jlm"
)

// A session is one sequence; a tier is one model. The per-sequence state (the
// KV cache, the recurrent state) belongs to the session, so several model.instances
// can share one tier's weights without writing each other's history. See
// .notes/design/device-sessions.md.
//
// device.Card does not grow a session argument: model.State obtains its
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
func (g *GPU) Attach() device.View {
	s := &Session{g: g, sid: g.sessions.Add(1)}
	return s
}

type Session struct {
	g   *GPU
	sid uint64
	// held is enter's snapshot of the devices, kept between calls so taking it
	// allocates nothing; nil while a call holds it (guarded by g.mu). excl
	// says the call holding it took the call locks exclusively.
	held []*devTier
	excl bool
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
	split *device.SplitOut
	// form is the rows of the call whose codes the next prompt calls run
	// (SetForm).
	form int
	// runs is what BeginRuns holds for the runs' offers, nil outside them:
	// set before the runs' goroutines start and cleared after they end.
	runs *heldRuns
}

// The calls below are the tier's, the same for each of its sessions.

// Attach is a fresh session of s's tier.
func (s *Session) Attach() device.View { return s.g.Attach() }

// HostReserved is the tier's.
func (s *Session) HostReserved() uint64 { return s.g.HostReserved() }

// PrewarmKV is the tier's.
func (s *Session) PrewarmKV(positions int) { s.g.PrewarmKV(positions) }

// KVRoom is the tier's.
func (s *Session) KVRoom() (positions, page int) { return s.g.KVRoom() }

// DeclineSize is the tier's.
func (s *Session) DeclineSize(li int, total, bank uint64) string {
	return s.g.DeclineSize(li, total, bank)
}

// heldRuns is BeginRuns' hold: the devices taken, and the admission.
type heldRuns struct {
	ds   []*devTier
	done func()
}

// SetPrompt says whether the session's calls that follow are a prompt's,
// handed to every device a call holds with its inputs.
func (s *Session) SetPrompt(on bool) { s.prompt = on }

// PlanBlocks forwards the placement's block count; see GPU.PlanBlocks.
func (s *Session) PlanBlocks(n int, history, head uint64) bool {
	return s.g.PlanBlocks(n, history, head)
}

// PlanPages forwards the placement's blocks; see GPU.PlanPages.
func (s *Session) PlanPages(blocks []uint64) bool { return s.g.PlanPages(blocks) }

// SizeSpaces forwards to GPU.SizeSpaces.
func (s *Session) SizeSpaces() { s.g.SizeSpaces() }

// BeginPlacement/EndPlacement bracket a session's whole offer sequence, so two
// sessions placing at once do not interleave their offers and each see a
// budget the other is spending. The lock is on the router, not a device,
// because which device takes a block is the decision being serialised.
func (s *Session) BeginPlacement() { s.g.place.Lock() }
func (s *Session) EndPlacement() {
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
func (s *Session) enter() []*devTier { return s.take() }

// step takes, shared, the tier's call lock and the call locks of the
// devices the session's call runs on and may page out (stepDevs):
// other sessions' steps run beside it, a call that took them exclusively
// waits for them, and a block staged on a device the call does not reach
// (holdBetweenSteps) does not hold it up.
func (s *Session) step() []*devTier { return s.stepFor(nil, false) }

// stepFor is step for a call whose rows are sessions sids' beside s's, and
// with copies one reaching the devices holding a history's host copies
// (histhost.go). The tier's call lock keeps the routes the devices were
// picked from as they are until leave, and the devices are taken in the
// order enter takes them.
func (s *Session) stepFor(sids []uint64, copies bool) []*devTier {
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
func (s *Session) heldOf(want []*devTier) []*devTier {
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
func (s *Session) take() []*devTier {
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
func (s *Session) heldAll() []*devTier {
	s.g.mu.Lock()
	defer s.g.mu.Unlock()
	ds := append(s.held[:0], s.g.devs...)
	s.held = nil
	return ds
}

// offer is enter for a call offering the device something it may decline:
// the session's reasons start empty, its rows call's and its own on each
// device (devSess.own), so Err reads this call's.
func (s *Session) offer() []*devTier {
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
func (s *Session) leave(ds []*devTier) {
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

func (s *Session) Layers(lo, hi, pos, n int, x []float32, cs device.RopeTables, head *device.Head) bool {
	ds := s.step()
	defer s.leave(ds)
	s.inputsTo(ds)
	return s.g.layersFor(s.sid, lo, hi, pos, n, x, cs, head)
}

func (s *Session) PrepLayer(li int, p *device.LayerPlan, w *device.LayerWeights) bool {
	if s.runs != nil {
		return s.g.prepPlanned(s.sid, li, p, w)
	}
	defer s.leave(s.offer())
	return s.g.prepLayer(s.sid, li, p, w)
}

// PlannedRuns, BeginRuns and EndRuns are the session's: the runs' offers
// hold the devices and the admission once, as every PrepLayer takes them
// in turn, so no step of another session is on a device while they run.
func (s *Session) PlannedRuns(lo, hi int) [][2]int { return s.g.plannedRuns(s.sid, lo, hi) }

func (s *Session) BeginRuns(model uint64) (began bool) {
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

func (s *Session) EndRuns() {
	r := s.runs
	if r == nil {
		return
	}
	s.runs = nil
	defer s.leave(r.ds)
	defer r.done()
	s.g.noteCopies(s.sid)
}

func (s *Session) PrewarmLayer(li int, p *device.LayerPlan, w *device.LayerWeights) bool {
	// Deliberately not under enter: PrewarmLayer must be safe to call while
	// Layers is running, and it touches only the host-side pack.
	return s.g.PrewarmLayer(li, p, w)
}

// PublishKV and MapKV are the tier's for this session's sequence
// (kvshare.go).
func (s *Session) PublishKV(li, page int, key string) bool {
	defer s.leave(s.enter())
	return s.g.publishKV(s.sid, li, page, key)
}

func (s *Session) MapKV(li, page int, key string, end int) bool {
	defer s.leave(s.enter())
	return s.g.mapKV(s.sid, li, page, key, end)
}

// SnapRec, HasRec and LoadRec are the tier's for this session's state
// (recshare.go).
func (s *Session) SnapRec(li, n int, key string) bool {
	defer s.leave(s.enter())
	return s.g.recShare(s.sid, li, n, key, 0)
}

func (s *Session) SnapRecs(lis []int32, n int, key string) bool {
	defer s.leave(s.enter())
	return s.g.snapRecs(s.sid, lis, n, key)
}

// SharePage is the tier's page of block li for this session.
func (s *Session) SharePage(li int) int {
	defer s.leave(s.enter())
	return s.g.kvPageOf(s.sid, li)
}

func (s *Session) PublishKVs(lis, pages []int32, keys []string) bool {
	defer s.leave(s.enter())
	return s.g.publishKVsBatch(s.sid, lis, pages, keys)
}

func (s *Session) HasRec(li int, key string) bool {
	defer s.leave(s.enter())
	return s.g.recShare(s.sid, li, 0, key, 1)
}

func (s *Session) LoadRec(li int, key string) bool {
	defer s.leave(s.enter())
	return s.g.recShare(s.sid, li, 0, key, 2)
}

func (s *Session) MigrateKV(li int, k, v []float32, pos int, toDevice bool) bool {
	defer s.leave(s.enter())
	return s.g.migrateKV(s.sid, li, k, v, pos, toDevice)
}

// MigrateKVRange is device.Card's; see GPU.migrateKVFrom.
func (s *Session) MigrateKVRange(li, from, pos int, k, v []float32, toDevice bool) bool {
	defer s.leave(s.enter())
	return s.g.migrateKVFrom(s.sid, li, from, k, v, pos, toDevice)
}

func (s *Session) MigrateHistory(li, h int, e []float32, pos int, toDevice bool) bool {
	defer s.leave(s.enter())
	return s.g.migrateHistory(s.sid, li, h, e, pos, toDevice)
}

// Squeezed forwards GPU.Squeezed: the budget is the device's, not the
// session's.
func (s *Session) Squeezed() bool { return s.g.Squeezed() }

// SettleSqueeze is GPU.SettleSqueeze with no step on the devices.
func (s *Session) SettleSqueeze() {
	defer s.leave(s.enter())
	s.g.SettleSqueeze()
}

// RecSteps forwards the device's count; see devTier.recSteps. It takes no
// session lock because the caller reads it immediately after its own Layers
// call returned, on the same goroutine.
func (s *Session) RecSteps() int { return s.g.recStepsOf(s.sid) }

// PipelineDepth forwards the GPU's answer.
func (s *Session) PipelineDepth() int { return s.g.PipelineDepth() }

// ChunkRows forwards the GPU's answer.
func (s *Session) ChunkRows() int { return s.g.ChunkRows() }

// HoldsBlock is the tier's answer on the device this session runs block li
// on.
func (s *Session) HoldsBlock(li int) bool { return s.g.holdsBlock(s.sid, li) }

func (s *Session) MigrateRec(li int, conv, state []float32, toDevice bool) bool {
	defer s.leave(s.enter())
	return s.g.migrateRec(s.sid, li, conv, state, toDevice)
}

func (s *Session) ReserveKV(pos int) bool {
	defer s.leave(s.step())
	return s.g.reserveKV(s.sid, pos, false)
}

func (s *Session) ReserveKVKept(pos int) bool {
	defer s.leave(s.step())
	return s.g.reserveKV(s.sid, pos, true)
}

func (s *Session) HistoryBack() bool {
	defer s.leave(s.step())
	return s.g.historyBack(s.sid)
}

func (s *Session) HistoryAway() int { return s.g.historyAway(s.sid) }

// ExpectKV grows the pools of the devices this session's blocks are on; see
// GPU.ExpectKV.
func (s *Session) ExpectKV(positions int) {
	defer s.leave(s.step())
	s.g.expectKV(s.sid, positions)
}

// Refused forwards the tier's answer; see GPU.Refused.
func (s *Session) Refused() []int { return s.g.refusedBlocks(s.sid) }

// SpillAfter forwards; see GPU.SpillAfter.
func (s *Session) SpillAfter(li int) bool { return s.g.spillAfter(li, s.sid) }

// RoomGen forwards the tier's counter; see GPU.RoomGen.
func (s *Session) RoomGen() uint64 { return s.g.RoomGen() }

// RoomAsked forwards to GPU.RoomAsked.
func (s *Session) RoomAsked(li int) (uint64, bool) { return s.g.RoomAsked(li) }

// FormOptional forwards to GPU.FormOptional.
func (s *Session) FormOptional() { s.g.FormOptional() }

// TrimKV shrinks the history on the devices this session is alone on; see
// devTier.TrimKV.
func (s *Session) TrimKV(pos int) bool {
	defer s.leave(s.step())
	return s.g.trimKV(s.sid, pos)
}

// Detach gives back everything this session holds on every device -- its
// attention history and its recurrent state on every block -- and leaves the
// model's weights for the sessions still using them. Without it a closed instance
// would keep its history on the card for the life of the tier.
func (s *Session) Detach() {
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
func (s *Session) SetKeyRuns(full, windowed []device.KeyRun) {
	defer s.leave(s.step())
	s.g.setKeyRuns(s.sid, full, windowed)
}

// SetRowWindows records one window a row for this session's calls that
// follow; see GPU.SetRowWindows.
func (s *Session) SetRowWindows(wins []device.KeyRun) {
	defer s.leave(s.step())
	s.g.setRowWindows(s.sid, wins)
}

// HeldBytes is this session's history on every device.
func (s *Session) HeldBytes() uint64 {
	s.g.mu.Lock()
	ds := append([]*devTier(nil), s.g.devs...)
	s.g.mu.Unlock()
	var n uint64
	for _, d := range ds {
		n += d.heldBy(s.sid)
	}
	return n
}

func (s *Session) ReleaseLayers(lo, hi int) {
	defer s.leave(s.enter())
	s.g.releaseLayers(s.sid, lo, hi, true, nil)
}

// ReleaseLayersHome and UploadKV are the tier's for this session.
func (s *Session) ReleaseLayersHome(lo, hi int, home device.Homer) {
	defer s.leave(s.enter())
	s.g.releaseLayers(s.sid, lo, hi, true, home)
}

func (s *Session) UploadKV(li, page int, key string, k, v []float32, end int) bool {
	defer s.leave(s.enter())
	return s.g.uploadKV(s.sid, li, page, key, k, v, end)
}

// ReleaseForms is device.Card's for this session.
func (s *Session) ReleaseForms(lo, hi int) {
	defer s.leave(s.enter())
	s.g.releaseLayers(s.sid, lo, hi, false, nil)
}

// EmbedRows is device.Card's: the rows are gathered on the card holding the
// head, under this session's device locks like any other call.
func (s *Session) EmbedRows(ids []int32, pos int, dst []float32) bool {
	// The session's inputs first: whether its calls are a prompt's decides
	// whose gather a row is.
	ds := s.step()
	defer s.leave(ds)
	s.inputsTo(ds)
	return s.g.embedRows(s.sid, ids, pos, dst)
}

func (s *Session) PrepHead(h *device.Head) bool {
	defer s.leave(s.offer())
	return s.g.prepHead(s.sid, h)
}

// SetActWindow forwards the activation window: a JIT that
// offers its matvecs to the session sets it here, and the window is the
// tier's, as GPU.SetActWindow keeps it.
func (s *Session) SetActWindow(w int) { s.g.SetActWindow(w) }

// The rest is the tier's, not the session's: capability and accounting queries
// carry no per-sequence state and must not queue behind another session's token.

// Reserve sizes the shared scratch: a model property, not a sequence's.
func (s *Session) Reserve(maxRows, maxK int) bool {
	defer s.leave(s.enter())
	return s.g.Reserve(maxRows, maxK)
}

// Err is why the session's last call refused, its own: its rows call's
// reason, or the one a device recorded for it, never another session's.
func (s *Session) Err() string {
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

func (s *Session) PrepLayerOn(name string, li int, p *device.LayerPlan, w *device.LayerWeights) (bool, error) {
	defer s.leave(s.offer())
	return s.g.prepLayerOn(s.sid, name, li, p, w)
}

func (s *Session) PrepHeadOn(name string, h *device.Head) (bool, error) {
	defer s.leave(s.offer())
	return s.g.prepHeadOn(s.sid, name, h)
}

func (s *Session) ReleaseHead() {
	defer s.leave(s.enter())
	s.g.releaseHead(s.sid)
}

// StageBlock is device.Card's: deliberately not under enter, since it runs
// beside this session's steps on the block's current device (GPU.stageBlock).
func (s *Session) StageBlock(li int, to string, p *device.LayerPlan, w *device.LayerWeights, positions int) bool {
	return s.g.stageBlock(s.sid, li, to, p, w, positions)
}

// RetireMoved is device.Card's; see GPU.RetireMoved.
func (s *Session) RetireMoved() { s.g.RetireMoved() }

// TakenStaged is device.Card's; see GPU.takenStaged.
func (s *Session) TakenStaged() int { return s.g.takenStaged(s.sid) }

func (s *Session) StageHead(to string, h *device.Head) bool { return s.g.stageHead(to, h) }

func (s *Session) Unstage(lo, hi int) {
	defer s.leave(s.enter())
	s.g.Unstage(lo, hi)
}

func (s *Session) MoveBlock(li int, to string, p *device.LayerPlan, w *device.LayerWeights, pos int) (device.BlockMoved, error) {
	defer s.leave(s.enter())
	return s.g.moveBlock(s.sid, li, to, p, w, pos)
}

func (s *Session) DeviceOf(li int) (string, bool) { return s.g.deviceOf(s.sid, li) }
func (s *Session) HeadDeviceName() (string, bool) { return s.g.headDeviceName(s.sid) }
func (s *Session) Pin(li int, on bool) bool       { return s.g.pin(s.sid, li, on) }
func (s *Session) Stream(li int, on bool) bool    { return s.g.Stream(li, on) }
func (s *Session) StreamOn(name string, li int, on bool) error {
	return s.g.StreamOn(name, li, on)
}

// HoldsExperts forwards to the tier, ReleasesHostPage
// and FramesOf likewise.
func (s *Session) HoldsExperts(li int) bool                 { return s.g.holdsExperts(s.sid, li) }
func (s *Session) ReleasesHostPage(li int) bool             { return s.g.releasesHostPage(s.sid, li) }
func (s *Session) SetFrameBudget(f *jlm.File, bytes uint64) { s.g.SetFrameBudget(f, bytes) }

func (s *Session) FramesOf(dev string, f *jlm.File) *jlm.Frames {
	return s.g.FramesOf(dev, f)
}
