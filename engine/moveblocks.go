package engine

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/jitllm/jitllm/nn"
)

// BlockMove is what MoveBlocks did.
type BlockMove struct {
	// Moved is the blocks that changed device; Declined the ones the target
	// refused, which stay where they were with their history.
	Moved    []int
	Declined []int
	// KVBytes is the history the moved blocks carried, at the position the
	// move was made.
	KVBytes uint64
	// RecBytes is the recurrent summaries the moved linear blocks carried.
	RecBytes uint64
	// Path is how the history travelled, the slowest any block took: "peer"
	// card to card, "staged" through a host buffer the tier holds, "cpu"
	// back to the CPU device's pages and up again; "" when there was none.
	Path string
	// Copied is the bytes the tier copied between the devices (the history
	// in the devices' own page layout).
	Copied uint64
	// A move of an instance several sessions lease moves every session's
	// history with the blocks. Carried counts the histories of the sessions
	// the move was not made for that went to the target through the tier,
	// card to card, and Homed the ones that came back to host memory
	// instead and go up to the target at the settle; HostBytes is what
	// those carried. One count is one block of one session. Homed above
	// zero on a move between two cards is a host round trip those sessions
	// paid for.
	Carried, Homed int
	HostBytes      uint64
	// Head is set when the output projection moved: one the engine placed
	// following the blocks, or a move naming it (MoveHead).
	Head bool
	// Staged is the blocks whose copy the target prepared while the sequence
	// kept generating (PrepareMove) and the commit took as it was: pages read
	// into the CPU's frames and still there, or a card's staged block routed
	// or placed without preparing it again. Prepare is how long preparing
	// took: time the sequence did not wait.
	Staged  int
	Prepare time.Duration
	// KVAhead is the part of KVBytes copied to the target's pages ahead of
	// the commit, the positions no token wrote again: the commit moved the
	// rest.
	KVAhead uint64
	// Pause is the commit: what the sequence waited between two tokens.
	// Waited is the part of it spent waiting for the preparation to finish,
	// none for a commit made once the move was Ready.
	Pause  time.Duration
	Waited time.Duration
	// Beside is the tokens the sequence generated on the source while the
	// move's pages were in flight to the target.
	Beside int
}

// PendingMove is a move between devices being prepared while the instance keeps
// generating: on another goroutine a card takes each block's weights
// (nn.BlockMover.StageBlock) and the CPU device reads each block's page into
// its frames, and Commit, at a token boundary, copies the history and
// switches the route. Ready says the preparation is done, so a caller that
// commits only then never waits on it.
type PendingMove struct {
	s      *Instance
	lo, hi int
	to     string
	// blocks are the ones to move, plans their plans, staged which the
	// target prepared ahead.
	blocks []int
	plans  []nn.LayerPlan
	staged []bool
	done   chan struct{}
	prep   time.Duration
	closed bool
	// headStaged is the projection prepared on the target as well.
	headStaged bool
	// cpu is the blocks of the range on the CPU, staged on the target with
	// the card's blocks and placed on it at the commit; toCPU is a move to
	// the CPU, whose pages kept are read ahead and kept until the commit.
	cpu   []int
	toCPU bool
	kept  []int
	// uses is the instance's counts of each kept block's experts at
	// PrepareMove (Hotness), nil without a mixture: what the read-ahead
	// under a budget picks a block's experts by.
	uses [][]uint32
	// hist says the history of kept[i] reached the CPU's pages ahead of the
	// commit as far as at, the session's position at PrepareMove, copied a
	// block a token from next (copyAhead); up says the same of cpu[i] and
	// the card's staged copy of it, from nextUp. stale says the session went
	// back below at since, or sess is no longer the one bound.
	hist   []bool
	up     []bool
	at     int
	next   int
	nextUp int
	sess   *Session
	stale  bool
	// beside is the tokens the instance ran while the preparation did.
	beside int
}

// MoveBlocks moves blocks [lo, hi) to the device named to, the CPU (nn.CPU)
// as any other, while the sequence keeps its place: each block's history (its
// KV pages, a linear block's recurrent summary) goes with it, so the next
// token reads exactly the rows it would have read where it was, and no row of
// the prompt is computed again. It is the relocation of the Scope's "move
// layers and pages between them", reachable by a caller rather than only
// through SetDevice, which moves everything to the CPU first.
//
// Between two cards it is PrepareMove and Commit at once: the target is
// prepared inside the call. A caller that can keep generating meanwhile
// prepares first and commits at a later token.
//
// Call it between tokens: like every placement call it must not overlap a
// Forward of this Instance. Blocks already on to are left alone, and a block the
// target refuses stays where it was and is reported. An output projection the
// engine placed follows the blocks when none of this Instance's is left on its
// device: a move to the CPU brings it to the CPU with them, and the next move
// to a card takes it there. One the caller named (the placement's head,
// MoveHead) stays where it was named until a move names it again.
//
// A pinned block refuses the call before anything moves. A block of a
// KV-sharing group moves alone: a block reading a history on another card
// reads the copy of it that card holds (the tier's history copies), and one
// reading a history across the CPU and a card reads a copy on its own side
// (histcross.go). A group whose copies cannot be kept so (crossable) comes
// to a card whole (groupWhole) and home whole (fixKVGroups).
//
// Every session leasing the instance moves its history with the blocks, and
// between two cards every one of them goes card to card: mv.Carried counts
// them and mv.Homed the ones the tier would not carry, which come to host
// memory and go up to the target at the settle.
func (s *Instance) MoveBlocks(lo, hi int, to string) (mv BlockMove, err error) {
	defer func() { err = s.settled(err) }()
	if lo < s.lo || hi > s.hi || lo >= hi {
		return BlockMove{}, fmt.Errorf("model: blocks %d..%d are outside this instance's %d..%d", lo, hi-1, s.lo, s.hi-1)
	}
	if s.pending != nil {
		return BlockMove{}, fmt.Errorf("model: a move of blocks %d..%d to %s is pending",
			s.pending.lo, s.pending.hi-1, s.pending.to)
	}
	if onCPU(to) {
		return s.moveOffCards(lo, hi, nil)
	}
	lo, hi = s.groupWhole(lo, hi)
	var cpu []int
	for li := lo; li < hi; li++ {
		if !s.devAt(li) {
			cpu = append(cpu, li)
			continue
		}
		if err := s.movable(li); err != nil {
			return BlockMove{}, err
		}
	}
	t0 := time.Now()
	if len(cpu) > 0 {
		placed, err := s.placeOnto(lo, hi, to, nil)
		for _, li := range placed {
			mv.KVBytes += s.blockHistoryAt(li, s.pos)
			mv.RecBytes += s.recBytesOf(li)
		}
		mv.Moved = placed
		if err != nil {
			return mv, err
		}
	}
	placing := time.Since(t0)
	p, err := s.prepareMove(lo, hi, to, false)
	if err != nil {
		return mv, err
	}
	dm, err := p.Commit()
	mv.Moved = append(mv.Moved, dm.Moved...)
	slices.Sort(mv.Moved)
	mv.Declined = dm.Declined
	for _, li := range cpu {
		if !s.devAt(li) {
			mv.Declined = append(mv.Declined, li)
		}
	}
	slices.Sort(mv.Declined)
	mv.KVBytes += dm.KVBytes
	mv.RecBytes += dm.RecBytes
	mv.Path, mv.Copied, mv.Head = dm.Path, dm.Copied, dm.Head
	mv.Carried, mv.Homed, mv.HostBytes = dm.Carried, dm.Homed, dm.HostBytes
	if err == nil && len(mv.Moved) > 0 {
		back, berr := s.headBack(to)
		mv.Head = mv.Head || back
		err = berr
	}
	mv.Staged, mv.Prepare = dm.Staged, dm.Prepare
	mv.Pause = dm.Pause + placing
	return mv, err
}

// groupWhole is [lo, hi) widened to every KV-sharing group a block of it
// holds on the CPU that may not part across the CPU and a card (crossable),
// and every group those reach (kvSpan): such a group comes to the cards
// whole, as it left them. A group on the cards is not widened to: a block
// reading a history on another card reads a copy of it there.
func (s *Instance) groupWhole(lo, hi int) (int, int) {
	for {
		l, h := lo, hi
		for li := lo; li < hi; li++ {
			if !s.groupOffCards(li) || s.crossable(li) {
				continue
			}
			glo, ghi := s.kvSpan(li)
			l, h = min(l, glo), max(h, ghi)
		}
		if l == lo && h == hi {
			return lo, hi
		}
		lo, hi = l, h
	}
}

// movable refuses a move of placed block li: one the placement pins where it
// is.
func (s *Instance) movable(li int) error {
	if s.pinnedOnDev(li) {
		return fmt.Errorf("model: block %d is pinned where it is by the placement", li)
	}
	return nil
}

// PrepareMove starts a move of blocks [lo, hi) to the device named to (see
// MoveBlocks) and returns at once: a card prepares the placed blocks while the
// instance keeps generating on the source, and nothing the instance runs
// changes until Commit. A block on the CPU is staged on the card with them
// where the card stages it, and placed on it at the commit. A move to the CPU,
// which keeps every block's code (nn.CodeKeeper), reads the blocks' pages into
// its frames meanwhile and is made at the commit. Call it, Commit and Cancel
// between tokens; an instance holds one pending move at a time.
//
// It vacates no session: every session leasing the instance keeps stepping
// on the source until the commit, which takes each one's history to the
// target card to card (carryHist).
func (s *Instance) PrepareMove(lo, hi int, to string) (*PendingMove, error) {
	if !onCPU(to) {
		return s.prepareMove(lo, hi, to, true)
	}
	if lo < s.lo || hi > s.hi || lo >= hi {
		return nil, fmt.Errorf("model: blocks %d..%d are outside this instance's %d..%d", lo, hi-1, s.lo, s.hi-1)
	}
	if s.pending != nil {
		return nil, fmt.Errorf("model: a move of blocks %d..%d to %s is pending",
			s.pending.lo, s.pending.hi-1, s.pending.to)
	}
	p := &PendingMove{s: s, lo: lo, hi: hi, to: to, toCPU: true, done: make(chan struct{})}
	if s.ld != nil {
		for li := lo; li < hi; li++ {
			if !s.devAt(li) {
				continue
			}
			if err := s.movable(li); err != nil {
				return nil, err
			}
			if s.fr != nil {
				p.kept = append(p.kept, li)
			}
		}
	}
	s.pending = p
	for _, li := range p.kept {
		s.keep(li, li+1, 1)
	}
	p.staged, p.hist = make([]bool, len(p.kept)), make([]bool, len(p.kept))
	if s.hot != nil {
		p.uses = make([][]uint32, len(p.kept))
		for i, li := range p.kept {
			p.uses[i] = slices.Clone(s.hot.layer(li))
		}
	}
	p.at, p.sess = s.pos, s.Session
	if len(p.kept) == 0 {
		close(p.done)
		return p, nil
	}
	go func() {
		defer close(p.done)
		t0 := time.Now()
		for i, li := range p.kept {
			var uses []uint32
			if p.uses != nil {
				uses = p.uses[i]
			}
			if !s.readAhead(li, uses) {
				break
			}
			p.staged[i] = true
		}
		p.prep = time.Since(t0)
	}()
	return p, nil
}

// readAhead reads block li's page, and a mixture's expert pages beside it,
// into the CPU's frames for a move there. Frames that evict read it only
// where it fits beside what they hold: a page read over the budget would
// evict one a token runs, and the cyclic scan would evict it again before
// the block's first run there. Of a mixture's bank they read what one run
// of the block holds, its routing width of experts, those the history
// routed to most (aheadExperts): every block read ahead holds the experts
// its first token's misses evict, so a miss takes none of a later block's.
// They also let one reader in at a time, so a read holds the instance's
// next token for one block's read, never for the range's.
func (s *Instance) readAhead(li int, uses []uint32) bool {
	leave := s.fr.Enter()
	defer leave()
	w := s.m.PagedExperts(li)
	if b := s.fr.PageBudget(); s.fr.CanEvict() && b > 0 {
		c := s.m.Container
		sel := s.aheadExperts(li, w, uses)
		if s.fr.Held()+c.PageBytes(c.PageOf(li))+uint64(len(sel))*c.ExpertPageBytes(li) > b {
			return false
		}
		return s.m.EnsureBlock(s.fr, li, sel) == nil
	}
	var all []int
	for x := range w {
		all = append(all, x)
	}
	return s.m.EnsureBlock(s.fr, li, all) == nil
}

// aheadExperts is the routing width of block li's w experts the history
// routed to most: by the instance's counts uses, then the page cache's heat
// of their pages, then the lower expert.
func (s *Instance) aheadExperts(li, w int, uses []uint32) []int {
	k := min(s.c.NExpertUsed, w)
	if k <= 0 {
		return nil
	}
	first := s.m.Container.FirstExpertPage(li)
	count := func(x int) uint32 {
		if x < len(uses) {
			return uses[x]
		}
		return 0
	}
	xs := make([]int, w)
	for x := range xs {
		xs[x] = x
	}
	slices.SortFunc(xs, func(a, b int) int {
		if ca, cb := count(a), count(b); ca != cb {
			return cmp.Compare(cb, ca)
		}
		if ha, hb := s.fr.Heat(first+a), s.fr.Heat(first+b); ha != hb {
			return cmp.Compare(hb, ha)
		}
		return cmp.Compare(a, b)
	})
	return xs[:k]
}

// unkeep lets go of the pages a move to the CPU kept for its commit, and
// gives back those of the blocks still on their cards, their weights' and
// the history copied ahead: they were read for a move that did not take
// them, and the host keeps no copy of a block a card runs
// (releasePlacedPage, dropUnread).
func (p *PendingMove) unkeep() {
	s := p.s
	for i, li := range p.kept {
		s.keep(li, li+1, -1)
		if !s.devAt(li) {
			continue
		}
		s.releasePlacedPage(s.ld, li)
		if p.hist[i] {
			s.dropUnread(li)
		}
	}
	p.kept = nil
}

// ahead is a pending move's step at the start of each token: the token
// counts as one run beside the preparation while the pages are in flight,
// and the next block's history is copied ahead (copyAhead, copyUp).
func (p *PendingMove) ahead() {
	select {
	case <-p.done:
		if !p.toCPU && p.nextUp < len(p.cpu) {
			p.copyUp()
		}
	default:
		p.beside++
	}
	if p.toCPU && p.next < len(p.kept) {
		p.copyAhead()
	}
}

// copyUp is copyAhead from the CPU: the history of the next block of the
// range on the CPU that the card staged goes to the staged copy's pages,
// positions [0, at), so the commit sends up only what the tokens since
// wrote. It runs once the staging has finished, the session still running
// the block on the CPU.
func (p *PendingMove) copyUp() {
	s := p.s
	p.stale = p.stale || s.Session != p.sess || s.pos < p.at
	for !p.stale && p.nextUp < len(p.cpu) {
		i, li := p.nextUp, p.cpu[p.nextUp]
		p.nextUp++
		pg := &s.kv.layers[li]
		if !p.staged[len(p.blocks)+i] || s.devAt(li) || pg.p == 0 || pg.win > 0 || p.at <= 0 || s.readsOther(li) || s.kv.nHist(li) > 0 || s.kv.share != nil {
			continue
		}
		from, fok := s.routes[routeLanes].kvmig.(nn.KVRangeMigrator)
		to, tok := s.routes[routeView].kvmig.(nn.KVRangeMigrator)
		if !fok || !tok {
			p.stale = true
			return
		}
		_, _, k, v := kvMigBufs(s.kvlAt(li), p.at)
		p.up[i] = from.MigrateKVRange(li, 0, p.at, k, v, false) && to.MigrateKVRange(li, 0, p.at, k, v, true)
		return
	}
}

// copyAhead copies the history of the next kept block that can take it to
// the CPU's pages, positions [0, at): those the sequence does not write
// again. One block a token, at the token's start, so a token waits for one
// block's copy at most and the commit reads back only what the tokens since
// wrote. A block reading another's history, with histories past its rows',
// a window, or read by blocks on the CPU already moves its own way.
func (p *PendingMove) copyAhead() {
	s := p.s
	p.stale = p.stale || s.Session != p.sess || s.pos < p.at
	for !p.stale && p.next < len(p.kept) {
		i, li := p.next, p.kept[p.next]
		p.next++
		pg := &s.kv.layers[li]
		if !s.devAt(li) || pg.p == 0 || pg.win > 0 || p.at <= 0 || s.readsOther(li) || s.kv.nHist(li) > 0 || s.lanesRead(li, 0) {
			continue
		}
		from, fok := s.routes[routeView].kvmig.(nn.KVRangeMigrator)
		to, tok := s.routes[routeLanes].kvmig.(nn.KVRangeMigrator)
		if !fok || !tok {
			p.stale = true
			return
		}
		_, _, k, v := kvMigBufs(s.kvlAt(li), p.at)
		p.hist[i] = from.MigrateKVRange(li, 0, p.at, k, v, false) && to.MigrateKVRange(li, 0, p.at, k, v, true)
		return
	}
}

// histFrom is the position block li's history reached the target's pages
// ahead of the commit, 0 for none.
func (p *PendingMove) histFrom(li int) int {
	if p == nil || p.stale || p.s.Session != p.sess || p.s.pos < p.at {
		return 0
	}
	for i, k := range p.kept {
		if k == li && p.hist[i] {
			return p.at
		}
	}
	for i, k := range p.cpu {
		if k == li && p.up[i] {
			return p.at
		}
	}
	return 0
}

// rewound marks a pending move's history copied ahead stale once the bound
// session's position goes back below it.
func (s *Instance) rewound(pos int) {
	if p := s.pending; p != nil && s.Session == p.sess && pos < p.at {
		p.stale = true
	}
}

// migrateTail is migrateKV back to the CPU of a block whose positions
// [0, from) reached its pages ahead of the commit (copyAhead): only
// [from, pos) are read back.
func (s *Instance) migrateTail(li, from, pos int) bool {
	src, sok := s.routes[routeView].kvmig.(nn.KVRangeMigrator)
	dst, dok := s.routes[routeLanes].kvmig.(nn.KVRangeMigrator)
	if !sok || !dok || from >= pos {
		return s.migrateKV(li, pos, false)
	}
	_, _, k, v := kvMigBufs(s.kvlAt(li), pos-from)
	return src.MigrateKVRange(li, from, pos, k, v, false) && dst.MigrateKVRange(li, from, pos, k, v, true)
}

// migrateUp is migrateKV to the card of a block whose positions [0, from)
// reached its staged copy ahead of the commit (copyUp): only [from, pos)
// are sent up, and all of them where the card holds none of the first part.
func (s *Instance) migrateUp(li, from, pos int) bool {
	src, sok := s.routes[routeLanes].kvmig.(nn.KVRangeMigrator)
	dst, dok := s.routes[routeView].kvmig.(nn.KVRangeMigrator)
	if !sok || !dok || from <= 0 || from >= pos {
		return s.migrateKV(li, pos, true)
	}
	_, _, k, v := kvMigBufs(s.kvlAt(li), pos-from)
	if !src.MigrateKVRange(li, from, pos, k, v, false) || !dst.MigrateKVRange(li, from, pos, k, v, true) {
		return s.migrateKV(li, pos, true)
	}
	s.migrated(li, pos, true)
	return true
}

// prepareMove is PrepareMove to a card. With place the blocks of the range on
// the CPU are placed on it at the commit; without, they are the ones the card
// declined when MoveBlocks offered them, and are left out.
func (s *Instance) prepareMove(lo, hi int, to string, place bool) (*PendingMove, error) {
	nd, ok := s.ld.(nn.NamedDevice)
	if !ok {
		return nil, fmt.Errorf("model: no device that places blocks by name is attached, " +
			"so there is no device to move blocks to")
	}
	if s.pending != nil {
		return nil, fmt.Errorf("model: a move of blocks %d..%d to %s is pending",
			s.pending.lo, s.pending.hi-1, s.pending.to)
	}
	if lo < s.lo || hi > s.hi || lo >= hi {
		return nil, fmt.Errorf("model: blocks %d..%d are outside this instance's %d..%d", lo, hi-1, s.lo, s.hi-1)
	}
	lo, hi = s.groupWhole(lo, hi)
	var cpu []int
	for li := lo; li < hi; li++ {
		if !s.devAt(li) {
			if place {
				cpu = append(cpu, li)
			}
			continue
		}
		if err := s.movable(li); err != nil {
			return nil, err
		}
	}
	p := &PendingMove{s: s, lo: lo, hi: hi, to: to, cpu: cpu, done: make(chan struct{})}
	for li := lo; li < hi; li++ {
		if !s.devAt(li) {
			continue
		}
		if at, _ := nd.DeviceOf(li); at == nn.DeviceName(to) {
			continue
		}
		p.blocks = append(p.blocks, li)
		p.plans = append(p.plans, *s.planFor(li))
	}
	for _, li := range cpu {
		p.plans = append(p.plans, *s.planFor(li))
	}
	stage := append(slices.Clone(p.blocks), cpu...)
	p.staged, p.up = make([]bool, len(stage)), make([]bool, len(cpu))
	p.at, p.sess = s.pos, s.Session
	s.pending = p
	mover, ok := s.ld.(nn.BlockMover)
	// Staging reads the block's page and hands the tier its weights while the
	// Instance runs, a mixture block's every expert page with it: what the
	// commit would place (stagesWhole).
	if !ok || s.opt.hostMoves || len(stage) == 0 {
		close(p.done)
		return p, nil
	}
	// The projection the engine placed is prepared too when the move leaves
	// none of the instance's blocks beside it (Commit then moves it).
	var head *nn.Head
	if was, on := nd.HeadDeviceName(); on && s.head != nil && !s.headNamed && was != nn.DeviceName(to) {
		follows := true
		for li := s.lo; li < s.hi; li++ {
			if at, ok := nd.DeviceOf(li); ok && s.devAt(li) && at == was && (li < lo || li >= hi) {
				follows = false
			}
		}
		if follows {
			head = s.newHead()
		}
	}
	// Room for the history at the commit: the tokens the preparation runs
	// beside add to it.
	pos := s.pos + 256
	go func() {
		defer close(p.done)
		t0 := time.Now()
		all := true
		for i, li := range stage {
			if !s.stagesWhole(li) {
				all = false
				continue
			}
			w, err := s.blockWeights(li)
			if err != nil {
				all = false
				break
			}
			p.staged[i] = mover.StageBlock(li, to, &p.plans[i], &w, pos)
			all = all && p.staged[i]
		}
		if all && head != nil {
			p.headStaged = mover.StageHead(to, head)
		}
		p.prep = time.Since(t0)
	}()
	return p, nil
}

// stagesWhole says the commit places block li on a card whole, so staging
// it whole ahead is what the commit takes: every block but a mixture block
// whose routed experts the placement keeps on the CPU device, which goes to
// the card cut at them (offerCut).
func (s *Instance) stagesWhole(li int) bool {
	if !s.c.MoEAt(li) {
		return true
	}
	where := s.opt.experts
	if pl, named := s.placeOf(li); named && pl.Experts != "" {
		where = pl.Experts
	}
	return !expertsOnCPU(where)
}

// Ready reports that the target has finished preparing, so Commit will not
// wait for it, and a move to the CPU has copied every block's history it
// copies ahead (copyAhead, a block a token), and a move from the CPU has
// copied up every staged block's history it copies up (copyUp).
func (p *PendingMove) Ready() bool {
	select {
	case <-p.done:
		if p.toCPU {
			return p.stale || p.next >= len(p.kept)
		}
		return p.stale || p.nextUp >= len(p.cpu)
	default:
		return false
	}
}

// Cancel abandons a move that was not committed, freeing what the target
// prepared for it.
func (p *PendingMove) Cancel() {
	if p.closed {
		return
	}
	<-p.done
	p.closed = true
	p.s.pending = nil
	p.unkeep()
	if mover, ok := p.s.ld.(nn.BlockMover); ok {
		mover.Unstage(p.lo, p.hi)
	}
}

// Commit makes the move, between two tokens: each block's history goes to
// the target and the route switches. It waits for the preparation if it is
// still running (Waited); a caller that commits once Ready waits none.
func (p *PendingMove) Commit() (mv BlockMove, err error) {
	s := p.s
	if p.closed {
		return mv, fmt.Errorf("model: the move was already committed or cancelled")
	}
	t0 := time.Now()
	var waited time.Duration
	staged, took := 0, 0
	mover, _ := s.ld.(nn.BlockMover)
	if mover != nil {
		took = mover.TakenStaged()
	}
	defer func() {
		if mover != nil && !p.toCPU {
			staged = mover.TakenStaged() - took
		}
		mv.Pause, mv.Waited, mv.Beside, mv.Staged, mv.Prepare = time.Since(t0), waited, p.beside, staged, p.prep
	}()
	defer func() { err = s.settled(err) }()
	<-p.done
	waited = time.Since(t0)
	p.closed = true
	s.pending = nil
	if p.toCPU {
		for i, li := range p.kept {
			if p.staged[i] && s.fr.Resident(s.m.Container.PageOf(li)) {
				staged++
			}
		}
		mv, err = s.moveOffCards(p.lo, p.hi, p)
		p.unkeep()
		return mv, err
	}
	if len(p.cpu) > 0 {
		placed, err := s.placeOnto(p.lo, p.hi, p.to, p)
		for _, li := range placed {
			if from := p.histFrom(li); from > 0 {
				mv.KVAhead += s.blockHistoryAt(li, from)
			}
			mv.KVBytes += s.blockHistoryAt(li, s.pos)
			mv.RecBytes += s.recBytesOf(li)
		}
		mv.Moved = placed
		if err != nil {
			if mover, ok := s.ld.(nn.BlockMover); ok {
				mover.Unstage(p.lo, p.hi)
			}
			return mv, err
		}
		for _, li := range p.cpu {
			if !s.devAt(li) {
				mv.Declined = append(mv.Declined, li)
			}
		}
	}
	nd := s.ld.(nn.NamedDevice)
	headWas, headOn := nd.HeadDeviceName()
	headOn = headOn && s.head != nil && !s.headNamed
	mover, direct := s.ld.(nn.BlockMover)
	direct = direct && !s.opt.hostMoves
	// A move the tier does not make takes each block with one view holding
	// it: every other session's history comes home first and goes up to the
	// target at the settle. A move it makes carries them card to card with
	// the block instead (carryHist), so nothing of theirs reaches host
	// memory.
	if !direct {
		n, bytes, verr := s.vacate(p.lo, p.hi)
		mv.Homed, mv.HostBytes = mv.Homed+n, mv.HostBytes+bytes
		if verr != nil {
			return mv, verr
		}
	}
	for i, li := range p.blocks {
		if at, _ := nd.DeviceOf(li); at == nn.DeviceName(p.to) {
			continue
		}
		path, copied, moved := "", uint64(0), false
		err = nn.ErrNotDirect
		if direct {
			path, copied, moved, err = s.moveBlockDirect(mover, li, p.to, &p.plans[i])
		}
		if errors.Is(err, nn.ErrNotDirect) {
			n, bytes, verr := s.vacate(li, li+1)
			mv.Homed, mv.HostBytes = mv.Homed+n, mv.HostBytes+bytes
			if verr != nil {
				return mv, verr
			}
			path = nn.CPU
			moved, err = s.moveThroughMemory(nd, li, p.to)
		}
		if err != nil {
			if mover != nil {
				mover.Unstage(p.lo, p.hi)
			}
			return mv, err
		}
		if !moved {
			mv.Declined = append(mv.Declined, li)
			continue
		}
		if direct {
			if err := s.carryHist(&mv, li, p.to, &p.plans[i]); err != nil {
				if mover != nil {
					mover.Unstage(p.lo, p.hi)
				}
				return mv, err
			}
		}
		mv.Moved = append(mv.Moved, li)
		mv.KVBytes += s.blockHistoryAt(li, s.pos)
		mv.RecBytes += s.recBytesOf(li)
		mv.Copied += copied
		mv.Path = slowerPath(mv.Path, path)
	}
	if mover != nil {
		// A declined block's staged copy, if the target kept one, and what
		// the moved blocks left on their sources.
		mover.Unstage(p.lo, p.hi)
		defer mover.RetireMoved()
	}
	slices.Sort(mv.Moved)
	slices.Sort(mv.Declined)
	// The projection the engine placed follows once nothing of this instance
	// is left beside it: a head alone on a card costs a crossing a token and
	// holds the card.
	if headOn && headWas != nn.DeviceName(p.to) && len(mv.Moved) > 0 && !s.anyBlockOn(nd, headWas) {
		if mv.Head, err = nd.PrepHeadOn(p.to, s.newHead()); err != nil {
			return mv, err
		}
	}
	if len(mv.Moved) > 0 {
		back, err := s.headBack(p.to)
		mv.Head = mv.Head || back
		if err != nil {
			return mv, err
		}
	}
	return mv, nil
}

// headBack places the projection a move to the CPU took home (headHome) on
// to, the card a move brings blocks back to.
func (s *Instance) headBack(to string) (bool, error) {
	nd, ok := s.ld.(nn.NamedDevice)
	if !s.headHome || s.head != nil || !ok {
		return false, nil
	}
	h := s.newHead()
	took, err := nd.PrepHeadOn(to, h)
	if took {
		s.head, s.headReady, s.headHome = h, h, false
	}
	return took, err
}

// headBackAny is headBack with no device named: the projection a move to the
// CPU took home (headHome) goes back wherever the tier has room for it, as
// the attach places it. It is what a move over a SET of devices can do --
// there is no one name to bring the projection to -- and a tier that refuses
// it leaves it on the CPU, where the instance projects.
func (s *Instance) headBackAny() bool {
	if !s.headHome || s.head != nil || s.ld == nil {
		return false
	}
	h := s.newHead()
	if !s.ld.PrepHead(h) {
		return false
	}
	s.head, s.headReady, s.headHome = h, h, false
	return true
}

// HeadOwed says the projection the engine places, not one the caller named,
// runs on the CPU while a device could run it: an attach that placed no
// block -- a load that found no room on its card -- never offered it, and
// placing blocks later does not (PlaceBlocks).
func (s *Instance) HeadOwed() bool {
	if s.head != nil || s.headNamed || s.ld == nil || s.outW.Data == nil || !s.opt.headPlace || s.c != s.m.Cfg {
		return false
	}
	p := s.opt.place
	return p == nil || p.Head == nil
}

// OfferHead places the owed projection (HeadOwed) on whichever device has
// room for it, once a device runs a block of this instance, as the attach
// offers it (placeHead): it is read in full every token. It reports whether
// a device took it. Call it between tokens, like every placement call.
func (s *Instance) OfferHead() bool {
	if !s.HeadOwed() || s.devCount() == 0 {
		return false
	}
	h := s.newHead()
	if !s.ld.PrepHead(h) {
		return false
	}
	s.head, s.headReady, s.headHome = h, h, false
	return true
}

// HeadHome gives the projection the engine placed back to its device, and
// the instance projects on the CPU until OfferHead or a placement places it
// again; a move of blocks does not bring it back. A projection the caller
// named stays (MoveHead). It reports whether one moved. Call it between
// tokens.
func (s *Instance) HeadHome() bool {
	if s.head == nil || s.headNamed {
		return false
	}
	s.releaseHead()
	s.headHome = false
	return true
}

// MoveHead moves the output projection to the device named to, the CPU
// (nn.CPU) as any other: a card places it there, beside the blocks or on its
// own, and the CPU projects with the card's copy given back (ReleaseHead). The
// projection is then named there: a move of blocks leaves it where it is
// until a move names it again, and a placement decides it anew. A card that
// refuses it leaves it where it was, mv.Head false. Call it between tokens,
// as MoveBlocks.
func (s *Instance) MoveHead(to string) (mv BlockMove, err error) {
	if s.pending != nil {
		return mv, fmt.Errorf("model: a move of blocks %d..%d to %s is pending",
			s.pending.lo, s.pending.hi-1, s.pending.to)
	}
	t0 := time.Now()
	defer func() { mv.Pause = time.Since(t0) }()
	if onCPU(to) {
		s.headNamed, s.headHome = true, false
		if s.head == nil && s.headReady == nil {
			return mv, nil
		}
		s.releaseHead()
		mv.Head = true
		return mv, nil
	}
	nd, ok := s.ld.(nn.NamedDevice)
	if !ok {
		return mv, fmt.Errorf("model: no device that places the projection by name is attached, " +
			"so there is no device to move it to")
	}
	if s.outW.Data == nil {
		return mv, fmt.Errorf("model: this instance has no output projection to move")
	}
	if at, on := nd.HeadDeviceName(); on && s.head != nil && at == nn.DeviceName(to) {
		s.headNamed = true
		return mv, nil
	}
	h := s.newHead()
	took, err := nd.PrepHeadOn(to, h)
	if took {
		s.head, s.headReady, s.headNamed, s.headHome = h, h, true, false
	}
	mv.Head = took
	return mv, err
}

// releaseHead gives the projection's copy back to the device holding it,
// and the instance projects on the CPU. Every session under s lets the
// copy go with the bound one: each projects through s, and a view that ran
// the projection keeps the card's copy for itself otherwise.
func (s *Instance) releaseHead() {
	if nd, ok := s.ld.(nn.NamedDevice); ok && (s.head != nil || s.headReady != nil) {
		at, on := nd.HeadDeviceName()
		nd.ReleaseHead()
		if on {
			s.releaseHeadViews(at)
		}
	}
	s.head, s.headReady = nil, nil
}

// releaseHeadViews lets the views of s's sessions other than the bound one,
// its own session's among them, give back the projection they ran on the
// device named at. A view whose projection runs elsewhere keeps it.
func (s *Instance) releaseHeadViews(at string) {
	release := func(o *Session) {
		if o == nil || o == s.Session || o.ld == nil {
			return
		}
		if v, ok := o.ld.(nn.NamedDevice); ok {
			if name, on := v.HeadDeviceName(); on && name == at {
				v.ReleaseHead()
			}
		}
	}
	for _, o := range s.hist {
		release(o)
	}
	release(s.own)
}

// slowerPath is the slower of two history paths, "" being none.
func slowerPath(a, b string) string {
	rank := map[string]int{"": 3, "peer": 2, "staged": 1, nn.CPU: 0}
	if rank[b] < rank[a] {
		return b
	}
	return a
}

// moveBlockDirect moves block li through the tier: the history is copied from
// the source's pages to the target's and never passes through host memory. A linear block's
// summary, a few kilobytes, is read back and goes up as it does on every other
// move. nn.ErrNotDirect changed nothing.
func (s *Instance) moveBlockDirect(mover nn.BlockMover, li int, to string, plan *nn.LayerPlan) (string, uint64, bool, error) {
	if !s.migrateRec(li, false) {
		return "", 0, false, fmt.Errorf("model: block %d's recurrent summary would not come home", li)
	}
	res, err := mover.MoveBlock(li, to, plan, nil, s.pos)
	if errors.Is(err, nn.ErrNotStaged) {
		var w nn.LayerWeights
		if w, err = s.blockWeights(li); err != nil {
			return "", 0, false, err
		}
		res, err = mover.MoveBlock(li, to, plan, &w, s.pos)
	}
	if err != nil || !res.Moved {
		return "", 0, false, err
	}
	if !s.migrateRec(li, true) {
		s.ld.ReleaseLayers(li, li+1)
		s.unmarkOnDev(li)
		return "", 0, false, fmt.Errorf("model: block %d reached %s but its recurrent summary did not; "+
			"it runs on the host", li, to)
	}
	s.releasePlacedPage(s.ld, li)
	s.heldFollows(li)
	return res.Path, res.Bytes, true, nil
}

// carryHist takes the history of every session the move was not made for to
// the device block li now runs on, each through that session's own view of
// the tier: the pages go card to card exactly as the moving session's did
// (moveBlockDirect), the block's copy on the source staying until the last
// of them has left it. The instance's placement is the move's, so a carried
// session's history is where the instance places the block and it comes
// back to nothing at the settle. A session the tier will not carry -- a
// batch's rows, a device keeping the contiguous cache -- comes home instead
// (homeHist) and goes up to the target at the settle, counted in mv.Homed.
func (s *Instance) carryHist(mv *BlockMove, li int, to string, plan *nn.LayerPlan) error {
	cur := s.Session
	defer func() { s.Session = cur }()
	if !cur.away {
		s.hold(cur)
	}
	carry := func(o *Session) error {
		if o == cur || o.ld == nil || o.parked || li >= len(o.held) || o.held[li].route != routeView {
			return nil
		}
		s.Session = o
		if mover, ok := o.ld.(nn.BlockMover); ok {
			path, copied, moved, err := s.moveHistDirect(mover, li, to, plan)
			switch {
			case err != nil && !errors.Is(err, nn.ErrNotDirect):
				return err
			case err == nil && moved:
				mv.Carried++
				mv.Copied += copied
				mv.Path = slowerPath(mv.Path, path)
				return nil
			}
		}
		n, err := s.homeHist(o, li)
		if err != nil {
			return err
		}
		o.away = true
		mv.Homed++
		mv.HostBytes += n
		mv.Path = slowerPath(mv.Path, nn.CPU)
		return nil
	}
	for _, o := range s.hist {
		if err := carry(o); err != nil {
			return err
		}
	}
	if s.own != nil {
		return carry(s.own)
	}
	return nil
}

// moveHistDirect is moveBlockDirect for a session the move was not made for:
// the tier routes this session's copy of block li to the target and copies
// its history there, and the instance's placement and its host pages are
// left to the move itself. False with no error is the target refusing this
// session's history, nn.ErrNotDirect a copy the tier will not make; both
// leave the history where it was.
func (s *Instance) moveHistDirect(mover nn.BlockMover, li int, to string, plan *nn.LayerPlan) (string, uint64, bool, error) {
	if !s.migrateRec(li, false) {
		return "", 0, false, fmt.Errorf("model: block %d's recurrent summary would not come home", li)
	}
	res, err := mover.MoveBlock(li, to, plan, nil, s.pos)
	if errors.Is(err, nn.ErrNotStaged) {
		var w nn.LayerWeights
		if w, err = s.blockWeights(li); err != nil {
			return "", 0, false, err
		}
		res, err = mover.MoveBlock(li, to, plan, &w, s.pos)
	}
	if err != nil || !res.Moved {
		return "", 0, false, err
	}
	if !s.migrateRec(li, true) {
		return "", 0, false, fmt.Errorf("model: block %d reached %s for a session sharing it, "+
			"but that session's recurrent summary did not", li, to)
	}
	return res.Path, res.Bytes, true, nil
}

// moveThroughMemory moves block li to the device named to through this instance's
// own cache: the history is read back to the session's cache (MigrateKV copies, so the source keeps
// its rows until the target has them), the target takes the block, which
// frees it on the source, and the history goes up to the target. False means
// the target refused the block, which then stays where it was.
func (s *Instance) moveThroughMemory(nd nn.NamedDevice, li int, to string) (bool, error) {
	if !s.migrateKV(li, s.pos, false) || !s.migrateRec(li, false) {
		return false, fmt.Errorf("model: block %d's history would not come home from its device", li)
	}
	plan, w, err := s.blockOffer(li)
	if err != nil {
		return false, err
	}
	took, err := nd.PrepLayerOn(to, li, &plan, &w)
	if err != nil || !took {
		return false, err
	}
	if !s.migrateKV(li, s.pos, true) || !s.migrateRec(li, true) {
		// The weights are on the target with no history; the history is in host memory,
		// so the block runs there instead of attending over empty pages.
		s.ld.ReleaseLayers(li, li+1)
		s.unmarkOnDev(li)
		return false, fmt.Errorf("model: block %d reached %s but its history did not; "+
			"it runs on the host", li, to)
	}
	s.releasePlacedPage(s.ld, li)
	s.heldFollows(li)
	return true, nil
}

// anyBlockOn reports whether a block of this instance is on the named device.
func (s *Instance) anyBlockOn(nd nn.NamedDevice, name string) bool {
	for li := s.lo; li < s.hi; li++ {
		if !s.devAt(li) {
			continue
		}
		if at, ok := nd.DeviceOf(li); ok && at == name {
			return true
		}
	}
	return false
}

// DeviceOf is the name of the device holding block li, and whether a device
// holds it.
func (s *Instance) DeviceOf(li int) (string, bool) {
	if !s.devAt(li) {
		return "", false
	}
	if nd, ok := s.named(); ok {
		return nd.DeviceOf(li)
	}
	return "", true
}

// named is the device that names where the instance's blocks are: its own
// session's view, which every placement runs through (Place) -- another
// instance on the tier may run a block on another card, each view routed to
// its own copy -- else the bound session's, or the device the instance is
// placed on where neither has one.
func (s *Instance) named() (nn.NamedDevice, bool) {
	if s.own != nil {
		if nd, ok := s.own.ld.(nn.NamedDevice); ok {
			return nd, true
		}
	}
	if nd, ok := s.ld.(nn.NamedDevice); ok {
		return nd, true
	}
	nd, ok := s.ldCand.(nn.NamedDevice)
	return nd, ok
}

// blockHistoryAt is historyAt for block li alone.
func (s *Instance) blockHistoryAt(li, pos int) uint64 {
	if li < s.kv.lo || li >= len(s.kv.layers) {
		return 0
	}
	pg := &s.kv.layers[li]
	if pg.p == 0 {
		return 0
	}
	n := pos
	if pg.win > 0 && n > pg.win+pg.p {
		n = pg.win + pg.p
	}
	per := uint64(pg.pp) * 4 / uint64(pg.p) // a key's and a value's row
	if pg.latent {
		return uint64(n) * per
	}
	return 2 * uint64(n) * per
}

// recBytesOf is block li's recurrent summary in bytes, every row's.
func (s *Instance) recBytesOf(li int) uint64 {
	if !s.keepsRec(li) {
		return 0
	}
	nc, ns := s.recLens(li)
	return uint64(nc+ns) * 4
}

// BlockHistory is what block li's history costs, so a caller can say how much
// of it a move carries at any position: a recurrent summary's bytes (fixed)
// and the bytes each kept position adds, which a windowed block stops adding
// once `window` positions are held (zero keeps every position). It is
// blockHistoryAt's arithmetic in its two parts.
func (s *Instance) BlockHistory(li int) (perPos uint64, window int, state uint64) {
	state = s.recBytesOf(li)
	if li < s.kv.lo || li >= len(s.kv.layers) {
		return 0, 0, state
	}
	pg := &s.kv.layers[li]
	if pg.p == 0 {
		return 0, 0, state
	}
	perPos = uint64(pg.pp) * 4 / uint64(pg.p)
	if !pg.latent {
		perPos *= 2
	}
	if pg.win > 0 {
		window = pg.win + pg.p
	}
	return perPos, window, state
}
