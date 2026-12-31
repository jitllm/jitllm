package engine

import (
	"fmt"
	"time"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/nn"
)

// MaxPrefillChunk is the most rows a step on the CPU device carries.
const MaxPrefillChunk = nn.MaxHostPrefillChunk

// chunkWidth is how many rows one prompt chunk runs: the host's chunk, or the
// device's where the session places blocks.
func (s *Instance) chunkWidth() int {
	if s.devCount() > 0 {
		return s.chunkOn(routeView)
	}
	return s.chunkOn(routeLanes)
}

// Prefill runs a whole prompt through the model in batches and returns the
// logits for its LAST token.
//
// Decode reads every weight once per token and is memory-bound; prefill reads
// them once per chunk, so arithmetic intensity rises with the batch. The graph
// is identical to Forward's: every matvec becomes a matmul over the chunk, and
// attention stays per token because token i attends only up to p0+i.
func (s *Instance) Prefill(tokens []int32) ([]float32, error) {
	defer s.fr.Enter()()
	if err := s.retireErr; err != nil {
		s.retireErr = nil
		return nil, err
	}
	return s.prefillInto(0, tokens)
}

// PrefillLogits is Prefill with every row's logits, row-major over tokens into
// logits (len(tokens)*NVocab), and their normed rows into hidden
// (len(tokens)*NEmbd): a prompt's own distribution, one pass over the weights
// for all its rows, the speculation step's (stepRows).
func (s *Instance) PrefillLogits(tokens []int32, logits, hidden []float32) error {
	defer s.fr.Enter()()
	if err := s.retireErr; err != nil {
		s.retireErr = nil
		return err
	}
	s.kv.note(s.seqPos(0), tokens...)
	return s.stepRows(tokenRows(tokens), &rowsOut{logits: logits, hidden: hidden})
}

// PrefillMixed prefills a prompt made of token runs and precomputed embedding
// runs. It is the prefill half of the embedding seam; see
// ForwardEmbd.
func (s *Instance) PrefillMixed(spans ...model.Span) ([]float32, error) {
	return s.prefillMixedAt(0, spans...)
}

// prefillMixedAt is PrefillMixed into one sequence slot.
func (s *Instance) prefillMixedAt(slot int, spans ...model.Span) ([]float32, error) {
	defer s.fr.Enter()()
	return s.prefillSpans(slot, spans...)
}

// prefillSpans is prefillMixedAt under the pager the caller holds.
func (s *Instance) prefillSpans(slot int, spans ...model.Span) ([]float32, error) {
	spans, err := s.spanRows(spans, 0)
	if err != nil {
		return nil, err
	}
	src, err := s.spanSrc(spans)
	if err != nil {
		return nil, err
	}
	s.bidirRuns(slot, spans)
	// The device forgets the runs with the prompt: a later call at those
	// positions (a decode, another session's step) is causal.
	defer func() {
		if len(s.bidir) > 0 {
			if kd, ok := s.ld.(nn.KeyRunDevice); ok {
				kd.SetKeyRuns(nil, nil)
			}
		}
		s.bidir = s.bidir[:0]
	}()
	// Every row's place on the rotary axes, from the spans: an image's rows
	// at their grid coordinates and the text after it where the reference
	// resumes it.
	p0, total := s.seqPos(slot), src.len()
	next, err := s.spanRope(slot, p0, spans)
	if err != nil {
		return nil, err
	}
	// The rows after the prompt -- decode, a step -- turn where it left off,
	// which an image has moved away from their cache positions.
	s.markRope(slot, p0+total, next-(p0+total))
	// Every row's id for the page keys: a named picture's rows are named as
	// tokens are (spanKey), so the pages from here on can be sealed and found.
	if slot == 0 {
		s.kv.note(p0, s.spanKey(p0, spans)...)
	}
	defer s.tokensOf(spans)()
	return s.prefillSrc(slot, src, s.lo, s.hi)
}

// bidirRuns records the bidirectional runs of a mixed prompt, at the positions
// they will occupy, each of any length: the chunk a run starts in ends where
// it does (bidirChunk). Single sequence only: a batch slot's rows go through
// the device as a causal prefill (nn.RowsDevice), which has no run to widen.
func (s *Instance) bidirRuns(slot int, spans []model.Span) {
	c := s.c
	p := s.seqPos(slot)
	if s.bidirAll {
		// The whole prompt is one run (a non-causal decoder's, its pictures'
		// rows among the text's).
		n := 0
		for _, sp := range spans {
			n += sp.N(c.NEmbd)
		}
		s.bidir = append(s.bidir, nn.KeyRun{Lo: p, Hi: p + n})
		return
	}
	for _, sp := range spans {
		n := sp.N(c.NEmbd)
		if sp.Bidir && n > 0 {
			s.bidir = append(s.bidir, nn.KeyRun{Lo: p, Hi: p + n})
		}
		p += n
	}
}

// tokensOf sets spanTok to every row's token of a mixed prompt -- a token
// span's ids, an embedding span's Tokens when it names them, -1 for a row
// with none -- for a model that reads the token past the embedding (per-layer
// embeddings, ple.go), and returns its reset. A no-op elsewhere.
func (s *Instance) tokensOf(spans []model.Span) func() {
	if !s.inputsSide() {
		return func() {}
	}
	s.spanTok = s.spanTok[:0]
	for _, sp := range spans {
		if sp.Rows() && sp.Tokens == nil {
			for range sp.N(s.c.NEmbd) {
				s.spanTok = append(s.spanTok, -1)
			}
			continue
		}
		s.spanTok = append(s.spanTok, sp.Tokens...)
	}
	return func() { s.spanTok = nil }
}

// spanSrc is one flat row source over a mixed prompt's spans, so the chunk
// loop indexes it the same way it indexes tokens. An embedding span's Tokens
// name its rows' ids and are not looked up; a picture carrying tokens is a
// caller bug and is refused rather than resolved by precedence.
func (s *Instance) spanSrc(spans []model.Span) (rowSrc, error) {
	c := s.c
	total := 0
	for i, sp := range spans {
		if sp.Embd != nil && len(sp.Embd)%c.NEmbd != 0 {
			return rowSrc{}, fmt.Errorf("model: PrefillMixed: span %d is %d floats, not a multiple of n_embd %d",
				i, len(sp.Embd), c.NEmbd)
		}
		if sp.Embd != nil && sp.Tokens != nil {
			if len(sp.Tokens) != sp.N(c.NEmbd) {
				return rowSrc{}, fmt.Errorf("model: PrefillMixed: span %d names %d token ids for %d rows",
					i, len(sp.Tokens), sp.N(c.NEmbd))
			}
			for _, id := range sp.Tokens {
				if int(id) < 0 || int(id) >= c.NVocab {
					return rowSrc{}, errToken{id, c.NVocab}
				}
			}
		}
		total += sp.N(c.NEmbd)
	}
	if total == 0 {
		return rowSrc{}, errEmptyPrompt{}
	}
	if cap(s.srcTok) < total {
		s.srcTok = make([]int32, 0, total)
	}
	src := rowSrc{tok: s.srcTok[:0]}
	for _, sp := range spans {
		if sp.Embd != nil {
			src.given = append(src.given, givenRun{at: len(src.tok), rows: sp.Embd, side: sp.Deep, n: len(sp.Embd) / c.NEmbd})
			if sp.Tokens != nil {
				src.tok = append(src.tok, sp.Tokens...)
				continue
			}
			for range sp.N(c.NEmbd) {
				src.tok = append(src.tok, -1)
			}
			continue
		}
		for _, id := range sp.Tokens {
			if int(id) < 0 || int(id) >= c.NVocab {
				return rowSrc{}, errToken{id, c.NVocab}
			}
		}
		src.tok = append(src.tok, sp.Tokens...)
	}
	return src, nil
}

func (s *Instance) prefillInto(slot int, tokens []int32) ([]float32, error) {
	c := s.c
	for _, id := range tokens {
		if int(id) < 0 || int(id) >= c.NVocab {
			return nil, errToken{id, c.NVocab}
		}
	}
	if c.NonCausal && s.emb == nil && slot == 0 {
		// A non-causal model's prompt is one run, whatever chunks a device
		// takes: every row reads every other.
		return s.prefillSpans(slot, model.Span{Tokens: tokens, Bidir: true})
	}
	if slot == 0 {
		s.kv.note(s.seqPos(0), tokens...)
	}
	return s.prefillSrc(slot, tokenRows(tokens), s.lo, s.hi)
}

// ErrPrefillInterrupted is a prefill stopped between chunks because its
// interrupt (SetPrefillInterrupt) asked. The sequence holds the chunks that
// ran and nothing after them; the caller resets it before reusing the Instance.
const ErrPrefillInterrupted modelError = "model: prefill interrupted"

// SetPrefillInterrupt has every chunked prefill ask f before each chunk,
// telling it the sequence's position there -- the rows before the chunk, a
// restored prefix's among them -- and stop with ErrPrefillInterrupted when it
// answers true: a server stops a long prompt whose client has gone without
// waiting out the whole prefill, and reports how far a prompt has run. nil
// removes it. f runs on the prefill's goroutine, between chunks, never
// inside one.
func (s *Session) SetPrefillInterrupt(f func(pos int) bool) { s.interrupt = f }

// promptCalls tells the device whether the calls that follow are a prompt's
// (nn.PromptDevice).
func (s *Instance) promptCalls(on bool) {
	if s.ldPrompt != nil {
		s.ldPrompt.SetPrompt(on)
	}
}

// prefillSrc is the chunked prefill over an abstract row source. src[i] fills
// one n_embd-wide row of the residual stream, and is either a vocabulary
// lookup or a caller-supplied embedding -- the two entry points differ in
// nothing else, which is the whole point of the seam. ids is the prompt when
// every row is a vocabulary lookup (nil otherwise), which lets a device holding
// the tied embedding gather the rows itself (nn.EmbedDevice). rp, when not
// nil, is every row's multi-axis rotary position (spanRope); nil rows advance
// like text (ropeOf).
func (s *Instance) prefillSrc(slot int, src rowSrc, from, to int) ([]float32, error) {
	if err := s.marksHeld(); err != nil {
		return nil, err
	}
	m, c := s.m, s.c
	total := src.len()
	if total == 0 {
		return nil, errEmptyPrompt{}
	}
	// Blocks that keep no history -- an input's rows' -- run their rows as
	// one key run of their own from position 0, at their own geometry, their
	// k and v the session's transient ones: the session's position, its
	// history and its prompt's key runs are as they were.
	keyless := from < to && s.callOnly(from)
	ran := 0
	at := func() int {
		if keyless {
			return ran
		}
		return s.seqPos(slot)
	}
	if keyless {
		k := s.callOf(from)
		if total > s.geomOf(k).maxSeq {
			return nil, errFull{s.geomOf(k).maxSeq, total}
		}
		if s.passApart {
			prev := s.Session
			apart := &Session{model: s.m, ld: prev.ld, tier: prev.tier, kv: prev.kv}
			apart.routes[routeView] = prev.routes[routeView]
			s.bindLanes(apart)
			s.Session = apart
			defer func() { s.Session = prev }()
		}
		s.transientKV(k)
		s.ops.keyRuns++
		s.ops.passSess, s.ops.passFrame = s.Session, s.callFrame
		was := s.bidir
		s.ops.keyRun[0] = nn.KeyRun{Lo: 0, Hi: total}
		s.geo, s.bidir = k, s.ops.keyRun[:]
		c = s.geoC()
		defer func() { s.geo, s.bidir, s.rowsFresh = 0, was, false }()
	}
	// Every row's token for what reads it past the embedding (per-layer
	// embeddings, DeepSeek V4's hash blocks): -1 where a row has none.
	rowIDs := src.tok
	if !keyless {
		s.relocateFresh(total)
	}
	if s.wholeRun() {
		s.reserveRows(from, to, total)
	}
	// One token is decode; the batched path would allocate megabytes to beat
	// it by nothing. Single-sequence only, because Forward writes row 0; a
	// batch slot takes the chunked path at any length, and so does a prompt
	// that picks labels, whose pick is the chunked path's last row: a
	// restored prompt's tail may be a row or two. Nor is a restored prompt's
	// row decode: the run that stored the prompt computed it in the prompt's
	// form, and a restore answers as that run did.
	if (total == 1 || total <= s.forwardRowsFor() && len(src.given) == 0) && s.emb == nil && !keyless && !s.picks() &&
		(slot != 0 || !s.restoredTail()) {
		var lg []float32
		var err error
		s.forwardPrompts++
		for i := range total {
			s.tok = rowIDs[i]
			if lg, err = s.forward(func() error {
				g := src.givenAt(i, c.NEmbd)
				if g == nil {
					// A token's row, as a decode step embeds it.
					if err := s.embed(rowIDs[i]); err != nil {
						return err
					}
				} else {
					st := &s.inScr
					st.tok1[0], st.pos1[0] = max(rowIDs[i], 0), s.pos
					if why := s.givenRows(s.resid(), s.ple, g, st.tok1[:], st.pos1[:], s.plane(1)); why != nn.DeclineServes {
						return s.embedDeclined(why)
					}
					s.trace(-1, "embd", s.x)
				}
				s.layDraft(s.resid(), 1, i)
				// The given side rows over the input rows' zeros.
				s.fillGivenSide(src, i, 1, s.ple)
				return nil
			}); err != nil {
				return nil, err
			}
			s.promptRows++
		}
		// The decode rows after it are tokens: their given side rows are zeros.
		if s.givenSide() {
			clear(s.ple)
		}
		return lg, nil
	}
	if !keyless && at()+total > s.maxSeq {
		return nil, errFull{s.maxSeq, s.reqSeq}
	}
	if !keyless {
		s.recPrefill = true
		defer func() { s.recPrefill = false }()
	}
	// Every device call from here on is the prompt's, its last row's head
	// too (nn.PromptDevice).
	s.promptCalls(true)
	defer s.promptCalls(false)
	// A bidirectional embedding run is one chunk: no row's attention exists
	// until every row's k and v are in the cache. A mean-pooled one is one
	// chunk too: its readout pools every row in one call.
	bidir := s.wholeRun()
	whole := bidir || s.emb != nil && (s.emb.whole || s.emb.pool == jlm.PoolMean)
	chunkCap := s.chunkWidth()
	// A speculation step that wants more than its last row's outputs runs as
	// one chunk: the rows it wants are read out of the last chunk's residual,
	// and a verification is a handful of rows.
	spanAll := s.rows != nil && s.rows.from < total-1
	if whole || spanAll {
		chunkCap = total
	}
	chunkRows := min(chunkCap, total)
	sizeFor := func(rows int) {
		s.growRows(rows)
	}
	sizeFor(chunkRows)
	// The prompt's history at once, and a chunk's past it for the tokens
	// after, where the room is free: grown a chunk at a time, a pool doubles
	// several times inside the prompt, each a copy of every layer's history.
	if e, ok := s.ld.(nn.KVExpecter); ok && total > chunkRows && s.devCount() > 0 && !s.opt.noKVPrewarm {
		e.ExpectKV(min(total+nn.MaxDevicePrefillChunk, s.maxSeq-at()))
	}

	// A prompt's chunks are placed beside any session decoding (serving.go);
	// a mixture's are not: its expert GEMMs are a few routed tokens each.
	var place *prefillPlace
	if c.NExpert == 0 {
		place = &prefillPlace{s: s}
		defer place.end()
	}
	// headDone says the last chunk's submission ran the output projection on
	// its last row (the folded head), so s.logits are filled and the tail call
	// below is not needed.
	headDone := false
	// lastBase is where the last chunk starts: a speculation step's wanted
	// rows are in it (finishRows).
	lastBase := 0
	// The prompt's host blocks may stream through the device for it
	// (prefillstream.go): measured on its first two chunks, undone after the
	// last.
	chunks := (total + nn.MaxDevicePrefillChunk - 1) / nn.MaxDevicePrefillChunk
	// Not with a bidirectional run either: a streamed block runs on the device
	// without being told of it.
	ps := s.newPrefillStreamer(chunks, bidir || len(s.bidir) > 0)
	defer func() { ps.finish(at()) }()
	var fold headFold
	defer fold.undo()
	for base := 0; base < total; {
		if s.interrupt != nil && !keyless && s.interrupt(at()) {
			return nil, ErrPrefillInterrupted
		}
		ps.before(at())
		if place != nil {
			place.at()
		}
		width := s.chunkOn(routeLanes)
		if whole || spanAll {
			width = total
		}
		// Snapped to the page boundary when a hybrid is being cached: a
		// recurrent summary exists for a boundary only at the instant the
		// position is exactly there, so a chunk must not step over it. A
		// speculation step's rows are its own and may be rolled back, so it
		// seals no summary mid-step (the boundary is sealed when the position
		// next passes it).
		if !keyless && s.recurrent() && s.kv.ns != "" && !spanAll {
			if pb := s.recurrentBoundary(); pb > 0 {
				if next := ((at() / pb) + 1) * pb; next > at() {
					width = min(width, next-at())
				}
			}
		}
		// The device gets the full width, not the host tuner's. A chunk's
		// kernels are built for that width, and what it costs follows the
		// rows it carries, not the width: measured, d1-3B every block placed,
		// 64 rows 13.3 ms and 512 57.4 ms on the V100 (CUDA), 116 ms and
		// 834 ms on the M4 (Metal).
		if s.devCount() > 0 && !whole && !spanAll {
			width = s.chunkOn(routeView)
			// One submission's width when a run is in the prompt: a pipelined
			// chunk is cut into pieces, and a piece must not cut a run.
			if len(s.bidir) > 0 {
				width = min(width, nn.MaxDevicePrefillChunk)
			}
		}
		n := min(width, total-base)
		// A bidirectional run is never cut (bidir.go): a chunk that starts
		// in one ends where it does, past the chunk's width if it must.
		if len(s.bidir) > 0 && !s.bidirCutFault {
			n = min(s.bidirChunk(at(), n), total-base)
		}
		// A placed linear block's summary is a restore point only where a
		// chunk ends (recChunkPoint), so on a device a chunk that would step
		// over the mark ends at it: the prompt after this one resumes where
		// the two part, as a host block's row loop lets it (recRowPoint).
		if m := s.recMark - at(); m > 0 && m < n && slot == 0 && s.devCount() > 0 &&
			len(s.bidir) == 0 && !whole && !spanAll && s.recPointsOn() {
			n = m
		}
		// A restored prompt's rows run in the chunks the whole prompt's run
		// gave them: cut where those end, each in the form of the chunk it
		// was (form), so a restore answers as that run did.
		form := n
		if slot == 0 && !keyless && s.restoredTail() {
			at := at()
			n = min(n, width-at%width)
			form = min(width, s.kvPrompt-at/width*width)
		}
		// A block an earlier chunk moved (relocateFor) can widen the
		// device's chunk past what the prompt was sized for -- a second card
		// makes it a pipeline (chunkOn) -- and so can a run.
		if n > chunkRows {
			chunkRows = n
			sizeFor(n)
		}
		chunkBidir := bidir || s.bidirIn(at(), n)
		lastBase = base
		p0 := at()
		if !keyless {
			s.relocateFor(p0 + n)
		}
		chunkStart := time.Now()

		// A closure, as forward.go's fill is: a device call may write part of
		// the residual before it fails, so a restart begins from the
		// embeddings again.
		refill := func() error {
			// On the card when the block run starts there and the device
			// gathers the step's input rows (nn.Head.GatherRow), or its tier
			// gathers the tied embedding: far faster than the host (EmbedRows).
			// Its input rows are the front end's, a position table's included.
			// A model of per-layer embeddings gathers on the card only with
			// every block there: a CPU block reads the per-layer inputs the
			// CPU's input rows write.
			if len(src.given) == 0 && s.head != nil && s.devAt(from) && (!s.inputsSide() || s.allOnDevice() && !s.givenSide()) &&
				(s.head.GatherRow || s.c.TiedEmbd && !s.inputsSide() && m.PosEmbd.E == nil) {
				// The card reads the per-layer inputs it writes back into the
				// chunk's own, handed before it runs.
				if s.inputsSide() {
					s.growBPLE(n)
					s.layerInputs(s.bple[:n*c.SideWidth()])
				}
				dst := s.bx[:n*c.ResidW()]
				if s.ldEmbed != nil && s.ldEmbed.EmbedRows(rowIDs[base:base+n], p0, dst) {
					// A token chunk's tap rows are zeros.
					s.tokenSide(n)
					return nil
				}
			}
			// The chunk's rows through the composed input rows, from this
			// goroutine: a token's row, its scale, its position row and its
			// per-layer inputs; a given row and its own.
			var bple []float32
			if s.inputsSide() {
				s.growBPLE(n)
				bple = s.bple[:n*c.SideWidth()]
			}
			at := s.inScr.positions(n)
			for i := range at {
				at[i] = p0 + i
			}
			if err := s.fillRows(src, base, n, s.bx[:n*c.ResidW()], bple, at, s.plane(n)); err != nil {
				return err
			}
			s.layDraft(s.bx[:n*c.ResidW()], n, base)
			// The given side rows over the input rows' zeros.
			if s.givenSide() {
				s.growBPLE(n)
				s.fillGivenSide(src, base, n, s.bple[:n*c.SideWidth()])
			}
			return nil
		}
		if err := refill(); err != nil {
			return nil, err
		}

		// The chunk's rotary tables are made for a device that reads them
		// (openPrompt); a device that makes its own is handed none.
		s.rowsFresh = false
		// The chunk's rows' tokens, -1 for a supplied embedding's, for a block
		// that reads them (graph.OpToken).
		s.chunkTok = grow32i(s.chunkTok, n)
		for i := range n {
			s.chunkTok[i] = -1
			if rowIDs != nil {
				s.chunkTok[i] = rowIDs[base+i]
			}
		}
		// Device blocks go as runs, not a prefix (see forward.go), each run as
		// one batch so the weights are read once for n tokens.
		// A placement run on one device is one call, whichever device: the
		// chunk's n rows go to it and come back once.
		for li := from; li < to; li++ {
			r := s.routeAt(li)
			hi := li + 1
			// A route over the blocks an input's rows cross ends where a tap keeps the rows a
			// block leaves.
			for hi < to && s.routeAt(hi) == r && !s.tapsAfter(hi-1) {
				hi++
			}
			hi = s.runEnd(li, hi)
			// The last chunk carries the head when the device runs every
			// block, so the projection runs on the last row inside the same
			// submission. A device that cannot refuses before submitting and
			// the tail call below runs instead.
			// A batch row's history on the device lives at its own slots,
			// which the per-sequence call cannot address: the run goes as
			// rows of this one sequence, a causal prefill (nn.RowsDevice),
			// which a linear block steps in position order through the
			// slot's one state.
			var fh *nn.Head
			// A tap reads every chunk's residual, which a folded head keeps
			// on the device.
			if li == s.lo && hi == s.hi && !keyless && base+n == total && s.emb == nil && s.head != nil && !s.noHeadFold && s.rowTap == nil &&
				!s.wantsResidual() && r.run == nn.LayerRunner(s.ld) && !s.cutAt(hi-1) {
				fh = s.head
				// A speculation step folds the head only over the rows it
				// wants; otherwise the host projects them after the loop.
				if s.rows != nil && !s.rows.foldHead(fh, base, n, &fold) {
					fh = nil
				}
			}
			// A chunk of a few rows over the whole model is one ragged step
			// of them (tailrows.go): decode's matvec over the live rows,
			// where the chunk would run its batched kernels at the device's
			// grain. The head is the tail call after the loop. A decline is
			// the prompt's error (refusal); a fault falls through to the
			// chunk, whose call takes the fault's path.
			if !s.opt.noTailRows && form >= 2 && form <= tailRowsMax && li == s.lo && hi == s.hi && !keyless && !chunkBidir && s.rows == nil && r.run == nn.LayerRunner(s.ld) &&
				!s.recurrent() && s.rowsRefusal() == nil {
				pos := s.tailPos[:0]
				for j := 0; j < n; j++ {
					pos = append(pos, p0+j)
				}
				s.tailPos = pos
				// One sequence: slot is the position (nn.RowsDevice).
				s.layerInputs(s.bple[:n*c.SideWidth()])
				if s.rowsOn(r, li, hi, pos, pos, s.bx[:n*c.ResidW()], s.batchTables(n), false, nil, 0) == nil {
					s.tailRowChunks++
					li = hi - 1
					continue
				}
				if err := s.refusal(li); err != nil {
					return nil, err
				}
				// The step may have written part of the residual.
				if err := refill(); err != nil {
					return nil, err
				}
			}
			if err := s.openPrompt(r, slot, base, p0, n, chunkRows, bidir); err != nil {
				return nil, err
			}
			if err := s.crossRun(s.Session, s.routeOf(li), li, hi, slot*s.maxSeq, p0, p0+n); err != nil {
				return nil, err
			}
			s.cutFor(r, hi-1, n)
			formed := form != n && r.form != nil
			if formed {
				r.form.SetForm(form)
			}
			ran := s.callTellOn(r, li, p0, n)
			if ran {
				if k := s.rowChunk(r, n); k > 0 {
					ran = s.layersPhased(r, li, hi, n, k)
				} else {
					ran = r.run.Layers(li, hi, p0, n, s.bx[:n*c.ResidW()], s.batchTables(n), fh)
				}
			}
			if formed {
				r.form.SetForm(0)
			}
			if ran {
				headDone = fh != nil
				li = hi - 1
				if s.cutAt(li) {
					if err := s.openPrompt(&s.routes[routeLanes], slot, base, p0, n, chunkRows, bidir); err != nil {
						return nil, err
					}
					if err := s.cutRest(li, p0, n, s.bx[:n*c.ResidW()], s.batchTables(n)); err != nil {
						return nil, err
					}
				}
				s.keepTaps(li, n)
				continue
			}
			if err := s.runRefusal(r, li); err != nil {
				return nil, err
			}
			// A fault: a hybrid's speculation step is rolled back as one
			// pass, so its fault is the step's error; any other chunk's
			// demotes and restarts on the CPU device.
			if s.rows != nil && s.recurrent() {
				why := "no reason given"
				if e, ok := s.ld.(nn.ErrReporter); ok && e.Err() != "" {
					why = e.Err()
				}
				return nil, fmt.Errorf("model: the device refused a %d-row speculation step on blocks [%d,%d): %s",
					n, li, hi, why)
			}
			if !s.fallsBack() {
				return nil, errDevice{li, s.devWhy()}
			}
			// A hybrid cannot restart: re-running the linear blocks before li
			// would apply their gated delta rule twice. See errRecurRetry.
			if s.recurrent() {
				return nil, errRecurRetry{li, s.devWhy()}
			}
			if !s.demoteAll() {
				return nil, errDevice{li, s.devWhy()}
			}
			if err := refill(); err != nil {
				return nil, err
			}
			li = from - 1
			continue
		}
		if keyless {
			s.passOut(base, n)
			ran += n
			base += n
			continue
		}
		if s.emb != nil {
			if err := s.emb.collect(s, base, n); err != nil {
				return nil, err
			}
		}
		if s.rowTap != nil {
			s.rowTap(p0, s.bx[:n*c.ResidW()])
		}
		s.recChunkPoint(slot, p0+n)
		s.advance(slot, n)
		// The last chunk's last row is the only one the caller can use, so it
		// becomes the decode path's one-row residual, every stream of it, and
		// the session continues from there.
		//
		// It is written for a batch row too: nothing decodes from it there, but
		// the output projection below reads it.
		for k := range c.Streams() {
			copy(c.Stream(s.resid(), k, 1, 0), c.Stream(s.bx, k, n, n-1))
		}
		ps.after(n, time.Since(chunkStart).Seconds(), at())
		s.promptRows += n
		base += n
	}

	if s.rows != nil {
		return nil, s.finishRows(headDone, lastBase, total)
	}
	// Only the final token needs logits; the earlier positions exist to fill
	// the KV cache. The head runs on the device where the device holds it, as
	// forward.go's partial-seam tail does (an empty block range with a head).
	// An embedding run stops at the residual.
	if s.emb != nil || keyless {
		return nil, s.kvCheck()
	}
	if headDone {
		if err := s.kvCheck(); err != nil {
			return nil, err
		}
		return s.logits, nil
	}
	if s.head != nil && s.devCount() > 0 {
		if s.ld.Layers(s.gpuLayers, s.gpuLayers, at()-1, 1, s.resid(), s.cs, s.head) {
			// A page the store could not return fails the request. See kvCache.faultIn.
			if err := s.kvCheck(); err != nil {
				return nil, err
			}
			return s.logits, nil
		}
		if err := s.refusal(s.gpuLayers); err != nil {
			return nil, err
		}
		if !s.fallsBack() {
			return nil, errDevice{s.gpuLayers, s.devWhy()}
		}
	}
	why := nn.DeclineServes
	if len(s.PickIDs) > 0 {
		why = s.pickLabels(s.x)
	} else {
		why = s.headRow(s.resid(), s.logits, nil)
	}
	if why != nn.DeclineServes {
		return nil, s.cpuHeadRefused(why)
	}
	// A page the store could not return fails the request. See kvCache.faultIn.
	if err := s.kvCheck(); err != nil {
		return nil, err
	}
	return s.logits, nil
}

// chunkOn is how many prompt rows route r's device takes in one chunk: its
// own limit (nn.ChunkLimiter), a pipeline's chunks where every block crosses
// its cards, else a device's chunk.
func (s *Instance) chunkOn(r int) int {
	if l := s.chunks[r]; l != nil && l.ChunkRows() > 0 {
		return l.ChunkRows()
	}
	if p, ok := s.places[r].(nn.Pipeliner); ok && s.allOnDevice() {
		if d := p.PipelineDepth(); d > 1 {
			return nn.MaxDevicePrefillChunk * pipelinePieces(d)
		}
	}
	return nn.MaxDevicePrefillChunk
}

// pipelinePieces is how many device chunks a pipelined prompt chunk holds
// over d cards. A chunk takes (pieces + d - 1) piece-times, d - 1 of them
// the pipeline filling and draining, so 8(d-1) pieces keep that to an
// eighth of it.
func pipelinePieces(d int) int { return 8 * (d - 1) }

// growRows sizes the rows a chunk of chunk rows reads: its residual rows and
// rotary tables, from the model's spare prompt buffers where they are big
// enough.
func (s *Instance) growRows(chunk int) {
	// Every buffer the rows read, the second rotary's table too: a set
	// whose residual rows suffice may hold a shorter table, or none. Each
	// is as wide as the widest geometry's, so a pass over an input's rows
	// and the text after it share them.
	w := s.residMax
	if len(s.bx) >= chunk*w && s.holdsTables(s.bcs, chunk) {
		return
	}
	b := s.takeSpare()
	if b != nil && len(b.bx) >= chunk*w && s.holdsTables(b.bcs, chunk) {
		s.bx, s.bcs = b.bx, b.bcs
		return
	}
	s.bx = make([]float32, chunk*w)
	for i, w := range s.tabMax {
		s.bcs[i] = nil
		if w > 0 {
			s.bcs[i] = make([]float32, chunk*w)
		}
	}
}

// holdsTables says t holds chunk rows of each of the instance's rotary
// tables.
func (s *Instance) holdsTables(t nn.RopeTables, chunk int) bool {
	for i, w := range s.tabMax {
		if len(t[i]) < chunk*w {
			return false
		}
	}
	return true
}

// promptBuf is a session's prompt buffers -- a chunk's residual rows and its
// rotary tables -- kept by the model when the instance closes. A request is a
// fresh instance, and allocating these per request cost a 512-row prompt about
// a fifth of its time (a fresh 4 MiB heap span faults in page by page;
// gpu-kernels.md, "The prompt lost 22%").
//
// One spare serves serial requests; concurrent instances on one model would
// need a free list.
type promptBuf struct {
	bx  []float32
	bcs nn.RopeTables
}

// takeSpare is the model's spare prompt buffers, or nil, emptying the slot.
func (s *Instance) takeSpare() *promptBuf {
	s.eng.host.mu.Lock()
	defer s.eng.host.mu.Unlock()
	b := s.eng.host.spare
	s.eng.host.spare = nil
	return b
}

// keepSpare gives a closing session's prompt buffers to its spares, keeping the
// larger of them and any it already holds.
func (s *Instance) keepSpare() {
	if s.bx == nil {
		return
	}
	s.eng.host.mu.Lock()
	defer s.eng.host.mu.Unlock()
	if s.eng.host.spare == nil || len(s.eng.host.spare.bx) < len(s.bx) {
		s.eng.host.spare = &promptBuf{s.bx, s.bcs}
	}
	s.bx, s.bcs = nil, nn.RopeTables{}
}

// allOnDevice reports whether every block of this instance runs on a device.
func (s *Instance) allOnDevice() bool {
	for li := s.lo; li < s.hi; li++ {
		if !s.devAt(li) {
			return false
		}
	}
	return true
}

type errEmptyPrompt struct{}

func (errEmptyPrompt) Error() string { return "model: Prefill called with no tokens" }

// forwardRowsFor is the longest prompt run through the decode path: the
// caller's WithPrefillForwardRows, else one.
func (s *Instance) forwardRowsFor() int {
	if s.opt.forwardRowsSet {
		return s.opt.forwardRows
	}
	return 1
}
