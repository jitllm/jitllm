package engine

import (
	"fmt"
	"slices"
	"unsafe"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// runState is an instance's run of one of its model's segments: the call
// its blocks run in -- its frame and a session of the call's own, which
// holds one input's rows at a time and no history past the call -- and the
// entry's forms (one a sample format) and the head's, all composed when the
// instance is made. The instance runs the call (enterCall): it places,
// pages and accounts the run's blocks as it does its own.
type runState struct {
	// parts is the entry, the head and the taps on the device that runs
	// them (nn.SpanParts), placed by the instance the run is of with the
	// rest of its parts (Instance.placeParts); nil until they are.
	parts nn.SpanParts
	// cols says the square squareRequest wrote runs in column bands, its
	// windows outrunning its taps, and colsPl, colsSq and colsPic are its
	// picture, square and class's picture op (columnEntry).
	cols    bool
	colsPl  model.PictureLayout
	colsSq  model.Square
	colsPic graph.Attrs
	// frame and sess are the call's, and prevFrame and prevSess the
	// instance's own while the call runs (enterCall).
	frame     *callFrame
	sess      *Session
	prevFrame *callFrame
	prevSess  *Session
	prevView  nn.BlockPlacer
	// tok and given are the picture's rows as a prompt's source (prefillSrc).
	tok   []int32
	given [1]givenRun
	// squares evaluates the picture being encoded's squares from the
	// tower's geometry, its scratch kept from one picture to the next.
	squares model.PictureSquares
	// tapRows is the rows each tap's block leaves (tapBuf their buffers,
	// grown with the square) and mode's taps the card's run keeping them
	// (embedMode.taps).
	tapRows  [][]float32
	tapBuf   [][]float32
	modeTaps []embedTap
	// rows is a square's patch rows at the tower's width, as the entry
	// writes them, and blk as the last block leaves them; seq and pos the
	// rows' sequence and positions -- row i at position i, the patch gather
	// and the rotary reading its cell in the grid's nested order -- posTab
	// the step's live rows and positions as the entry reads them, mode the
	// blocks' run on a card (embedMode.rows). Each is as long as the square
	// being encoded, over buffers grown to the largest one yet (size).
	rows, blk  []float32
	seq, pos   []int
	posTab     []uint32
	mode       embedMode
	req        []uint32
	bufE, bufB []float32
	bufS, bufP []int
	bufT       []uint32
	// wins is a square's windows as runs of its rows, rowWins each row's
	// own (a card's row windows).
	wins, rowWins []nn.KeyRun
	// run is the segment the run is of, base its first block.
	run  *model.Run
	base int
	// in is the input being encoded, decoded (model.InputSource.Decode);
	// out is a head's rows where it writes more than the input's (a
	// chain's), encodes counts the inputs encoded.
	in      model.InputScratch
	out     []float32
	encodes int
	// tapsW and tapsH are the source size, tapsOw and tapsOh the size it
	// resizes to, the request's taps are for.
	tapsW, tapsH   int
	tapsOw, tapsOh int
	// tapsVideo says the taps in the request are a video class's, whose
	// count is not a picture class's.
	tapsVideo bool
	// pics is a prompt's inputs' rows, one buffer an input, deeps their
	// taps' rows, used how many of them the prompt being encoded has taken
	// (encodeSpans).
	pics, deeps [][]float32
	used        int
	// chain is a chained tower's blocks' own layers, each bound at its page
	// by lease (chainRun); act the two buffers the blocks write their rows
	// in by turns, kept the rows the head reads beside the last block's,
	// and headIn the head's inputs.
	chain []model.Layer
	lease blockLease
	// chainOn is the device each chained block runs on where it is not the
	// CPU device, chainParts its part there (nn.RowsPart), both nil for a
	// block on the CPU device.
	chainOn    []nn.RowsRunner
	chainParts []*nn.RowsPart
	act        [2][]float32
	kept       [][]float32
	headIn     [][]float32
	// keepAt is the buffer of kept that holds chained block i's rows for a
	// later block or the head to read, -1 for a block nothing reads again:
	// a skip's rows, which live for the whole forward and not one block.
	keepAt []int
	// bounds is the chain's grouping bounds -- element g the first fine row
	// of group g, the last the live fine rows, so a group past the live
	// ones is empty -- as the grouping's pools and spreads read it
	// (jlm.ChainBounds), boundsW the same words, and chainIn a block's
	// values, rebuilt a block at a time over buffers the run holds.
	bounds  []float32
	boundsW []uint32
	chainIn [][]float32
	// blockReq is the request words a chained block on a card reads: those
	// before the picture op's taps, which only the entry reads, or a
	// diffusion step's row slots.
	blockReq int
	// steps is the run of a segment whose input is a request's rows (a
	// denoiser's step loop), nil on any other.
	steps *motionRun
	// stageOut is the picture's bytes after each whole-picture resize
	// (model.RunGraphs.Stages), a word a pixel, the stages taking turns:
	// each reads the last one's.
	stageOut [2][]float32
	// passes are a picture's passes of libvips' resize
	// (model.RunGraphs.Vips), vipsTile a strip's bytes as its entry writes
	// them, and vipsOut each pass's picture, the passes taking turns.
	passes   []composer.VipsPass
	vipsTile []float32
	vipsOut  [2][]uint32

	// partsOn is the device the head and taps run on where it is not the
	// CPU device, cardParts their parts there -- the head's first, then each
	// tap's -- nil for one the device declined (placeRunParts); partIn is a
	// call's input rows.
	partsOn   nn.RowsRunner
	cardParts []*nn.RowsPart
	partIn    [][]float32
}

// runAt is run i's state, nil where it has none.
func (s *Instance) runAt(i int) *runState {
	if i < len(s.encoders) {
		return s.encoders[i].run
	}
	return nil
}

// encoderRun is an instance's run of one of its model's segments: nil, with
// err why, for one that did not compose.
type encoderRun struct {
	run *runState
	err error
}

// newRun is the instance's run of segment i, on the call newRunFrame made:
// a run of its blocks, and where its statement says a request may ask for
// steps, their step loop.
//
// What a request may ask is the statement's (jlm.Statement.Asks), so a run that
// takes steps says so itself. Asking what it READS instead would make the
// step loop the property of one kind of input.
func (in *Instance) newRun(i int, tr *runState) error {
	run := &in.m.Runs[i]
	if err := in.newRunState(i, tr); err != nil || run.Stated == nil || run.Stated.Asks == nil {
		return err
	}
	var err error
	tr.steps, err = in.newMotionRun(tr)
	return err
}

// newRunFrame is run i's call: its frame and its session, its history
// laid out over the run's blocks for the call's rows and held by the
// instance's CPU device. It composes nothing.
func (in *Instance) newRunFrame(i int) (*runState, error) {
	run := &in.m.Runs[i]
	if run.Graphs == nil {
		return nil, fmt.Errorf("model: the run of %d blocks at %d states nothing to run it: convert the model again", run.Blocks, run.First)
	}
	v := runView(in.m, i)
	tr := &runState{run: run, base: run.Base,
		frame: &callFrame{c: v.c, lo: v.lo, hi: v.hi, maxSeq: v.maxSeq, reqSeq: run.Graphs.Rows, run: run},
		sess:  &Session{model: in.m}}
	in.enterCall(tr)
	defer in.leaveCall(tr)
	if err := in.initFrame(); err != nil {
		return nil, err
	}
	in.Session.on = in
	in.layoutHistory(in.kvFmt, false)
	return tr, nil
}

// enterCall makes tr's call the one the instance runs: its frame and its
// session in place of the instance's, kept to come back to (leaveCall). It
// allocates nothing.
func (in *Instance) enterCall(tr *runState) {
	tr.prevFrame, tr.prevSess, tr.prevView = in.callFrame, in.Session, in.places[routeView]
	in.callFrame, in.Session = tr.frame, tr.sess
	if tr.sess.ld != nil {
		in.setPlace(routeView, tr.sess.ld)
	}
}

// endCall is leaveCall at a call's every exit, but for the gate's
// violation (callKept).
func (in *Instance) endCall(tr *runState) {
	if !in.callKept {
		in.leaveCall(tr)
	}
}

// leaveCall gives the instance its own frame, session and view back.
func (in *Instance) leaveCall(tr *runState) {
	if in.places[routeView] != tr.prevView {
		in.setPlace(routeView, tr.prevView)
	}
	in.callFrame, in.Session = tr.prevFrame, tr.prevSess
	tr.prevFrame, tr.prevSess, tr.prevView = nil, nil, nil
}

// newRunState fills run i's state past its call: the entry's request and
// scratch, the parts the instance placed, a chain's blocks, and that every
// block of the run runs its rows as one call on the CPU device.
func (in *Instance) newRunState(i int, tr *runState) error {
	run := tr.run
	tg := run.Graphs
	// A video class's entry is class len(tg.Classes)+i of the parts', a
	// picture stage's past them, and libvips' passes past the stages'.
	classes := append(append(tg.Classes[:len(tg.Classes):len(tg.Classes)], tg.Videos...), tg.Stages...)
	if tg.Vips != nil {
		classes = append(classes, *tg.Vips)
	}
	words, stage := 0, 0
	for _, cl := range classes {
		words = max(words, composer.PicEntries(cl.Pic)*composer.PILEntryWords(cl.Pic.Taps))
	}
	for _, cl := range tg.Stages {
		stage = max(stage, cl.Rows*model.StageWidth)
	}
	tr.req, tr.blockReq = make([]uint32, composer.RequestPicTaps+words), composer.RequestPicTaps
	if stage > 0 {
		tr.stageOut = [2][]float32{make([]float32, stage), make([]float32, stage)}
	}
	if tg.Vips != nil {
		tr.vipsTile = make([]float32, tg.Vips.Rows*model.StageWidth)
	}
	if i < len(in.spanParts) {
		if err := in.spanErr[i]; err != nil {
			return fmt.Errorf("model: %w", err)
		}
		tr.parts = in.spanParts[i]
	}
	if tg.Chain {
		if err := tr.chainSetup(in.m, in, tg); err != nil {
			return err
		}
	}
	tr.tapRows, tr.tapBuf = make([][]float32, len(tg.Taps)), make([][]float32, len(tg.Taps))
	// A block an unlisted CPU left for after the offers is prepared there
	// only if no device takes it (prepLeft).
	for li := tr.frame.lo; li < tr.frame.hi; li++ {
		if li < len(in.unprepped) && in.unprepped[li] {
			continue
		}
		if why := in.places[routeLanes].(nn.BlockRows).RowsServed(li); why != nn.DeclineServes {
			return fmt.Errorf("model: the run's block %d does not run on the CPU: %v", li-tr.base, why)
		}
	}
	return nil
}

// spanPlans is the parts plan of each of the model's runs, in its order:
// what the instance's PlaceParts composes them from beside its other parts.
func (s *Instance) spanPlans() []nn.SpanPlan {
	out := make([]nn.SpanPlan, len(s.m.Runs))
	for i := range s.m.Runs {
		tg := s.m.Runs[i].Graphs
		if tg == nil {
			continue
		}
		n, hn := tg.Rows, tg.Rows
		p := &out[i]
		if tg.Chain {
			hn = tg.Head.Values[tg.Head.In[0]].Rows
			for _, g := range tg.Blocks {
				p.Chain = append(p.Chain, s.partPlan(g, g.Values[g.In[0]].Rows, s.m.RunFormats(g)))
			}
		}
		p.Head = s.partPlan(tg.Head, hn, nil)
		// The classes in newRunState's order: the parts' class indices.
		classes := append(append(tg.Classes[:len(tg.Classes):len(tg.Classes)], tg.Videos...), tg.Stages...)
		if tg.Vips != nil {
			classes = append(classes, *tg.Vips)
		}
		for _, cl := range classes {
			e := map[uint8]nn.PartPlan{}
			for px, g := range cl.Entry {
				e[px] = s.partPlan(g, cl.Rows, nil)
			}
			p.Entry = append(p.Entry, e)
			var band map[uint8]nn.PartPlan
			for px, g := range cl.Band {
				if band == nil {
					band = map[uint8]nn.PartPlan{}
				}
				band[px] = s.partPlan(g, cl.Rows, nil)
			}
			p.Band, p.Scratch = append(p.Band, band), append(p.Scratch, bandScratch(cl.Pic, cl.Rows, band != nil))
		}
		p.Dense = &s.dense.RunsDense
		// The run's call's input rows and rotary tables, planned in its
		// frame.
		if tr := s.runAt(i); tr != nil && tr.frame.hi > tr.frame.lo {
			s.enterCall(tr)
			p.Call = s.partsPlan()
			s.leaveCall(tr)
		}
		for j, g := range tg.Taps {
			p.Taps = append(p.Taps, s.partPlan(g, n, s.m.RunTapFormats(int32(tg.TapBlocks[j]), g)))
			p.TapsW = append(p.TapsW, &s.dense.TapTensors[j])
		}
	}
	return out
}

// bandScratch is the words a picture class of resize a and rows rows runs
// its bands in (nn.BandScratch), none where its resize runs whole.
func bandScratch(a graph.Attrs, rows int, banded bool) nn.BandScratch {
	if !banded {
		return nn.BandScratch{}
	}
	return nn.BandScratch{Acc: a.Area() * 3, HAcc: composer.PicHCap(model.ColumnPic(a)) * 3, BandOut: rows * 3}
}

// squareRequest writes square sq's words of a picture of squares squares
// into the request, its picture op's attributes a: its grid's width, the
// size the op resizes to, and where Pillow's filters resize it the taps of
// the square's window of the resize -- one picture size's whole-picture taps
// kept from one picture to the next.
func (tr *runState) squareRequest(pl model.PictureLayout, sq model.Square, a graph.Attrs, squares int) {
	tr.req[composer.RequestGrid], tr.req[composer.RequestGridH] = uint32(sq.Gw), uint32(sq.Gh)
	tr.req[composer.RequestMark], tr.req[composer.RequestTrail] = uint32(sq.Mark), uint32(sq.Trail)
	tr.req[composer.RequestMarkN], tr.req[composer.RequestTrailN] = uint32(sq.MarkN), uint32(sq.TrailN)
	tr.req[composer.RequestPicOW], tr.req[composer.RequestPicOH] = uint32(sq.Pw), uint32(sq.Ph)
	tr.req[composer.RequestPicCW], tr.req[composer.RequestPicCH] = uint32(sq.Cw), uint32(sq.Ch)
	tr.req[composer.RequestPicCX], tr.req[composer.RequestPicCY] = uint32(sq.Cx), uint32(sq.Cy)
	tr.req[composer.RequestPicBandRows] = uint32(composer.PicBandRows(a, sq.Pw))
	// A window wider than the taps on either axis runs in column bands, its
	// entries written band by band (entry).
	tr.cols = a.Chain == graph.ChainPIL &&
		(composer.PILTapCount(a.Filter, pl.W, sq.Ow) > a.Taps || composer.PILTapCount(a.Filter, pl.H, sq.Oh) > a.Taps)
	if tr.cols {
		tr.colsPl, tr.colsSq, tr.colsPic, tr.tapsW = pl, sq, a, 0
		tr.req[composer.RequestPicBandRows] = uint32(min(composer.PicBandRows(model.ColumnPic(a), sq.Pw), a.Taps))
		return
	}
	if a.Chain != graph.ChainPIL || squares == 1 && pl.W == tr.tapsW && pl.H == tr.tapsH && sq.Ow == tr.tapsOw && sq.Oh == tr.tapsOh {
		return
	}
	composer.PILTapsAt(a.Filter, a.PicTorch, pl.W, sq.Ow, sq.X0, sq.Pw, a.Taps, tr.req[composer.RequestPicTaps:])
	composer.PILTapsAt(a.Filter, a.PicTorch, pl.H, sq.Oh, sq.Y0, sq.Ph, a.Taps, tr.req[composer.RequestPicTaps+sq.Pw*composer.PILEntryWords(a.Taps):])
	tr.tapsW, tr.tapsH, tr.tapsOw, tr.tapsOh = pl.W, pl.H, sq.Ow, sq.Oh
	if squares > 1 {
		tr.tapsW = 0
	}
}

// size is the run's buffers over n rows of width e, row i at position i:
// grown, their positions written, where the square is the largest yet.
func (tr *runState) size(n, e int) {
	if len(tr.bufS) < n {
		tr.bufE, tr.bufB = make([]float32, n*e), make([]float32, n*e)
		tr.bufS, tr.bufP, tr.bufT = make([]int, n), make([]int, n), make([]uint32, 1+n)
		for i := range n {
			tr.bufP[i], tr.bufT[1+i] = i, uint32(i)
		}
		for j := range tr.tapBuf {
			tr.tapBuf[j] = make([]float32, n*e)
		}
	}
	for j := range tr.tapRows {
		tr.tapRows[j] = tr.tapBuf[j][:n*e]
	}
	tr.rows, tr.blk = tr.bufE[:n*e], tr.bufB[:n*e]
	tr.seq, tr.pos, tr.posTab = tr.bufS[:n], tr.bufP[:n], tr.bufT[:1+n]
	tr.posTab[0] = uint32(n)
}

// windows is a gw x gh patch grid's windows as runs of its rows in their
// nested order (towerTiles): the lead rows one run, then window by window;
// nil for a tower whose blocks attend the whole picture.
func (tr *runState) windows(tg *model.RunGraphs, gw, gh int) []nn.KeyRun {
	if tg.Window < 1 {
		return nil
	}
	m, w := tg.Merge, tg.Window
	gw2, gh2 := gw/m, gh/m
	tr.wins = tr.wins[:0]
	at := tg.Lead
	if at > 0 {
		tr.wins = append(tr.wins, nn.KeyRun{Lo: 0, Hi: at})
	}
	for top := 0; top < gh2; top += w {
		for left := 0; left < gw2; left += w {
			n := min(w, gh2-top) * min(w, gw2-left) * m * m
			tr.wins = append(tr.wins, nn.KeyRun{Lo: at, Hi: at + n})
			at += n
		}
	}
	return tr.wins
}

// close lets the run's chained parts and its call's history go.
func (tr *runState) close() {
	if tr != nil {
		tr.releaseChain()
		tr.releaseParts()
		tr.sess.closeCall()
	}
}

// Encode writes the rows input in puts in the prompt into dst, and its
// taps' rows ([taps][rows][width], Qwen3-VL's deepstack) into deep: the
// input through its segment's entry, its blocks over its rows as one run
// attending both ways, and its head, each on the device its placement put
// it on.
func (s *Instance) Encode(in model.Input, dst, deep []float32) error {
	if err := s.ready(in.Seg); err != nil {
		return err
	}
	defer s.fr.Enter()()
	return s.encode(&in, dst, deep)
}

// ready is why the instance cannot run segment i, nil when it can.
func (s *Instance) ready(i int) error {
	switch {
	case i < 0 || i >= len(s.encoders):
		return fmt.Errorf("model: the model has no run %d", i)
	case s.encoders[i].run != nil && s.encoders[i].run.parts == nil && i < len(s.spanErr) && s.spanErr[i] != nil:
		return fmt.Errorf("model: the run reading %v did not compose: %w", s.m.Runs[i].Decodes(), s.spanErr[i])
	case s.encoders[i].run != nil && s.encoders[i].run.parts == nil:
		return fmt.Errorf("model: the run reading %v has no parts placed", s.m.Runs[i].Decodes())
	case s.encoders[i].run != nil:
		return nil
	case s.encoders[i].err != nil:
		return fmt.Errorf("model: the run reading %v did not compose: %w", s.m.Runs[i].Decodes(), s.encoders[i].err)
	}
	return fmt.Errorf("model: the run reading %v has no instance", s.m.Runs[i].Decodes())
}

// inputKind is the kind of input span sp is, as its segment's statement
// reads it. A span with no input carries rows the caller encoded itself,
// which it encoded from a picture, so it counts as one.
func (s *Instance) inputDecoded(sp *model.Span) jlm.Reads {
	if sp.Input == nil {
		return jlm.ReadsPixels
	}
	return s.m.Runs[sp.Input.Seg].Decodes()
}

// readyFor is the index of the segment reading inputs of kind k and why the
// instance cannot run it, nil when it can.
func (s *Instance) readyFor(k jlm.Reads) (int, error) {
	i := s.m.RunOf(k)
	if i < 0 {
		return i, fmt.Errorf("model: no run of the model reads %v", k)
	}
	return i, s.ready(i)
}

// encode is Encode under the pager the caller holds. The sequencing is picked
// by what the INPUT states it carries, here alone.
func (s *Instance) encode(in *model.Input, dst, deep []float32) error {
	tr := s.encoders[in.Seg].run
	s.enterCall(tr)
	defer s.endCall(tr)
	st := tr.run.Stated
	if st == nil {
		return fmt.Errorf("model: the run of %d blocks at %d states nothing to run it: "+
			"convert the model again", tr.run.Blocks, tr.run.First)
	}
	// The framing the statement states for its input, which a run stating
	// none leaves zero and a source that does not read samples ignores.
	tr.in.Rate, tr.in.MaxSamples = int(st.Rate), int(st.MostSamples)
	if err := in.Src.Decode(&tr.in); err != nil {
		return err
	}
	// How the input becomes ROWS is what the statement describes, and that is
	// what this chooses on: a geometry makes a grid of them, known before a
	// block runs, and without one they are the rows the input brought, framed
	// as the statement frames them. Neither is a kind of input: a reader that
	// asked what the run reads would have to know every kind there is, and a
	// kind it did not know would run nothing.
	//
	// A chain is NOT the other arm of this. It says how the blocks run once
	// the rows exist, and the two are independent: Gemma 3n's statement gives
	// a geometry AND chains its blocks, and takes the first arm, whose own
	// chainRun runs them. Reading them as alternatives left that to the order
	// of the cases.
	switch {
	case st.Geometry != nil:
		tr.encodes++
		// An input of two sources is a pair of frames and encodes as one;
		// anything else encodes on its own.
		if sh := in.Src.Shape(); sh.Sources == 2 {
			return s.encodePair(tr, tr.run.Graphs.VideoSquare(sh.W, sh.H), dst, deep)
		}
		return s.encodePicture(tr, in.Src.Shape().Last, dst, deep)
	case len(st.Chain) != 0:
		return s.encodeChained(tr, dst)
	}
	return fmt.Errorf("model: the run of %d blocks at %d states neither a grid nor a chain "+
		"over the rows its input brings", tr.run.Blocks, tr.run.First)
}

// encodePicture is a decoded picture's rows into dst, the head's, and deep,
// its taps' ([taps][rows][width]); whole, a video's frame read whole, its
// last square alone (model.InputShape.Last).
func (s *Instance) encodePicture(tr *runState, whole bool, dst, deep []float32) error {
	words, pl := tr.in.Words, tr.in.Layout
	tg := tr.run.Graphs
	pl.Request(tr.req)
	if tr.tapsVideo {
		tr.tapsW, tr.tapsVideo = 0, false
	}
	D := tr.run.Dims().Out
	ps := &tr.squares
	var sq model.Square
	var squares, want int
	var err error
	if whole {
		if _, err := ps.FrameOf(tg, pl.W, pl.H); err != nil {
			return err
		}
		if sq, err = ps.Last(); err != nil {
			return err
		}
		want, squares = tg.SquareOut(sq), 1
		if words, pl, err = tr.stages(tg, ps, words, pl); err != nil {
			return err
		}
	} else {
		if squares, err = ps.Of(tg, pl.W, pl.H); err != nil {
			return err
		}
		if want, err = ps.Rows(); err != nil {
			return err
		}
		if sq, err = ps.At(0); err != nil {
			return err
		}
		if words, pl, err = tr.stages(tg, ps, words, pl); err != nil {
			return err
		}
	}
	if len(dst) != want*D || len(deep) != len(tg.Taps)*want*D {
		return fmt.Errorf("model: %d values and %d for its taps' for a picture's %d rows of %d", len(dst), len(deep), want, D)
	}
	if err := squareFits(sq, tg.Classes[sq.Class].Pic); err != nil {
		return err
	}
	src, spl := words, pl
	if words, pl, err = tr.resized(tg, src, spl, sq); err != nil {
		return err
	}
	if tg.Chain {
		tr.squareRequest(pl, sq, tg.Classes[sq.Class].Pic, squares)
		if err := tr.chainRun(tg, words, pl.Px, dst, tg.Classes[0].Rows, tg.Classes[0].Rows); err != nil {
			return fmt.Errorf("model: %w", err)
		}
		return nil
	}
	at := 0
	for i := range squares {
		if i > 0 {
			last := sq
			if sq, err = ps.At(i); err != nil {
				return err
			}
			if err := squareFits(sq, tg.Classes[sq.Class].Pic); err != nil {
				return err
			}
			if tg.Vips != nil && (sq.Ow != last.Ow || sq.Oh != last.Oh) {
				if words, pl, err = tr.resized(tg, src, spl, sq); err != nil {
					return err
				}
			}
		}
		tr.squareRequest(pl, sq, tg.Classes[sq.Class].Pic, squares)
		if err := s.runSquare(tr, sq, sq.Class, pl.Px, words, dst, deep, at); err != nil {
			return err
		}
		at += tg.SquareOut(sq)
	}
	return nil
}

// entry runs class class's entry of sample format px over the picture's
// words into n rows: a banded resize's source rows a band at a time into the
// accumulator, each of its band forms runs in order, then the entry
// finishing it.
func (tr *runState) entry(runs []uint8, class int, px uint8, words []uint32, n int, rows []float32) error {
	if tr.cols {
		return tr.columnEntry(runs, class, px, words, n, rows)
	}
	h, side := int(tr.req[composer.RequestPicH]), max(int(tr.req[composer.RequestPicBandRows]), 1)
	for _, k := range runs {
		for b := 0; b == 0 || b < h; b += side {
			tr.req[composer.RequestPicBand] = uint32(b)
			if err := tr.parts.Band(class, k, words, tr.req, tr.posTab, n); err != nil {
				return err
			}
		}
	}
	return tr.parts.Entry(class, px, words, tr.req, tr.posTab, n, rows)
}

// columnEntry is entry for a picture whose windows outrun its taps
// (squareRequest): each band of source rows, its row taps clipped to the
// band, runs its bands of Taps source columns, each with its own share of
// every output's column taps (composer.PILChunk), their sums added into the
// horizontal accumulator; then the row band's pass over those sums into the
// vertical one; then the entry finishes it.
func (tr *runState) columnEntry(runs []uint8, class int, px uint8, words []uint32, n int, rows []float32) error {
	a, pl, sq := tr.colsPic, tr.colsPl, tr.colsSq
	K, E := a.Taps, composer.PILEntryWords(a.Taps)
	side := max(int(tr.req[composer.RequestPicBandRows]), 1)
	colTaps, rowTaps := tr.req[composer.RequestPicTaps:], tr.req[composer.RequestPicTaps+sq.Pw*E:]
	colPrec, rowPrec := composer.PILPrec(a.Filter, a.PicTorch, pl.W, sq.Ow), composer.PILPrec(a.Filter, a.PicTorch, pl.H, sq.Oh)
	for _, k := range runs {
		for rb := 0; rb < pl.H; rb += side {
			tr.req[composer.RequestPicBand] = uint32(rb)
			composer.PILChunk(a.Filter, rowPrec, pl.H, sq.Oh, sq.Y0, sq.Ph, K, rb, min(rb+side, pl.H), rowTaps)
			for cb := 0; cb < pl.W; cb += K {
				tr.req[composer.RequestPicCol] = uint32(cb)
				composer.PILChunk(a.Filter, colPrec, pl.W, sq.Ow, sq.X0, sq.Pw, K, cb, min(cb+K, pl.W), colTaps)
				if err := tr.parts.Band(class, model.ColsKey(k), words, tr.req, tr.posTab, n); err != nil {
					return err
				}
			}
			if err := tr.parts.Band(class, model.ColBandKey(k), words, tr.req, tr.posTab, n); err != nil {
				return err
			}
		}
	}
	return tr.parts.Entry(class, px, words, tr.req, tr.posTab, n, rows)
}

// stages runs the bound picture's whole-picture resizes (ps.Stages) over its
// words laid out as pl, each a stage class's entry writing its bytes a word a
// pixel, which the next reads as an RGBA8 picture; it is the last one's words
// and layout, the picture's own where it states none.
func (tr *runState) stages(tg *model.RunGraphs, ps *model.PictureSquares, words []uint32, pl model.PictureLayout) ([]uint32, model.PictureLayout, error) {
	base := len(tg.Classes) + len(tg.Videos)
	for i := range ps.Stages() {
		w, h, err := ps.Stage(i)
		if err != nil {
			return nil, pl, err
		}
		// The smallest stage class that holds it (model.RunGraphs.Stages).
		c := -1
		for j := range tg.Stages {
			if tg.Stages[j].Pic.Holds(w, h) {
				c = j
				break
			}
		}
		if c < 0 {
			return nil, pl, fmt.Errorf("model: picture stage %d resizes to %dx%d, past every stage class", i, w, h)
		}
		cl := tg.Stages[c]
		out := tr.stageOut[i%2]
		pl.Request(tr.req)
		tr.squareRequest(pl, model.Square{Ow: w, Oh: h, Pw: w, Ph: h, Cw: w, Ch: h}, cl.Pic, 2)
		if err := tr.entry(bandRuns(tg, base+c, pl.Px), base+c, pl.Px, words, cl.Rows, out); err != nil {
			return nil, pl, fmt.Errorf("model: picture stage %d: %w", i, err)
		}
		words, pl = unsafe.Slice((*uint32)(unsafe.Pointer(&out[0])), w*h), model.RGBA8Layout(w, h)
	}
	pl.Request(tr.req)
	return words, pl, nil
}

// bandRuns is the band forms part class class's entry of sample format px
// runs first: a picture class's, or past them a video class's.
func bandRuns(tg *model.RunGraphs, class int, px uint8) []uint8 {
	switch {
	case class < len(tg.Classes):
		return tg.Classes[class].BandRuns[px]
	case class < len(tg.Classes)+len(tg.Videos):
		return tg.Videos[class-len(tg.Classes)].BandRuns[px]
	}
	if i := class - len(tg.Classes) - len(tg.Videos); i < len(tg.Stages) {
		return tg.Stages[i].BandRuns[px]
	}
	return tg.Vips.BandRuns[px]
}

// resized is the picture as square sq's resize reads it: where the tower
// resizes by libvips' (model.RunGraphs.Vips), its passes' picture at the
// square's size, the request laid out for it; the picture itself where it
// does not.
func (tr *runState) resized(tg *model.RunGraphs, words []uint32, pl model.PictureLayout, sq model.Square) ([]uint32, model.PictureLayout, error) {
	if tg.Vips == nil {
		return words, pl, nil
	}
	words, pl, err := tr.vips(tg, words, pl, sq.Ow, sq.Oh)
	if err != nil {
		return nil, pl, err
	}
	// The passes wrote their own taps where the square's stood.
	pl.Request(tr.req)
	tr.tapsW = 0
	return words, pl, nil
}

// vips runs libvips' resize of the picture to ow x oh as its passes
// (composer.VipsPasses), each the libvips class's entry over the last
// pass's bytes, in strips of at most its width each to the pass's whole
// height laid side by side into the pass's picture; it is the last pass's
// words and layout, the picture's own where it is ow x oh already.
func (tr *runState) vips(tg *model.RunGraphs, words []uint32, pl model.PictureLayout, ow, oh int) ([]uint32, model.PictureLayout, error) {
	tr.passes = composer.VipsPasses(pl.W, pl.H, ow, oh, tr.passes[:0])
	if len(tr.passes) == 0 {
		return words, pl, nil
	}
	if p := tr.passes[len(tr.passes)-1]; p.OW != ow || p.OH != oh {
		return nil, pl, fmt.Errorf("model: libvips resizes a %dx%d picture to %dx%d, not the square's %dx%d", pl.W, pl.H, p.OW, p.OH, ow, oh)
	}
	cl := tg.Vips
	a := cl.Pic
	class := len(tg.Classes) + len(tg.Videos) + len(tg.Stages)
	K, E := a.Taps, composer.PILEntryWords(a.Taps)
	tr.cols = false
	for i, p := range tr.passes {
		if k := p.VipsTapCount(); k > K || p.OH > a.PicH {
			return nil, pl, fmt.Errorf("model: libvips' pass %d writes %d rows of %d taps, past the class's %d of %d", i, p.OH, k, a.PicH, K)
		}
		bias, err := p.VipsBias()
		if err != nil {
			return nil, pl, fmt.Errorf("model: %w", err)
		}
		n := p.OW * p.OH
		if cap(tr.vipsOut[i%2]) < n {
			tr.vipsOut[i%2] = make([]uint32, n)
		}
		out := tr.vipsOut[i%2][:n]
		strip := min(p.OW, a.PicW, a.Area()/p.OH)
		pl.Request(tr.req)
		tr.req[composer.RequestPicBias], tr.req[composer.RequestPicOH] = bias, uint32(p.OH)
		tr.req[composer.RequestPicBandRows] = uint32(composer.PicBandRows(a, strip))
		for c0 := 0; c0 < p.OW; c0 += strip {
			sw := min(strip, p.OW-c0)
			tr.req[composer.RequestPicOW] = uint32(sw)
			if err := composer.VipsTaps(p, false, c0, sw, K, tr.req[composer.RequestPicTaps:]); err != nil {
				return nil, pl, fmt.Errorf("model: %w", err)
			}
			if err := composer.VipsTaps(p, true, 0, p.OH, K, tr.req[composer.RequestPicTaps+sw*E:]); err != nil {
				return nil, pl, fmt.Errorf("model: %w", err)
			}
			if err := tr.entry(bandRuns(tg, class, pl.Px), class, pl.Px, words, cl.Rows, tr.vipsTile); err != nil {
				return nil, pl, fmt.Errorf("model: libvips' pass %d: %w", i, err)
			}
			tile := unsafe.Slice((*uint32)(unsafe.Pointer(&tr.vipsTile[0])), sw*p.OH)
			for y := range p.OH {
				copy(out[y*p.OW+c0:y*p.OW+c0+sw], tile[y*sw:(y+1)*sw])
			}
		}
		words, pl = out, model.RGBA8Layout(p.OW, p.OH)
	}
	return words, pl, nil
}

// squareFits says whether square sq's resized picture fits its class
// (graph.Attrs.Holds).
func squareFits(sq model.Square, a graph.Attrs) error {
	if !a.Holds(sq.Pw, sq.Ph) {
		return fmt.Errorf("model: a picture resized to %dx%d is past what the tower's largest class holds, %d pixels at most %dx%d",
			sq.Pw, sq.Ph, a.Area(), a.PicW, a.PicH)
	}
	if a.PicCanvas && (!a.Holds(sq.Cw, sq.Ch) || sq.Cx+sq.Pw > sq.Cw || sq.Cy+sq.Ph > sq.Ch) {
		return fmt.Errorf("model: a picture of %dx%d at (%d, %d) on a canvas of %dx%d, the class's at most %dx%d of %d pixels",
			sq.Pw, sq.Ph, sq.Cx, sq.Cy, sq.Cw, sq.Ch, a.PicW, a.PicH, a.Area())
	}
	return nil
}

// runSquare runs square sq, its request written, through the model's
// picture blocks: the entry's class class over the step's picture words, the blocks, the head
// into dst's rows from at, and each tap into deep's.
func (ts *Instance) runSquare(tr *runState, sq model.Square, class int, px uint8, words []uint32, dst, deep []float32, at int) error {
	tg := tr.run.Graphs
	D, E := tr.run.Dims().Out, tr.run.Dims().NEmbd
	n := tg.Lead + sq.Gw*sq.Gh + tg.Tail
	tr.size(n, E)
	if err := tr.entry(bandRuns(tg, class, px), class, px, words, n, tr.rows); err != nil {
		return fmt.Errorf("model: %w", err)
	}
	wins := tr.windows(tg, sq.Gw, sq.Gh)
	if wins == nil {
		// A block that reads its rows' windows is never handed none: none
		// is every row over the whole call (nn.RowWindowDevice).
		for i, g := range tg.Blocks {
			if readsRowWindows(g) {
				return fmt.Errorf("model: the tower's block %d reads its rows' windows and the tower states none", i)
			}
		}
	}
	if err := ts.towerBlocks(tr, sq.Gw, wins); err != nil {
		return fmt.Errorf("model: the tower's blocks: %w", err)
	}
	o := tg.SquareOut(sq) * D
	if err := ts.runPart(tr, 0, n, tr.blk, dst[at*D:], o); err != nil {
		return fmt.Errorf("model: %w", err)
	}
	// Each tap's rows at the same rows of its plane of deep.
	for j := range tg.Taps {
		if err := ts.runPart(tr, 1+j, n, tr.tapRows[j], deep[(j*len(dst)/D+at)*D:], o); err != nil {
			return fmt.Errorf("model: %w", err)
		}
	}
	return nil
}

// encodePair is a decoded video pair's rows into dst and its taps' into
// deep: both frames resized to sq's size, the video class's entry over the
// two, then the tower's blocks and head as a picture's square runs them.
func (s *Instance) encodePair(tr *runState, sq model.Square, dst, deep []float32) error {
	words, pl, pl1, off := tr.in.Words, tr.in.Layout, tr.in.Second, tr.in.SecondAt
	tg := tr.run.Graphs
	a := tg.Videos[sq.Class].Pic
	if want := tg.SquareOut(sq) * tr.run.Dims().Out; len(dst) != want {
		return fmt.Errorf("model: %d values for a video pair's %d", len(dst), want)
	}
	pl.Request(tr.req)
	pl1.RequestFrame(tr.req)
	tr.req[composer.RequestPicFrame] = uint32(off)
	if !tr.tapsVideo {
		tr.tapsW, tr.tapsVideo = 0, true
	}
	if err := squareFits(sq, a); err != nil {
		return err
	}
	tr.squareRequest(pl, sq, a, 1)
	return s.runSquare(tr, sq, len(tg.Classes)+sq.Class, tr.in.Px, words, dst, deep, 0)
}

// towerBlocks runs the tower's blocks over the patch rows of a gw x gh grid,
// one run in which every row's keys are every row's, leaving the last
// block's rows in blk: the tower instance's prefill (embedMode.rows), each
// run of blocks on the device that holds it. Blocks that turn
// q and k read each row's cell of the grid from its position and the
// picture's request (the tower's grid table, on a card the card's own from
// the rows' cells and the grid's width gw); a windowed block attends within
// its row's run of wins, every other block the whole picture.
func (ts *Instance) towerBlocks(tr *runState, gw int, wins []nn.KeyRun) error {
	n := len(tr.pos)
	ts.bidir = append(ts.bidir[:0], nn.KeyRun{Lo: 0, Hi: n})
	defer func() { ts.bidir = ts.bidir[:0] }()
	if ts.tables != nil {
		ts.tables.SetGrid(tr.req, tr.posTab)
	}
	ts.Reset()
	if tr.run.Graphs.Table != nil && ts.devCount() > 0 {
		gc, ok := ts.ld.(nn.GridCellsDevice)
		if !ok || !gc.SetGridCells(tr.posTab, gw) {
			return fmt.Errorf("the tower's blocks turn by the picture's grid on a device that holds no grid table")
		}
	}
	tr.mode = embedMode{bidir: true, rows: true, total: n, out: tr.blk}
	// The rows each tapped block leaves, which a run ending at that block
	// writes back.
	tr.modeTaps = tr.modeTaps[:0]
	for j, blk := range tr.run.Graphs.TapBlocks {
		tr.modeTaps = append(tr.modeTaps, embedTap{li: ts.lo + blk, rows: tr.tapRows[j]})
	}
	tr.mode.taps = tr.modeTaps
	if wins != nil {
		// A windowed block reads each row's window (graph.Attrs.RowWindows),
		// handed with the call (embedTellOn), on whichever device holds it.
		tr.rowWins = tr.rowWins[:0]
		for _, w := range wins {
			for range w.Hi - w.Lo {
				tr.rowWins = append(tr.rowWins, w)
			}
		}
		tr.mode.rowWins = tr.rowWins
	}
	ts.emb = &tr.mode
	defer func() { ts.emb = nil }()
	// The picture's rows as the prompt's given rows, from the run's own
	// scratch: a warm encode allocates nothing for them.
	tr.tok = slices.Grow(tr.tok[:0], n)[:n]
	for i := range tr.tok {
		tr.tok[i] = -1
	}
	tr.given[0] = givenRun{rows: tr.rows[:n*ts.c.NEmbd], n: n}
	_, err := ts.prefillSrc(0, rowSrc{tok: tr.tok, given: tr.given[:]})
	// No call reads the run's history past it: the instance holds none, so
	// a move of its blocks between pictures carries nothing.
	ts.Reset()
	return err
}

// encodeSpans is spans with every input span's rows in place: encoded
// into a buffer of its segment's run (one an input of the prompt), or, for
// an input whose rows all lie before row from -- restored by the prefix
// cache -- a buffer nothing reads, with no segment block run. The caller's
// spans are left as they were.
func (s *Instance) encodeSpans(spans []model.Span, from int) ([]model.Span, error) {
	n := 0
	for _, sp := range spans {
		if sp.Embd == nil && sp.Input != nil {
			n++
		}
	}
	if n == 0 {
		return spans, nil
	}
	for i := range s.encoders {
		if tr := s.encoders[i].run; tr != nil {
			tr.used = 0
		}
	}
	s.encSpans = append(s.encSpans[:0], spans...)
	row := 0
	for i := range s.encSpans {
		sp := &s.encSpans[i]
		r := sp.N(s.c.NEmbd)
		if in := sp.Input; in != nil && sp.Embd == nil {
			if err := s.ready(in.Seg); err != nil {
				return nil, err
			}
			tr := s.encoders[in.Seg].run
			if err := tr.rowsCheck(in); err != nil {
				return nil, fmt.Errorf("model: span %d: %w", i, err)
			}
			var deep []float32
			sp.Embd, deep = tr.buffers(in.Rows)
			if len(deep) > 0 {
				sp.Deep = deep
			}
			if row+r > from {
				if err := s.encode(in, sp.Embd, deep); err != nil {
					return nil, fmt.Errorf("model: span %d: %w", i, err)
				}
			}
		}
		row += r
	}
	return s.encSpans, nil
}

// buffers is the next of the prompt's buffers for an input of rows rows
// and its taps' rows.
func (tr *runState) buffers(rows int) (dst, deep []float32) {
	k, D, taps := tr.used, tr.run.Dims().Out, len(tr.run.Graphs.Taps)
	tr.used++
	if k == len(tr.pics) {
		tr.pics, tr.deeps = append(tr.pics, nil), append(tr.deeps, nil)
	}
	if cap(tr.pics[k]) < rows*D {
		tr.pics[k], tr.deeps[k] = make([]float32, rows*D), make([]float32, taps*rows*D)
	}
	return tr.pics[k][:rows*D], tr.deeps[k][:taps*rows*D]
}

// rowsCheck is why input in does not take the rows its segment writes for
// it, nil when it does. Only a run stating a GRID can be checked here: its
// rows are patches of a plane and follow from the squares alone, before any
// block runs. A chained run's rows follow from what its input brought and are
// checked as it is encoded (encodeChained).
func (tr *runState) rowsCheck(in *model.Input) error {
	if tr.run.Stated == nil || tr.run.Stated.Geometry == nil {
		return nil
	}
	tg, sh := tr.run.Graphs, in.Src.Shape()
	var want int
	var err error
	switch {
	case sh.Sources == 2:
		want = tg.SquareOut(tg.VideoSquare(sh.W, sh.H))
	case sh.Last:
		var sq model.Square
		if _, err = tr.squares.FrameOf(tg, sh.W, sh.H); err == nil {
			sq, err = tr.squares.Last()
		}
		want = tg.SquareOut(sq)
	default:
		if _, err = tr.squares.Of(tg, sh.W, sh.H); err == nil {
			want, err = tr.squares.Rows()
		}
	}
	if err != nil {
		return err
	}
	if in.Rows != want {
		return fmt.Errorf("a picture of %d rows and the tower writes %d", in.Rows, want)
	}
	return nil
}

// chainSetup is a chained tower's run: each block's own copy of its layer,
// which the lease binds at the block's page as the instance's pager reads
// it in, the buffers the blocks' rows are written in, as large as the
// largest grid of rows any block or the entry writes, a buffer for each
// block whose rows a later block or the head reads, and the grouping's
// bounds where the chain groups its rows.
func (tr *runState) chainSetup(m *model.Model, ts *Instance, tg *model.RunGraphs) error {
	// The entry's rows as long as its widest class's: a clip's sample
	// formats', a picture's.
	most := 0
	for _, e := range tg.Classes[0].Entry {
		o := e.Values[e.Out[0]]
		most = max(most, o.Rows*o.Width)
	}
	tr.chain = make([]model.Layer, len(tg.Blocks))
	for i, g := range tg.Blocks {
		m.Layers[tr.base+i].CloneTo(&tr.chain[i])
		o := g.Values[g.Out[0]]
		most = max(most, o.Rows*o.Width)
	}
	tr.lease = blockLease{m: m, fr: ts.fr, mu: &ts.bind, layers: tr.chain, lo: tr.base}
	tr.act = [2][]float32{make([]float32, most), make([]float32, most)}
	tr.keepAt = make([]int, len(tg.Blocks))
	for i := range tr.keepAt {
		tr.keepAt[i] = -1
	}
	widest := 1
	for _, from := range append(append([][]int(nil), tg.ChainFrom...), tg.HeadFrom) {
		widest = max(widest, 1+len(from))
		for _, j := range from {
			if j == jlm.ChainBounds || tr.keepAt[j] >= 0 {
				continue
			}
			o := tg.Blocks[j].Values[tg.Blocks[j].Out[0]]
			tr.keepAt[j] = len(tr.kept)
			tr.kept = append(tr.kept, make([]float32, o.Rows*o.Width))
		}
	}
	tr.headIn = make([][]float32, 1+len(tg.HeadFrom))
	tr.chainIn = make([][]float32, widest)
	if tg.Groups > 0 {
		tr.bounds = make([]float32, tg.Groups+1)
		tr.boundsW = unsafe.Slice((*uint32)(unsafe.Pointer(&tr.bounds[0])), len(tr.bounds))
	}
	return nil
}

// liveFine is the live rows of the geometry the chain's grouping groups at
// live rows of the call: the call's where the grouping is over the chain's
// first grid, and the grid's own where it is over an inner one, which a
// block runs whole.
func (tr *runState) liveFine(tg *model.RunGraphs, live int) int { return min(live, tg.Fine) }

// chainLive is the live rows a chained grid of rows form rows holds at live
// rows of the call: the groups of the live fine rows where the grid is the
// coarse geometry's, and the rows the call states on every other, which is
// every grid of a chain that groups no rows.
func (tr *runState) chainLive(tg *model.RunGraphs, rows, live, blockLive int) int {
	if tg.Groups > 0 && rows == tg.Groups {
		return (tr.liveFine(tg, live) + tg.ChainGroup - 1) / tg.ChainGroup
	}
	return blockLive
}

// chainBounds writes the grouping's bounds for the live fine rows: group g
// starts at row g*ChainGroup, held to the live rows, so the groups past the
// live ones are empty and the rows past the live ones are in no group.
func (tr *runState) chainBounds(tg *model.RunGraphs, live int) {
	n := tr.liveFine(tg, live)
	for g := range tg.Groups + 1 {
		tr.boundsW[g] = uint32(min(g*tg.ChainGroup, n))
	}
}

// chainValues is the values chained block i reads: the rows the block
// before it left, then each source's -- an earlier block's kept rows, or
// the grouping's bounds.
func (tr *runState) chainValues(tg *model.RunGraphs, i int, cur []float32) [][]float32 {
	in := append(tr.chainIn[:0], cur)
	if i < len(tg.ChainFrom) {
		for _, j := range tg.ChainFrom[i] {
			if j == jlm.ChainBounds {
				in = append(in, tr.bounds)
				continue
			}
			in = append(in, tr.kept[tr.keepAt[j]])
		}
	}
	tr.chainIn = in
	return in
}

// chainRun runs a chained tower over a picture's or a clip's words, its
// request in the run's: the entry into the first block's rows over live of
// its rows, each block in turn over blockLive of the rows the block before
// it left -- its page read in and its form bound there, the earlier blocks'
// rows and the grouping's bounds it reads beside them handed to it -- the
// rows a later block or the head reads kept as their blocks leave them,
// then the head into dst. Where the chain groups its rows the blocks of its
// coarse geometry run over the groups of the live fine rows, not over
// blockLive.
func (tr *runState) chainRun(tg *model.RunGraphs, words []uint32, px uint8, dst []float32, live, blockLive int) error {
	ch := tr.parts
	cl := tg.Classes[0]
	tr.size(cl.Rows, 0)
	tr.posTab[0] = uint32(live)
	e := cl.Entry[px]
	o := e.Values[e.Out[0]]
	cur := tr.act[0][:o.Rows*o.Width]
	if err := tr.entry(cl.BandRuns[px], 0, px, words, cl.Rows, cur); err != nil {
		return err
	}
	if tg.Groups > 0 {
		tr.chainBounds(tg, live)
	}
	tr.posTab[0] = uint32(blockLive)
	for i, g := range tg.Blocks {
		li := tr.base + i
		o := g.Values[g.Out[0]]
		out := tr.act[(i+1)%2][:o.Rows*o.Width]
		in := tr.chainValues(tg, i, cur)
		n := tr.chainLive(tg, g.Values[g.In[0]].Rows, live, blockLive)
		tr.posTab[0] = uint32(n)
		if dev := tr.chainDev(i); dev != nil {
			rows := g.Values[g.In[0]].Rows
			if !dev.RunRows(tr.chainParts[i], rows, tr.req[:tr.blockReq], tr.posTab[:rows+1], nil, out, in...) {
				return fmt.Errorf("the tower's block %d did not run on its device", i)
			}
		} else {
			w, err := tr.lease.Ensure(li)
			if err != nil {
				return err
			}
			if err := ch.ChainBlock(i, li, w, tr.req, tr.posTab, in, out); err != nil {
				return err
			}
		}
		if at := tr.keepAt[i]; at >= 0 {
			copy(tr.kept[at], out)
		}
		cur = out
	}
	tr.posTab[0] = uint32(tr.chainLive(tg, tg.Head.Values[tg.Head.In[0]].Rows, live, blockLive))
	tr.headIn[0] = cur
	for j, from := range tg.HeadFrom {
		if from == jlm.ChainBounds {
			tr.headIn[1+j] = tr.bounds
			continue
		}
		tr.headIn[1+j] = tr.kept[tr.keepAt[from]]
	}
	return ch.ChainHead(tr.req, tr.posTab, words, tr.headIn, dst)
}

// chainDev is the device chained block i runs on, nil for the CPU device.
func (tr *runState) chainDev(i int) nn.RowsRunner {
	if i < len(tr.chainOn) {
		return tr.chainOn[i]
	}
	return nil
}

// PlaceChain puts the first n chained blocks of the run reading k on dev and
// the rest on the CPU device: each placed block's part formed and its tensors
// held there now, so no input forms one. n 0 brings every block back.
//
// One entry point, taking the run to place. The caller names which run it
// means -- that is its choice to make -- and the engine keeps no per-kind
// door, so a run of a kind this build has never heard of is placed by the
// same call as any other.
func (s *Instance) PlaceChain(k jlm.Reads, dev nn.RowsRunner, n int) error {
	i, err := s.readyFor(k)
	if err != nil {
		return err
	}
	return s.placeChain(s.encoders[i].run, dev, n)
}

// placeChain puts the first n of the chained blocks tr runs on dev and the
// rest on the CPU device.
func (s *Instance) placeChain(tr *runState, dev nn.RowsRunner, n int) error {
	tg := tr.run.Graphs
	if !tg.Chain || n < 0 || n > len(tg.Blocks) {
		return fmt.Errorf("model: %d of a tower's %d chained blocks (chained %v)", n, len(tg.Blocks), tg.Chain)
	}
	if tr.chainOn == nil {
		tr.chainOn, tr.chainParts = make([]nn.RowsRunner, len(tg.Blocks)), make([]*nn.RowsPart, len(tg.Blocks))
	}
	for i, g := range tg.Blocks {
		was, wp := tr.chainOn[i], tr.chainParts[i]
		tr.chainOn[i], tr.chainParts[i] = nil, nil
		if i < n {
			p, err := chainPart(s.m, tr.base+i, g)
			if err == nil && !dev.PrepRows(p) {
				err = fmt.Errorf("model: the tower's block %d does not form on the device", i)
			}
			if err != nil {
				if was != nil {
					was.ReleaseRows(wp)
				}
				return err
			}
			tr.chainOn[i], tr.chainParts[i] = dev, p
		}
		if was != nil {
			was.ReleaseRows(wp)
		}
	}
	return nil
}

// releaseChain lets every chained block's part go on its device.
func (tr *runState) releaseChain() {
	for i, d := range tr.chainOn {
		if d != nil {
			d.ReleaseRows(tr.chainParts[i])
			tr.chainOn[i], tr.chainParts[i] = nil, nil
		}
	}
}

// chainPart is the model's block li, a chained tower's, as a part of a
// device of its own: its graph over its input's rows, its matrices the
// container's entries, which the device reads into frames of its own, and
// its vectors.
func chainPart(m *model.Model, li int, g *graph.Graph) (*nn.RowsPart, error) {
	l := &m.Layers[li]
	p := &nn.RowsPart{Graph: g, Rows: g.Values[g.In[0]].Rows, Weights: map[jlm.Role]nn.Weight{}, Vectors: map[jlm.Role][]float32{},
		File: m.Container}
	for _, o := range g.Ops {
		for _, b := range o.Weight {
			if v := l.Vector(b.Role); len(v) > 0 {
				p.Vectors[b.Role] = v
				continue
			}
			st := l.Matrix(b.Role)
			if st == nil || st.E == nil {
				return nil, fmt.Errorf("model: block %d binds %v, which it does not hold", li, b.Role)
			}
			p.Weights[b.Role] = model.Wt(*st)
		}
	}
	return p, nil
}
