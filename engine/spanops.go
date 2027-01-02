package engine

import (
	"fmt"
	"slices"
	"unsafe"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/nn/history"
)

// An input span of a prompt -- a picture, a pair of video frames, a clip, a
// request's rows -- is rows of the prompt that ops write: the input op that
// reads its words (an entry over them, its bands, a picture's whole-picture
// resizes and libvips' passes), the blocks those rows run through, and the
// output op that writes the prompt's rows from what the last block left (a
// head, each tap's). They run in the session's prefill, in the instance's
// one frame, before the text blocks run over the span's rows. The blocks
// they run through keep no history: their rows are one key run of their
// own, their k and v transient. A block whose graph runs as one form over
// its own rows, reading earlier blocks' rows beside the last one's, runs as
// that form, in order.

// inputOps is the frame's scratch for an input span's ops, sized to the
// widest input the model has where its size is known at placement and
// grown to the largest input yet where it is not. Nothing in it outlives the
// prefill that writes it.
type inputOps struct {
	// req is the request words the ops read, blockReq the words a block on
	// a card reads: those before the picture op's taps, which only the
	// entry reads, or a step's row slots.
	req      []uint32
	blockReq int
	// cols says the square squareRequest wrote runs in column bands, its
	// windows outrunning its taps, and colsPl, colsSq and colsPic are its
	// picture, square and class's picture op (columnEntry).
	cols    bool
	colsPl  model.PictureLayout
	colsSq  model.Square
	colsPic graph.Attrs
	// tok and given are the rows the blocks run over as a prefill's source.
	tok   []int32
	given [1]givenRun
	// squares evaluates a picture's squares from its input's geometry, its
	// scratch kept from one picture to the next.
	squares model.PictureSquares
	// tapRows is the rows each tap's block leaves (tapBuf their buffers,
	// grown with the square), taps the blocks keeping them as the forward
	// reads them (tapsAfter).
	tapRows [][]float32
	tapBuf  [][]float32
	taps    []embedTap
	// rows is a square's rows as the entry writes them, blk as the last
	// block leaves them; seq and pos the rows' sequence and positions -- row
	// i at position i -- posTab the rows and positions as a part reads
	// them. Each is as long as the square being run, over buffers grown to
	// the largest one yet (size).
	rows, blk  []float32
	seq, pos   []int
	posTab     []uint32
	bufE, bufB []float32
	bufS, bufP []int
	bufT       []uint32
	// wins is a square's windows as runs of its rows, rowWins each row's
	// own, as a block whose attention reads its rows' windows reads them;
	// keyRun is the pass's rows as the one key run they are.
	wins, rowWins []nn.KeyRun
	keyRun        [1]nn.KeyRun
	// posOwn is the rows' positions where a step loop writes its own
	// (motionRun), nil where they are row i at position i.
	posOwn []uint32
	// in is the input being run, decoded (model.InputSource.Decode); out is
	// a head's rows where it writes more than the input's.
	in  model.InputScratch
	out []float32
	// tapsW and tapsH are the source size, tapsOw and tapsOh the size it
	// resizes to, tapsOf the input and tapsVideo a video class's, that the
	// request's taps are for.
	tapsW, tapsH   int
	tapsOw, tapsOh int
	tapsOf         int
	tapsVideo      bool
	// pics is a prompt's inputs' rows, one buffer an input, deeps their
	// taps' rows, used how many of them the prompt has taken (spanRows).
	pics, deeps [][]float32
	used        int
	// act is the two buffers blocks run as forms write their rows in by
	// turns, kept the rows a later form or the head reads, keepAt which of
	// kept holds form i's rows (-1 for none), headIn the head's inputs.
	act    [2][]float32
	kept   [][]float32
	keepAt []int
	headIn [][]float32
	// bounds is a grouping's bounds -- element g the first fine row of group
	// g, the last the live fine rows (jlm.ChainBounds) -- boundsW the same
	// words, and formIn a form's values, rebuilt a form at a time.
	bounds  []float32
	boundsW []uint32
	formIn  [][]float32
	// stageOut is a picture's bytes after each whole-picture resize
	// (model.InputGraphs.Stages), a word a pixel, the stages taking turns.
	stageOut [2][]float32
	// passes are a picture's passes of libvips' resize, vipsTile a strip's
	// bytes as its entry writes them, and vipsOut each pass's picture.
	passes   []composer.VipsPass
	vipsTile []float32
	vipsOut  [2][]uint32
	// partIn is a card part's input rows and io a part's inputs and outputs
	// on the CPU device.
	partIn [1][]float32
	io     [][]float32
	// motion is the model's denoiser's step loop, nil on a model with none;
	// ran counts the inputs whose grid of rows the ops wrote, keyRuns the
	// passes of blocks over them, and passSess and passFrame are the
	// session and frame the last pass ran in.
	motion    *motionRun
	ran       int
	keyRuns   int
	passSess  *Session
	passFrame *callFrame
	// joined is the rows of the passes before this one where they run as
	// one key run (Instance.joinPasses).
	joined []float32
}

// inputCount is how many inputs of the model the instance runs: every one,
// on an instance that holds their blocks, none on any other.
func (s *Instance) inputCount() int {
	if s.c != s.m.Cfg || s.blockTop() <= s.m.HistoryBlocks() {
		return 0
	}
	return len(s.m.Inputs)
}

// sizeInputOps sizes the frame's scratch for the widest of the model's
// inputs: the request words, a picture's resizes, the taps, and the rows of
// the blocks that run as forms over their own rows.
func (s *Instance) sizeInputOps() {
	ops := &s.ops
	words, stage, vips, taps, most, kept, widest := 0, 0, 0, 0, 0, 0, 1
	for i := range s.inputCount() {
		tg := s.m.Inputs[i]
		if tg == nil {
			continue
		}
		// Its picture classes, its video classes, its whole-picture stages,
		// then libvips' passes: the parts' class indices.
		classes := append(append(tg.Classes[:len(tg.Classes):len(tg.Classes)], tg.Videos...), tg.Stages...)
		if tg.Vips != nil {
			classes = append(classes, *tg.Vips)
		}
		for _, cl := range classes {
			words = max(words, composer.PicEntries(cl.Pic)*composer.PILEntryWords(cl.Pic.Taps))
		}
		for _, cl := range tg.Stages {
			stage = max(stage, cl.Rows*model.StageWidth)
		}
		if tg.Vips != nil {
			vips = max(vips, tg.Vips.Rows*model.StageWidth)
		}
		taps = max(taps, len(tg.Taps))
		if tg.Chain {
			for _, e := range tg.Classes[0].Entry {
				o := e.Values[e.Out[0]]
				most = max(most, o.Rows*o.Width)
			}
			for _, g := range tg.Blocks {
				o := g.Values[g.Out[0]]
				most = max(most, o.Rows*o.Width)
			}
			k := 0
			seen := map[int]bool{}
			for _, from := range append(slices.Clone(tg.ChainFrom), tg.HeadFrom) {
				widest = max(widest, 1+len(from))
				for _, j := range from {
					if j == jlm.ChainBounds || seen[j] {
						continue
					}
					seen[j] = true
					o := tg.Blocks[j].Values[tg.Blocks[j].Out[0]]
					most = max(most, o.Rows*o.Width)
					k++
				}
			}
			kept = max(kept, k)
			if tg.Groups > 0 && len(ops.bounds) < tg.Groups+1 {
				ops.bounds = make([]float32, tg.Groups+1)
				ops.boundsW = unsafe.Slice((*uint32)(unsafe.Pointer(&ops.bounds[0])), len(ops.bounds))
			}
			ops.headIn = make([][]float32, max(len(ops.headIn), 1+len(tg.HeadFrom)))
			ops.keepAt = make([]int, max(len(ops.keepAt), len(tg.Blocks)))
		}
	}
	ops.req, ops.blockReq = make([]uint32, composer.RequestPicTaps+words), composer.RequestPicTaps
	if stage > 0 {
		ops.stageOut = [2][]float32{make([]float32, stage), make([]float32, stage)}
	}
	if vips > 0 {
		ops.vipsTile = make([]float32, vips)
	}
	ops.tapRows, ops.tapBuf = make([][]float32, taps), make([][]float32, taps)
	if most > 0 {
		ops.act = [2][]float32{make([]float32, most), make([]float32, most)}
		ops.kept = make([][]float32, kept)
		for j := range ops.kept {
			ops.kept[j] = make([]float32, most)
		}
	}
	ops.formIn = make([][]float32, widest)
	ops.tapsOf = -1
}

// inputPlaced is why the instance cannot run input i's ops, as its
// placement left them: the parts of the input that did not compose, or a
// block of its that runs nowhere.
func (s *Instance) inputPlaced(i int) error {
	r := s.m.Inputs[i]
	if s.rowsRunner == nil {
		return fmt.Errorf("model: the input reading %v has no parts placed", r.Reads)
	}
	for k := range s.rowParts {
		if c := &s.rowParts[k]; c.input == i && c.err != nil {
			return fmt.Errorf("model: %w", c.err)
		}
	}
	g := s.geomOf(1 + i)
	for li := g.lo; li < g.hi; li++ {
		if li < len(s.unprepped) && s.unprepped[li] {
			continue
		}
		if why := s.places[routeLanes].(nn.BlockRows).RowsServed(li); why != nn.DeclineServes {
			return fmt.Errorf("model: block %d of those the input's rows cross does not run on the CPU: %v", li-r.First, why)
		}
	}
	return nil
}

// inputErr is why the instance cannot run input i, nil when it can.
func (s *Instance) inputErr(i int) error {
	if i < 0 || i >= len(s.inputErrs) {
		return fmt.Errorf("model: the model has no input %d", i)
	}
	if err := s.inputErrs[i]; err != nil {
		return fmt.Errorf("model: the input reading %v did not compose: %w", s.m.Inputs[i].Reads, err)
	}
	return nil
}

// inputOf is the input of the model that reads k and why the instance
// cannot run it, nil when it can.
func (s *Instance) inputOf(k string) (int, error) {
	i := s.m.InputOf(k)
	if i < 0 {
		return i, fmt.Errorf("model: no input of the model reads %v", k)
	}
	return i, s.inputErr(i)
}

// inputDecoded is the kind of input span sp is, as its statement reads it.
// A span with no input carries rows the caller made itself, from a
// picture, so it counts as one.
func (s *Instance) inputDecoded(sp *model.Span) string {
	if sp.Input == nil {
		return jlm.FrontInputPixels
	}
	return s.m.Inputs[sp.Input.Of].Reads
}

// spanRows is spans with every input span's rows in place: written by its
// ops into a buffer of the frame's (one an input of the prompt), or, for an
// input whose rows all lie before row from -- restored by the prefix cache
// -- a buffer nothing reads, with none of its ops run. The caller's spans
// are left as they were.
func (s *Instance) spanRows(spans []model.Span, from int) ([]model.Span, error) {
	n := 0
	for _, sp := range spans {
		if sp.Embd == nil && sp.Input != nil {
			n++
		}
	}
	if n == 0 {
		return spans, nil
	}
	s.ops.used, s.ops.joined = 0, s.ops.joined[:0]
	s.encSpans = append(s.encSpans[:0], spans...)
	row := 0
	for i := range s.encSpans {
		sp := &s.encSpans[i]
		r := sp.N(s.c.NEmbd)
		if in := sp.Input; in != nil && sp.Embd == nil {
			if err := s.inputErr(in.Of); err != nil {
				return nil, err
			}
			if err := s.rowsCheck(in); err != nil {
				return nil, fmt.Errorf("model: span %d: %w", i, err)
			}
			var deep []float32
			sp.Embd, deep = s.spanBuffers(in.Of, in.Rows)
			if len(deep) > 0 {
				sp.Deep = deep
			}
			if row+r > from {
				if err := s.inputRows(in, sp.Embd, deep); err != nil {
					return nil, fmt.Errorf("model: span %d: %w", i, err)
				}
			}
		}
		row += r
	}
	return s.encSpans, nil
}

// spanBuffers is the next of the prompt's buffers for input i's rows rows
// and its taps' rows.
func (s *Instance) spanBuffers(i, rows int) (dst, deep []float32) {
	ops := &s.ops
	r := s.m.Inputs[i]
	k, D, taps := ops.used, r.Width, len(r.Taps)
	ops.used++
	if k == len(ops.pics) {
		ops.pics, ops.deeps = append(ops.pics, nil), append(ops.deeps, nil)
	}
	if cap(ops.pics[k]) < rows*D {
		ops.pics[k] = make([]float32, rows*D)
	}
	if cap(ops.deeps[k]) < taps*rows*D {
		ops.deeps[k] = make([]float32, taps*rows*D)
	}
	return ops.pics[k][:rows*D], ops.deeps[k][:taps*rows*D]
}

// rowsCheck is why input in does not take the rows its ops write for it,
// nil when it does. Only an input stating a GRID can be checked here: its
// rows are patches of a plane and follow from the squares alone, before any
// block runs. An input run through forms writes rows that follow from what
// it brought, checked as it runs (formsRows).
func (s *Instance) rowsCheck(in *model.Input) error {
	r := s.m.Inputs[in.Of]
	if r.Geometry == nil {
		return nil
	}
	ops := &s.ops
	tg, sh := r, in.Src.Shape()
	var want int
	var err error
	switch {
	case sh.Sources == 2:
		want = tg.SquareOut(tg.VideoSquare(sh.W, sh.H))
	case sh.Last:
		var sq model.Square
		if _, err = ops.squares.FrameOf(tg, sh.W, sh.H); err == nil {
			sq, err = ops.squares.Last()
		}
		want = tg.SquareOut(sq)
	default:
		if _, err = ops.squares.Of(tg, sh.W, sh.H); err == nil {
			want, err = ops.squares.Rows()
		}
	}
	if err != nil {
		return err
	}
	if in.Rows != want {
		return fmt.Errorf("a picture of %d rows where its ops write %d", in.Rows, want)
	}
	return nil
}

// inputRows writes the rows input in puts in the prompt into dst, and its
// taps' rows ([taps][rows][width], Qwen3-VL's deepstack) into deep: its
// input op over its words, its blocks over its rows as one key run, and its
// output op, each on the device its placement put it on. The sequencing is
// picked by what the INPUT states it carries, here alone.
func (s *Instance) inputRows(in *model.Input, dst, deep []float32) error {
	r := s.m.Inputs[in.Of]
	ops := &s.ops
	// The framing the statement states for its input, which an input
	// stating none leaves zero and a source that does not read samples
	// ignores.
	ops.in.Rate, ops.in.MaxSamples = r.Rate, r.MostSamples
	if err := in.Src.Decode(&ops.in); err != nil {
		return err
	}
	if ops.tapsOf != in.Of {
		ops.tapsW, ops.tapsOf = 0, in.Of
	}
	// How the input becomes ROWS is what the statement describes: a geometry
	// makes a grid of them, known before a block runs, and without one they
	// are the rows the input brought, framed as the statement frames them.
	// Neither is a kind of input. How the blocks run once the rows exist --
	// as forms over their own rows -- is the graphs' to say, independently:
	// Gemma 3n's statement gives a geometry AND runs its blocks as forms.
	switch {
	case r.Geometry != nil:
		ops.ran++
		// An input of two sources is a pair of frames and runs as one;
		// anything else runs on its own.
		if sh := in.Src.Shape(); sh.Sources == 2 {
			return s.pairRows(in.Of, r.VideoSquare(sh.W, sh.H), dst, deep)
		}
		return s.pictureRows(in.Of, in.Src.Shape().Last, dst, deep)
	case r.Chain:
		return s.clipRows(in.Of, dst)
	}
	return fmt.Errorf("model: the input of %d blocks at %d states neither a grid nor forms "+
		"over the rows it brings", r.NBlocks, r.First)
}

// clipRows writes the rows an input encoded through forms puts in the prompt
// into dst: the rows it brought, cut and padded as the statement reads them
// (Model.RunLength), through its entry, its forms and its head, one row of
// the text model's width for each row the forms read.
func (s *Instance) clipRows(i int, dst []float32) error {
	ops := &s.ops
	r := s.m.Inputs[i]
	tg := r
	n := r.SampleLength(ops.in.Samples)
	ops.req[composer.RequestPicW] = uint32(n)
	frames, rows := r.SampleRows(n)
	D := r.Width
	if cap(ops.out) < tg.Out*D {
		ops.out = make([]float32, tg.Out*D)
	}
	out := ops.out[:tg.Out*D]
	if err := s.formsRows(i, ops.in.Words, ops.in.Px, out, frames, rows); err != nil {
		return fmt.Errorf("model: the input's forms: %w", err)
	}
	if len(dst) != rows*D {
		return fmt.Errorf("an input of %d rows and its ops write %d", len(dst)/D, rows)
	}
	copy(dst, out[:rows*D])
	return nil
}

// pictureRows is a decoded picture's rows into dst, the head's, and deep,
// its taps' ([taps][rows][width]); whole, a video's frame read whole, its
// last square alone (model.InputShape.Last).
func (s *Instance) pictureRows(i int, whole bool, dst, deep []float32) error {
	ops := &s.ops
	r := s.m.Inputs[i]
	words, pl := ops.in.Words, ops.in.Layout
	tg := r
	pl.Request(ops.req)
	if ops.tapsVideo {
		ops.tapsW, ops.tapsVideo = 0, false
	}
	D := r.Width
	ps := &ops.squares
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
	}
	if words, pl, err = s.stages(i, ps, words, pl); err != nil {
		return err
	}
	if len(dst) != want*D || len(deep) != len(tg.Taps)*want*D {
		return fmt.Errorf("model: %d values and %d for its taps' for a picture's %d rows of %d", len(dst), len(deep), want, D)
	}
	if err := squareFits(sq, tg.Classes[sq.Class].Pic); err != nil {
		return err
	}
	src, spl := words, pl
	if words, pl, err = s.resized(i, src, spl, sq); err != nil {
		return err
	}
	if tg.Chain {
		s.squareRequest(pl, sq, tg.Classes[sq.Class].Pic, squares)
		if err := s.formsRows(i, words, pl.Px, dst, tg.Classes[0].Rows, tg.Classes[0].Rows); err != nil {
			return fmt.Errorf("model: %w", err)
		}
		return nil
	}
	at := 0
	for k := range squares {
		if k > 0 {
			last := sq
			if sq, err = ps.At(k); err != nil {
				return err
			}
			if err := squareFits(sq, tg.Classes[sq.Class].Pic); err != nil {
				return err
			}
			if tg.Vips != nil && (sq.Ow != last.Ow || sq.Oh != last.Oh) {
				if words, pl, err = s.resized(i, src, spl, sq); err != nil {
					return err
				}
			}
		}
		s.squareRequest(pl, sq, tg.Classes[sq.Class].Pic, squares)
		if err := s.squareRows(i, sq, sq.Class, pl.Px, words, dst, deep, at); err != nil {
			return err
		}
		at += tg.SquareOut(sq)
	}
	return nil
}

// pairRows is a decoded video pair's rows into dst and its taps' into deep:
// both frames resized to sq's size, the video class's entry over the two,
// then the blocks the input's rows cross and head as a picture's square runs them.
func (s *Instance) pairRows(i int, sq model.Square, dst, deep []float32) error {
	ops := &s.ops
	r := s.m.Inputs[i]
	words, pl, pl1, off := ops.in.Words, ops.in.Layout, ops.in.Second, ops.in.SecondAt
	tg := r
	a := tg.Videos[sq.Class].Pic
	if want := tg.SquareOut(sq) * r.Width; len(dst) != want {
		return fmt.Errorf("model: %d values for a video pair's %d", len(dst), want)
	}
	pl.Request(ops.req)
	pl1.RequestFrame(ops.req)
	ops.req[composer.RequestPicFrame] = uint32(off)
	if !ops.tapsVideo {
		ops.tapsW, ops.tapsVideo = 0, true
	}
	if err := squareFits(sq, a); err != nil {
		return err
	}
	s.squareRequest(pl, sq, a, 1)
	return s.squareRows(i, sq, len(tg.Classes)+sq.Class, ops.in.Px, words, dst, deep, 0)
}

// squareRows runs square sq of input i, its request written: the entry's
// class class over the picture's words, the blocks the input's rows cross over the
// square's rows, the head into dst's rows from at, and each tap into
// deep's.
func (s *Instance) squareRows(i int, sq model.Square, class int, px uint8, words []uint32, dst, deep []float32, at int) error {
	ops := &s.ops
	r := s.m.Inputs[i]
	tg := r
	D, E := r.Width, r.NEmbd
	n := tg.Lead + sq.Gw*sq.Gh + tg.Tail
	s.sizeRows(len(tg.Taps), n, E)
	if err := s.inputEntry(i, bandRuns(tg, class, px), class, px, words, n, ops.rows); err != nil {
		return fmt.Errorf("model: %w", err)
	}
	wins := s.windows(tg, sq.Gw, sq.Gh)
	if wins == nil {
		// A block that reads its rows' windows is never handed none: none
		// is every row over the whole pass (nn.RowWindowDevice).
		for j, g := range tg.Blocks {
			if readsRowWindows(g) {
				return fmt.Errorf("model: stated block %d reads its rows' windows and the container states none", j)
			}
		}
	}
	if err := s.squareBlocks(i, sq.Gw, wins); err != nil {
		return fmt.Errorf("model: running the blocks the input's rows cross: %w", err)
	}
	o := tg.SquareOut(sq) * D
	if err := s.runPart(s.headPart(i, class), n, ops.blk, dst[at*D:], o); err != nil {
		return fmt.Errorf("model: %w", err)
	}
	// Each tap's rows at the same rows of its plane of deep.
	for j := range tg.Taps {
		if err := s.runPart(s.tapPart(i, j), n, ops.tapRows[j], deep[(j*len(dst)/D+at)*D:], o); err != nil {
			return fmt.Errorf("model: %w", err)
		}
	}
	return nil
}

// squareBlocks runs input i's blocks over the rows of a gw x gh grid of
// patches, the session's prefill over their block range: one key run in
// which every row's keys are every row's, keeping no history, leaving the
// last block's rows in blk, each placement run on the device that holds it.
// Blocks that turn q and k read each row's cell of the grid from its
// position and the request (the input's grid table, on a card the card's
// own from the rows' cells and the grid's width gw); a windowed block
// attends within its row's run of wins, every other block the whole
// picture.
func (s *Instance) squareBlocks(i, gw int, wins []nn.KeyRun) error {
	ops := &s.ops
	tg := s.m.Inputs[i]
	g := s.geomOf(1 + i)
	n := len(ops.pos)
	if t := s.parts[1+i].tables; t != nil {
		t.SetGrid(ops.req, ops.posTab)
	}
	if tg.Table != nil && s.devIn(g.lo, g.hi) > 0 {
		gc, ok := s.ld.(nn.GridCellsDevice)
		if !ok || !gc.SetGridCells(ops.posTab, gw) {
			return fmt.Errorf("the blocks the input's rows cross turn by the picture's grid on a device that holds no grid table")
		}
	}
	// The rows each tapped block leaves, which a placement run ending at
	// that block writes back.
	ops.taps = ops.taps[:0]
	for j, blk := range tg.TapBlocks {
		ops.taps = append(ops.taps, embedTap{li: g.lo + blk, rows: ops.tapRows[j]})
	}
	ops.rowWins = ops.rowWins[:0]
	// A windowed block reads each row's window (graph.Attrs.RowWindows),
	// handed with the call (keylessTellOn), on whichever device holds it.
	for _, w := range wins {
		for range w.Hi - w.Lo {
			ops.rowWins = append(ops.rowWins, w)
		}
	}
	defer func() { ops.taps, ops.rowWins = ops.taps[:0], ops.rowWins[:0] }()
	// The rows as the prefill's given rows, from the frame's own scratch: a
	// warm pass allocates nothing for them.
	ops.tok = slices.Grow(ops.tok[:0], n)[:n]
	for k := range ops.tok {
		ops.tok[k] = -1
	}
	E := s.m.Cfg.Inputs[i].NEmbd
	ops.given[0] = givenRun{rows: ops.rows[:n*E], n: n}
	if s.joinPasses {
		return s.joinedBlocks(g, n, E)
	}
	_, err := s.prefillSrc(0, rowSrc{tok: ops.tok, given: ops.given[:]}, g.lo, g.hi)
	return err
}

// joinedBlocks is TestTwoPicturesAreTwoKeyRuns' violation of squareBlocks:
// the pass runs over the rows of every pass of the prompt before it and its
// own n rows of width e, as one key run, its own rows the last n it leaves.
func (s *Instance) joinedBlocks(g blockGeom, n, e int) error {
	ops := &s.ops
	own, blk := ops.rows[:n*e], ops.blk
	ops.joined = append(ops.joined, own...)
	m := len(ops.joined) / e
	ops.tok = slices.Grow(ops.tok[:0], m)[:m]
	for k := range ops.tok {
		ops.tok[k] = -1
	}
	ops.given[0] = givenRun{rows: ops.joined, n: m}
	ops.blk = make([]float32, m*e)
	ops.taps, ops.rowWins = nil, nil
	_, err := s.prefillSrc(0, rowSrc{tok: ops.tok, given: ops.given[:]}, g.lo, g.hi)
	copy(blk, ops.blk[(m-n)*e:])
	ops.blk = blk
	return err
}

// passOut copies the n rows the last of a pass's blocks left into the
// pass's rows (blk), from row base.
func (s *Instance) passOut(base, n int) {
	w := s.geoC().NEmbd
	copy(s.ops.blk[base*w:(base+n)*w], s.bx[:n*w])
}

// sizeRows is the frame's buffers over n rows of width e of an input with
// taps taps, row i at position i: grown, their positions written, where the
// rows are the most yet.
func (s *Instance) sizeRows(taps, n, e int) {
	ops := &s.ops
	if len(ops.bufS) < n || len(ops.bufE) < n*e {
		ops.bufE, ops.bufB = make([]float32, n*e), make([]float32, n*e)
		ops.bufS, ops.bufP, ops.bufT = make([]int, n), make([]int, n), make([]uint32, 1+n)
		for k := range n {
			ops.bufP[k] = k
		}
		for j := range ops.tapBuf {
			ops.tapBuf[j] = nil
		}
	}
	for j := range taps {
		if len(ops.tapBuf[j]) < n*e {
			ops.tapBuf[j] = make([]float32, n*e)
		}
		ops.tapRows[j] = ops.tapBuf[j][:n*e]
	}
	ops.rows, ops.blk = ops.bufE[:n*e], ops.bufB[:n*e]
	ops.seq, ops.pos, ops.posTab = ops.bufS[:n], ops.bufP[:n], ops.bufT[:1+n]
	if ops.posOwn != nil {
		ops.posTab = ops.posOwn[:1+n]
		return
	}
	for k := range n {
		ops.posTab[1+k] = uint32(k)
	}
	ops.posTab[0] = uint32(n)
}

// windows is a gw x gh patch grid's windows as runs of its rows in their
// nested order: the lead rows one run, then window by window; nil where the
// blocks attend the whole picture.
func (s *Instance) windows(tg *model.InputGraphs, gw, gh int) []nn.KeyRun {
	if tg.Window < 1 {
		return nil
	}
	ops := &s.ops
	m, w := tg.Merge, tg.Window
	gw2, gh2 := gw/m, gh/m
	ops.wins = ops.wins[:0]
	at := tg.Lead
	if at > 0 {
		ops.wins = append(ops.wins, nn.KeyRun{Lo: 0, Hi: at})
	}
	for top := 0; top < gh2; top += w {
		for left := 0; left < gw2; left += w {
			n := min(w, gh2-top) * min(w, gw2-left) * m * m
			ops.wins = append(ops.wins, nn.KeyRun{Lo: at, Hi: at + n})
			at += n
		}
	}
	return ops.wins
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
func (s *Instance) squareRequest(pl model.PictureLayout, sq model.Square, a graph.Attrs, squares int) {
	ops := &s.ops
	req := ops.req
	req[composer.RequestGrid], req[composer.RequestGridH] = uint32(sq.Gw), uint32(sq.Gh)
	req[composer.RequestMark], req[composer.RequestTrail] = uint32(sq.Mark), uint32(sq.Trail)
	req[composer.RequestMarkN], req[composer.RequestTrailN] = uint32(sq.MarkN), uint32(sq.TrailN)
	req[composer.RequestPicOW], req[composer.RequestPicOH] = uint32(sq.Pw), uint32(sq.Ph)
	req[composer.RequestPicCW], req[composer.RequestPicCH] = uint32(sq.Cw), uint32(sq.Ch)
	req[composer.RequestPicCX], req[composer.RequestPicCY] = uint32(sq.Cx), uint32(sq.Cy)
	req[composer.RequestPicBandRows] = uint32(composer.PicBandRows(a, sq.Pw))
	// A window wider than the taps on either axis runs in column bands, its
	// entries written band by band (inputEntry).
	ops.cols = a.Chain == graph.ChainPIL &&
		(composer.PILTapCount(a.Filter, pl.W, sq.Ow) > a.Taps || composer.PILTapCount(a.Filter, pl.H, sq.Oh) > a.Taps)
	if ops.cols {
		ops.colsPl, ops.colsSq, ops.colsPic, ops.tapsW = pl, sq, a, 0
		req[composer.RequestPicBandRows] = uint32(min(composer.PicBandRows(model.ColumnPic(a), sq.Pw), a.Taps))
		return
	}
	if a.Chain != graph.ChainPIL || squares == 1 && pl.W == ops.tapsW && pl.H == ops.tapsH && sq.Ow == ops.tapsOw && sq.Oh == ops.tapsOh {
		return
	}
	composer.PILTapsAt(a.Filter, a.PicTorch, pl.W, sq.Ow, sq.X0, sq.Pw, a.Taps, req[composer.RequestPicTaps:])
	composer.PILTapsAt(a.Filter, a.PicTorch, pl.H, sq.Oh, sq.Y0, sq.Ph, a.Taps, req[composer.RequestPicTaps+sq.Pw*composer.PILEntryWords(a.Taps):])
	ops.tapsW, ops.tapsH, ops.tapsOw, ops.tapsOh = pl.W, pl.H, sq.Ow, sq.Oh
	if squares > 1 {
		ops.tapsW = 0
	}
}

// inputEntry runs input i's class class's entry of sample format px over the
// picture's words into n rows: a banded resize's source rows a band at a
// time into the accumulator, each of its band forms in order, then the
// entry finishing it.
func (s *Instance) inputEntry(i int, runs []uint8, class int, px uint8, words []uint32, n int, rows []float32) error {
	ops := &s.ops
	if ops.cols {
		return s.columnEntry(i, runs, class, px, words, n, rows)
	}
	h, side := int(ops.req[composer.RequestPicH]), max(int(ops.req[composer.RequestPicBandRows]), 1)
	for _, k := range runs {
		for b := 0; b == 0 || b < h; b += side {
			ops.req[composer.RequestPicBand] = uint32(b)
			if err := s.band(i, class, k, words, n); err != nil {
				return err
			}
		}
	}
	return s.inputEntryRows(i, class, px, words, n, rows)
}

// band runs input i's class class's band form key over the band the
// request names, into its accumulator.
func (s *Instance) band(i, class int, key uint8, words []uint32, n int) error {
	k := s.bandPart(i, class, key)
	if k < 0 {
		return fmt.Errorf("model: class %d has no band form %d", class, key)
	}
	return s.runRows(k, -1, n, nil, words, nil, 0, nil)
}

// inputEntryRows runs input i's class class's entry of sample format px over
// the input's words into n rows.
func (s *Instance) inputEntryRows(i, class int, px uint8, words []uint32, n int, rows []float32) error {
	k := s.inputEntryPart(i, class, px)
	if k < 0 {
		return fmt.Errorf("model: class %d has no entry for samples of format %d", class, px)
	}
	return s.runRows(k, -1, n, nil, words, rows, 0, nil)
}

// columnEntry is inputEntry for a picture whose windows outrun its taps
// (squareRequest): each band of source rows, its row taps clipped to the
// band, runs its bands of Taps source columns, each with its own share of
// every output's column taps (composer.PILChunk), their sums added into the
// horizontal accumulator; then the row band's pass over those sums into the
// vertical one; then the entry finishes it.
func (s *Instance) columnEntry(i int, runs []uint8, class int, px uint8, words []uint32, n int, rows []float32) error {
	ops := &s.ops
	a, pl, sq := ops.colsPic, ops.colsPl, ops.colsSq
	K, E := a.Taps, composer.PILEntryWords(a.Taps)
	side := max(int(ops.req[composer.RequestPicBandRows]), 1)
	colTaps, rowTaps := ops.req[composer.RequestPicTaps:], ops.req[composer.RequestPicTaps+sq.Pw*E:]
	colPrec, rowPrec := composer.PILPrec(a.Filter, a.PicTorch, pl.W, sq.Ow), composer.PILPrec(a.Filter, a.PicTorch, pl.H, sq.Oh)
	for _, k := range runs {
		for rb := 0; rb < pl.H; rb += side {
			ops.req[composer.RequestPicBand] = uint32(rb)
			composer.PILChunk(a.Filter, rowPrec, pl.H, sq.Oh, sq.Y0, sq.Ph, K, rb, min(rb+side, pl.H), rowTaps)
			for cb := 0; cb < pl.W; cb += K {
				ops.req[composer.RequestPicCol] = uint32(cb)
				composer.PILChunk(a.Filter, colPrec, pl.W, sq.Ow, sq.X0, sq.Pw, K, cb, min(cb+K, pl.W), colTaps)
				if err := s.band(i, class, model.ColsKey(k), words, n); err != nil {
					return err
				}
			}
			if err := s.band(i, class, model.ColBandKey(k), words, n); err != nil {
				return err
			}
		}
	}
	return s.inputEntryRows(i, class, px, words, n, rows)
}

// stages runs input i's whole-picture resizes (ps.Stages) over its words
// laid out as pl, each a stage class's entry writing its bytes a word a
// pixel, which the next reads as an RGBA8 picture; it is the last one's
// words and layout, the picture's own where it states none.
func (s *Instance) stages(i int, ps *model.PictureSquares, words []uint32, pl model.PictureLayout) ([]uint32, model.PictureLayout, error) {
	ops := &s.ops
	tg := s.m.Inputs[i]
	base := len(tg.Classes) + len(tg.Videos)
	for k := range ps.Stages() {
		w, h, err := ps.Stage(k)
		if err != nil {
			return nil, pl, err
		}
		// The smallest stage class that holds it (model.InputGraphs.Stages).
		c := -1
		for j := range tg.Stages {
			if tg.Stages[j].Pic.Holds(w, h) {
				c = j
				break
			}
		}
		if c < 0 {
			return nil, pl, fmt.Errorf("model: picture stage %d resizes to %dx%d, past every stage class", k, w, h)
		}
		cl := tg.Stages[c]
		out := ops.stageOut[k%2]
		pl.Request(ops.req)
		s.squareRequest(pl, model.Square{Ow: w, Oh: h, Pw: w, Ph: h, Cw: w, Ch: h}, cl.Pic, 2)
		if err := s.inputEntry(i, bandRuns(tg, base+c, pl.Px), base+c, pl.Px, words, cl.Rows, out); err != nil {
			return nil, pl, fmt.Errorf("model: picture stage %d: %w", k, err)
		}
		words, pl = unsafe.Slice((*uint32)(unsafe.Pointer(&out[0])), w*h), model.RGBA8Layout(w, h)
	}
	pl.Request(ops.req)
	return words, pl, nil
}

// bandRuns is the band forms class class's entry of sample format px runs
// first: a picture class's, or past them a video class's, a stage's or
// libvips'.
func bandRuns(tg *model.InputGraphs, class int, px uint8) []uint8 {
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

// resized is the picture as square sq's resize reads it: where input i
// resizes by libvips' (model.InputGraphs.Vips), its passes' picture at the
// square's size, the request laid out for it; the picture itself where it
// does not.
func (s *Instance) resized(i int, words []uint32, pl model.PictureLayout, sq model.Square) ([]uint32, model.PictureLayout, error) {
	if s.m.Inputs[i].Vips == nil {
		return words, pl, nil
	}
	words, pl, err := s.vips(i, words, pl, sq.Ow, sq.Oh)
	if err != nil {
		return nil, pl, err
	}
	// The passes wrote their own taps where the square's stood.
	pl.Request(s.ops.req)
	s.ops.tapsW = 0
	return words, pl, nil
}

// vips runs libvips' resize of the picture to ow x oh as its passes
// (composer.VipsPasses), each the libvips class's entry over the last
// pass's bytes, in strips of at most its width each to the pass's whole
// height laid side by side into the pass's picture; it is the last pass's
// words and layout, the picture's own where it is ow x oh already.
func (s *Instance) vips(i int, words []uint32, pl model.PictureLayout, ow, oh int) ([]uint32, model.PictureLayout, error) {
	ops := &s.ops
	tg := s.m.Inputs[i]
	ops.passes = composer.VipsPasses(pl.W, pl.H, ow, oh, ops.passes[:0])
	if len(ops.passes) == 0 {
		return words, pl, nil
	}
	if p := ops.passes[len(ops.passes)-1]; p.OW != ow || p.OH != oh {
		return nil, pl, fmt.Errorf("model: libvips resizes a %dx%d picture to %dx%d, not the square's %dx%d", pl.W, pl.H, p.OW, p.OH, ow, oh)
	}
	cl := tg.Vips
	a := cl.Pic
	class := len(tg.Classes) + len(tg.Videos) + len(tg.Stages)
	K, E := a.Taps, composer.PILEntryWords(a.Taps)
	ops.cols = false
	for k, p := range ops.passes {
		if t := p.VipsTapCount(); t > K || p.OH > a.PicH {
			return nil, pl, fmt.Errorf("model: libvips' pass %d writes %d rows of %d taps, past the class's %d of %d", k, p.OH, t, a.PicH, K)
		}
		bias, err := p.VipsBias()
		if err != nil {
			return nil, pl, fmt.Errorf("model: %w", err)
		}
		n := p.OW * p.OH
		if cap(ops.vipsOut[k%2]) < n {
			ops.vipsOut[k%2] = make([]uint32, n)
		}
		out := ops.vipsOut[k%2][:n]
		strip := min(p.OW, a.PicW, a.Area()/p.OH)
		pl.Request(ops.req)
		ops.req[composer.RequestPicBias], ops.req[composer.RequestPicOH] = bias, uint32(p.OH)
		ops.req[composer.RequestPicBandRows] = uint32(composer.PicBandRows(a, strip))
		for c0 := 0; c0 < p.OW; c0 += strip {
			sw := min(strip, p.OW-c0)
			ops.req[composer.RequestPicOW] = uint32(sw)
			if err := composer.VipsTaps(p, false, c0, sw, K, ops.req[composer.RequestPicTaps:]); err != nil {
				return nil, pl, fmt.Errorf("model: %w", err)
			}
			if err := composer.VipsTaps(p, true, 0, p.OH, K, ops.req[composer.RequestPicTaps+sw*E:]); err != nil {
				return nil, pl, fmt.Errorf("model: %w", err)
			}
			if err := s.inputEntry(i, bandRuns(tg, class, pl.Px), class, pl.Px, words, cl.Rows, ops.vipsTile); err != nil {
				return nil, pl, fmt.Errorf("model: libvips' pass %d: %w", k, err)
			}
			tile := unsafe.Slice((*uint32)(unsafe.Pointer(&ops.vipsTile[0])), sw*p.OH)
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
		return fmt.Errorf("model: a picture resized to %dx%d is past what the largest stated class holds, %d pixels at most %dx%d",
			sq.Pw, sq.Ph, a.Area(), a.PicW, a.PicH)
	}
	if a.PicCanvas && (!a.Holds(sq.Cw, sq.Ch) || sq.Cx+sq.Pw > sq.Cw || sq.Cy+sq.Ph > sq.Ch) {
		return fmt.Errorf("model: a picture of %dx%d at (%d, %d) on a canvas of %dx%d, the class's at most %dx%d of %d pixels",
			sq.Pw, sq.Ph, sq.Cx, sq.Cy, sq.Cw, sq.Ch, a.PicW, a.PicH, a.Area())
	}
	return nil
}

// liveFine is the live rows of the geometry a grouping groups at live rows:
// the pass's where the grouping is over the first grid, and the grid's own
// where it is over an inner one, which a form runs whole.
func liveFine(tg *model.InputGraphs, live int) int { return min(live, tg.Fine) }

// formLive is the live rows a grid of rows form rows holds at live rows of
// the pass: the groups of the live fine rows where the grid is the coarse
// geometry's, and the rows the pass states on every other.
func formLive(tg *model.InputGraphs, rows, live, blockLive int) int {
	if tg.Groups > 0 && rows == tg.Groups {
		return (liveFine(tg, live) + tg.ChainGroup - 1) / tg.ChainGroup
	}
	return blockLive
}

// formBounds writes the grouping's bounds for the live fine rows: group g
// starts at row g*ChainGroup, held to the live rows, so the groups past the
// live ones are empty and the rows past the live ones are in no group.
func (s *Instance) formBounds(tg *model.InputGraphs, live int) {
	n := liveFine(tg, live)
	for g := range tg.Groups + 1 {
		s.ops.boundsW[g] = uint32(min(g*tg.ChainGroup, n))
	}
}

// formValues is the values form j reads: the rows the block before it left,
// then each source its graph states -- an earlier form's kept rows, or the
// grouping's bounds.
func (s *Instance) formValues(tg *model.InputGraphs, j int, cur []float32) [][]float32 {
	ops := &s.ops
	g := tg.Blocks[j]
	in := append(ops.formIn[:0], cur)
	if j < len(tg.ChainFrom) {
		for n, k := range tg.ChainFrom[j] {
			if k == jlm.ChainBounds {
				in = append(in, valueRows(g, 1+n, ops.bounds))
				continue
			}
			in = append(in, valueRows(g, 1+n, ops.kept[ops.keepAt[k]]))
		}
	}
	ops.formIn = in
	return in
}

// valueRows is x cut to the rows g's input at states, where it states a
// grid: the kept buffers are sized for the widest value any input keeps,
// and a card writes what it is handed.
func valueRows(g *graph.Graph, at int, x []float32) []float32 {
	if v := g.Values[g.In[at]]; v.Rows > 0 && len(x) > v.Rows*v.Width {
		return x[:v.Rows*v.Width]
	}
	return x
}

// formsRows runs input i's blocks that run as forms over their own rows,
// over a picture's or a clip's words, its request in the frame's: the entry
// into the first form's rows over live of its rows, each form in turn over
// blockLive of the rows the form before it left -- its page read in and its
// form bound there, the earlier forms' rows and the grouping's bounds its
// graph reads beside them handed to it -- the rows a later form or the head
// reads kept as their forms leave them, then the head into dst. Where the
// forms group their rows those of the coarse geometry run over the groups of
// the live fine rows, not over blockLive.
func (s *Instance) formsRows(i int, words []uint32, px uint8, dst []float32, live, blockLive int) error {
	ops := &s.ops
	r := s.m.Inputs[i]
	tg := r
	cl := tg.Classes[0]
	s.sizeRows(len(tg.Taps), cl.Rows, 0)
	ops.posTab[0] = uint32(live)
	e := cl.Entry[px]
	o := e.Values[e.Out[0]]
	cur := ops.act[0][:o.Rows*o.Width]
	if err := s.inputEntry(i, cl.BandRuns[px], 0, px, words, cl.Rows, cur); err != nil {
		return err
	}
	if tg.Groups > 0 {
		s.formBounds(tg, live)
	}
	// Which of the kept buffers holds each form's rows for a later form or
	// the head, -1 for a form nothing reads again.
	keepAt := ops.keepAt[:len(tg.Blocks)]
	for j := range keepAt {
		keepAt[j] = -1
	}
	k := 0
	for _, from := range tg.ChainFrom {
		for _, j := range from {
			if j != jlm.ChainBounds && keepAt[j] < 0 {
				keepAt[j], k = k, k+1
			}
		}
	}
	for _, j := range tg.HeadFrom {
		if j != jlm.ChainBounds && keepAt[j] < 0 {
			keepAt[j], k = k, k+1
		}
	}
	for j, g := range tg.Blocks {
		li := r.First + j
		o := g.Values[g.Out[0]]
		out := ops.act[(j+1)%2][:o.Rows*o.Width]
		in := s.formValues(tg, j, cur)
		ops.posTab[0] = uint32(formLive(tg, g.Values[g.In[0]].Rows, live, blockLive))
		var w nn.Tensors
		k := s.formOf(li)
		if s.rowsCardOf(k) == nil {
			var err error
			if w, err = s.lease.Ensure(li); err != nil {
				return err
			}
		}
		if err := s.runRows(k, li, g.Values[g.In[0]].Rows, w, nil, out, 0, in); err != nil {
			return err
		}
		if at := keepAt[j]; at >= 0 {
			copy(ops.kept[at], out)
		}
		cur = out
	}
	ops.posTab[0] = uint32(formLive(tg, tg.Head.Values[tg.Head.In[0]].Rows, live, blockLive))
	ops.headIn[0] = cur
	for j, from := range tg.HeadFrom {
		if from == jlm.ChainBounds {
			ops.headIn[1+j] = valueRows(tg.Head, 1+j, ops.bounds)
			continue
		}
		ops.headIn[1+j] = valueRows(tg.Head, 1+j, ops.kept[keepAt[from]])
	}
	head := s.headPart(i, -1)
	if head < 0 {
		return fmt.Errorf("model: the input has no head")
	}
	return s.runRows(head, -1, s.rowParts[head].rows, nil, words, dst, 0, ops.headIn[:1+len(tg.HeadFrom)])
}

// spanBlock says block li is one an input's rows run through in a session's
// prefill (squareBlocks): past the history, where the prefill runs the
// blocks over the input's rows, not as forms of their own.
func (s *Instance) spanBlock(li int) bool {
	if s.inputCount() == 0 || !s.noHistory(li) {
		return false
	}
	k := s.callOf(li)
	return k > 0 && !s.m.Inputs[k-1].Chain
}

// cfgAt is the configuration block li runs at: its geometry's.
func (s *Instance) cfgAt(li int) *model.Config {
	if s.noHistory(li) {
		if k := s.callOf(li); k > 0 {
			return s.m.Cfg.Inputs[k-1]
		}
	}
	return s.c
}

// kvOf is the k and v block li writes and reads in the bound session: the
// transient ones of a block an input's rows cross, the session's history for any other.
func (s *Instance) kvOf(li int) *kvCache {
	if s.noHistory(li) {
		if k := s.callOf(li); k > 0 && s.inputCount() > 0 {
			return s.transientKV(k)
		}
	}
	return s.kv
}

// transientKV is the bound session's k and v of geometry k's blocks
// (Session.transient), made the first time a pass over them runs for it, in
// the history's format: laid out for the geometry's rows, its pages from the
// model's pool, each block's arena the model's.
func (s *Instance) transientKV(k int) *kvCache {
	sess := s.Session
	if n := s.inputCount(); len(sess.transient) < n {
		sess.transient = append(sess.transient, make([]*kvCache, n-len(sess.transient))...)
	}
	kv := sess.transient[k-1]
	if kv != nil && kv.kvl.fmt == s.kvl.fmt {
		return kv
	}
	if kv != nil {
		kv.giveBack()
	}
	if kv = s.takeTransient(k); kv != nil {
		sess.transient[k-1] = kv
		return kv
	}
	g := s.geomOf(k)
	c := g.c
	l := kvLayout{maxSeq: g.maxSeq, nKV: c.NKVHead, headDim: c.HeadDim, fmt: s.kvl.fmt, callOnly: make([]bool, g.hi)}
	if c.KVLoraRank != 0 {
		l.nKV, l.headDim = 1, c.KVDim()
	}
	for li := g.lo; li < g.hi; li++ {
		l.callOnly[li] = true
	}
	kv = newKVCacheRange(c, s.nextCacheID(), 1, l, nil, s.opt.kvPage, g.lo, g.hi, nil, s.storage().PagePool(),
		s.histOf, s.histMore, histPlanesOf(s.m, g.lo, g.hi), g.wins)
	kv.reserve(g.maxSeq)
	if err := kv.useArenas(g.maxSeq, s.kvArenaFor); err != nil {
		s.notePrep(err)
	}
	sess.transient[k-1] = kv
	return kv
}

// takeTransient is the transient k and v of input k a closed session left
// the instance (keepTransient), in the history's format, or nil.
func (s *Instance) takeTransient(k int) *kvCache {
	s.spareMu.Lock()
	defer s.spareMu.Unlock()
	if k > len(s.spare) {
		return nil
	}
	kv := s.spare[k-1]
	if kv == nil || kv.kvl.fmt != s.kvl.fmt {
		return nil
	}
	s.spare[k-1] = nil
	return kv
}

// keepTransient keeps a closing session's transient k and v of each input
// on its pool for the next session's first pass (takeTransient), one per
// input. What is kept is their layout, which a session laid out again cost a
// picture prompt 283 allocations, and no memory: their pages' buffers go to
// the pool as giveBack's do (emptied), so the instance holds no room for a
// session that is not there, on the host or on a card (a card's copy of
// them is the session's view's, gone at its Detach). The take is exclusive:
// a slot is emptied under spareMu as it is taken.
func (s *Instance) keepTransient(sess *Session) {
	s.spareMu.Lock()
	defer s.spareMu.Unlock()
	if s.shut || s.keepNone || sess == s.own {
		return
	}
	if n := len(sess.transient); len(s.spare) < n {
		s.spare = append(s.spare, make([]*kvCache, n-len(s.spare))...)
	}
	pool := s.storage().PagePool()
	for i, kv := range sess.transient {
		if kv != nil && s.spare[i] == nil && kv.pool == pool && kv.kvl.fmt == s.kvl.fmt {
			if !s.keepHeld {
				kv.emptied()
			}
			s.spare[i], sess.transient[i] = kv, nil
		}
	}
}

// emptied lets every page of kc go and hands its buffers to its pool, as
// giveBack does, keeping its layout and its arenas' tables.
func (kc *kvCache) emptied() {
	kc.unshareAll()
	pages := make([]*history.Pages, 0, len(kc.layers)-kc.lo)
	for li := kc.lo; li < len(kc.layers); li++ {
		pg := &kc.layers[li]
		pg.dropResident()
		pages = append(pages, pg.mem)
	}
	kc.pool.Put(pages...)
}

// giveSpare gives the k and v closed sessions left back to the pool as the
// instance closes; a session closing after it keeps its own.
func (s *Instance) giveSpare() {
	s.spareMu.Lock()
	defer s.spareMu.Unlock()
	for i, kv := range s.spare {
		if kv != nil {
			kv.giveBack()
		}
		s.spare[i] = nil
	}
	s.shut = true
}

// inputsReady readies the instance's inputs once its blocks and parts are
// placed: the frame's scratch for the widest of them, why each cannot run
// (inputErrs) and the model's denoiser's step loop.
func (s *Instance) inputsReady() {
	n := s.inputCount()
	if n == 0 {
		return
	}
	s.inputErrs = make([]error, n)
	s.sizeInputOps()
	for i := range n {
		r := s.m.Inputs[i]
		err := s.prepErr()
		if err == nil {
			err = s.inputPlaced(i)
		}
		// What a request may ask is the statement's (graph.Attrs.Asks),
		// so an input that takes steps says so itself.
		if err == nil && r.Asks != nil {
			s.ops.motion, err = s.newMotionRun(i)
		}
		s.inputErrs[i] = err
	}
}
