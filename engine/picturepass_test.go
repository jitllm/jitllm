package engine

import (
	"context"
	"errors"
	"fmt"
	"image"
	"image/color"
	"math"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// passPicture is a w x h picture whose colours run with seed, so two seeds
// are two pictures.
func passPicture(w, h, seed int) image.Image {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.Set(x, y, color.RGBA{uint8((x*255/w + seed*71) % 256), uint8((y*255/h + seed*29) % 256), uint8((x + y + seed*13) % 256), 255})
		}
	}
	return img
}

// pictureSquares is how many squares, each a pass of its own, the input
// reading pixels cuts img into.
func pictureSquares(t *testing.T, m *model.Model, img image.Image) int {
	t.Helper()
	var ps model.PictureSquares
	b := img.Bounds()
	n, err := ps.Of(pixelGraphs(m), b.Dx(), b.Dy())
	if err != nil {
		t.Fatal(err)
	}
	return n
}

// TestAPictureIsItsSessionsPrefill runs a picture prompt through each stated
// picture fixture on the CPU device and holds the picture's ops to the
// prompt's own prefill: the session and the frame the instance runs are the
// same before, during and after the picture's blocks run; the blocks are
// counted in that session's own transient k and v, one each a pass. The
// violation runs each pass in a session of its own, as a call did: the
// gate sees the session, and nothing else differs.
func TestAPictureIsItsSessionsPrefill(t *testing.T) {
	img := principlePicture()
	ran := 0
	for _, src := range pictureFixtures(t) {
		t.Run(src.name, func(t *testing.T) {
			m, err := model.Open(pairContainer(t, src))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			i := m.InputOf(jlm.FrontInputPixels)
			if i < 0 || pixelGraphs(m).Chain {
				t.Skip("the fixture's picture runs as forms, not through a pass of the prefill")
			}
			nb := len(pixelGraphs(m).Blocks)
			sp, err := m.PictureSpan(img)
			if err != nil {
				t.Fatal(err)
			}
			pre := m.Vocab.Encode("Look at this picture:", true)
			post := m.Vocab.Encode(" What is in it?", false)
			spans := []model.Span{{Tokens: pre}, sp, {Tokens: post}}
			var want []float32
			check := func(apart bool) error {
				s := testInstance(t, m, 1024)
				defer s.Close()
				s.passApart = apart
				kv := s.transientKV(1 + i)
				kv.measure = true
				sess, frame, runs := s.Session, s.callFrame, s.ops.keyRuns
				lg, err := s.PrefillMixed(spans...)
				if err != nil {
					return err
				}
				passes := s.ops.keyRuns - runs
				switch {
				case passes != pictureSquares(t, m, img):
					return fmt.Errorf("%d passes over the picture's rows, want its %d squares'", passes, pictureSquares(t, m, img))
				case s.Session != sess || s.callFrame != frame:
					return fmt.Errorf("the instance runs another session or frame after the picture")
				case s.ops.passSess != sess || s.ops.passFrame != frame:
					return fmt.Errorf("the picture's blocks ran in a session or frame not the prompt's")
				case kv.spent != nb*passes || kv.peak == 0:
					return fmt.Errorf("the session's k and v counted %d blocks (held %d bytes), want its %d blocks over %d passes",
						kv.spent, kv.peak, nb, passes)
				case s.Pos() != model.SpanPositions(spans, m.Cfg.NEmbd):
					return fmt.Errorf("the session is at %d after a prompt of %d positions", s.Pos(), model.SpanPositions(spans, m.Cfg.NEmbd))
				}
				if want == nil {
					want = slices.Clone(lg)
					return nil
				}
				for k := range want {
					if math.Float32bits(lg[k]) != math.Float32bits(want[k]) {
						return fmt.Errorf("logit %d is %v, the prompt's own %v", k, lg[k], want[k])
					}
				}
				return nil
			}
			if err := check(false); err != nil {
				t.Fatal(err)
			}
			err = check(true)
			if err == nil || !strings.Contains(err.Error(), "session or frame not the prompt's") {
				t.Fatalf("VIOLATION: the picture's passes ran in a session of their own and the gate read %v", err)
			}
			t.Logf("the violation: %v", err)
			ran++
		})
	}
	if ran == 0 {
		t.Fatal("no fixture's picture ran through a pass of the prefill: the gate proved nothing")
	}
}

// TestASessionTakesAClosedOnesPictureKV runs a picture prompt in sessions of
// one instance. A session opened once another closed takes the transient k
// and v the closed one left, laid out once, and what the instance kept holds
// no memory: the first session closes holding a page of its first block, as
// a pass cut short leaves one, and the page's buffers go to the pool at
// Close. Two sessions open
// at once, on two goroutines, each run with k and v of their own, one of
// them the kept one. The violations give them back at Close (the second
// session lays its own out) and keep them holding their buffers.
func TestASessionTakesAClosedOnesPictureKV(t *testing.T) {
	img := principlePicture()
	ran := 0
	for _, src := range pictureFixtures(t) {
		t.Run(src.name, func(t *testing.T) {
			m, err := model.Open(pairContainer(t, src))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			i := m.InputOf(jlm.FrontInputPixels)
			if i < 0 || pixelGraphs(m).Chain {
				t.Skip("the fixture's picture runs as forms, not through a pass of the prefill")
			}
			sp, err := m.PictureSpan(img)
			if err != nil {
				t.Fatal(err)
			}
			spans := []model.Span{{Tokens: m.Vocab.Encode("Look at this picture:", true)}, sp}
			check := func(keepNone, keepHeld bool) error {
				in := testInstance(t, m, 1024)
				defer in.Close()
				in.keepNone, in.keepHeld = keepNone, keepHeld
				pool := NewPool()
				if err := pool.Serve(in, 0); err != nil {
					return err
				}
				defer pool.Unserve(in)
				ctx := context.Background()
				prefill := func(sess *Session, kv **kvCache) error {
					return sess.Run(ctx, PhasePrefill, func(in *Instance) error {
						_, err := in.PrefillMixed(spans...)
						*kv = sess.transient[i]
						return err
					})
				}
				var kvs [2]*kvCache
				for j := range kvs {
					sess, err := pool.NewSession(1024)
					if err != nil {
						return err
					}
					err = prefill(sess, &kvs[j])
					if err == nil && j == 0 && kvs[0] != nil {
						err = sess.Run(ctx, PhasePrefill, func(*Instance) error {
							kvs[0].layers[kvs[0].lo].mem.Grow(0)
							if kvs[0].Bytes() == 0 {
								return fmt.Errorf("a page of the picture's first block made resident holds no bytes")
							}
							return nil
						})
					}
					sess.Close()
					if err != nil {
						return err
					}
					if j == 0 && kvs[0] != nil {
						if n := keptBytes(kvs[0]); n != 0 {
							return fmt.Errorf("the instance keeps %d bytes of k and v for a session that closed", n)
						}
					}
				}
				switch {
				case kvs[0] == nil:
					return fmt.Errorf("the first session's picture ran with no transient k and v")
				case kvs[1] != kvs[0]:
					return fmt.Errorf("the second session laid its picture's k and v out again")
				}
				var both [2]*Session
				var at [2]*kvCache
				var errs [2]error
				var wg sync.WaitGroup
				for j := range both {
					if both[j], err = pool.NewSession(1024); err != nil {
						return err
					}
				}
				for j := range both {
					wg.Go(func() { errs[j] = prefill(both[j], &at[j]) })
				}
				wg.Wait()
				if err := errors.Join(errs[:]...); err != nil {
					return err
				}
				switch {
				case at[0] == nil || at[0] == at[1]:
					return fmt.Errorf("two sessions open at once ran their pictures on one transient k and v")
				case at[0] != kvs[0] && at[1] != kvs[0]:
					return fmt.Errorf("neither of two sessions took the k and v the closed ones left")
				}
				for j := range both {
					wg.Go(both[j].Close)
				}
				wg.Wait()
				return nil
			}
			if err := check(false, false); err != nil {
				t.Fatal(err)
			}
			for _, v := range []struct {
				none, held bool
				want       string
			}{{true, false, "laid its picture's k and v out again"}, {false, true, "keeps"}} {
				err := check(v.none, v.held)
				if err == nil || !strings.Contains(err.Error(), v.want) {
					t.Fatalf("VIOLATION (give back %v, keep held %v): the gate read %v", v.none, v.held, err)
				}
				t.Logf("the violation: %v", err)
			}
			ran++
		})
	}
	if ran == 0 {
		t.Fatal("no fixture's picture ran through a pass of the prefill: the gate proved nothing")
	}
}

// keptBytes is the memory kv holds: its resident pages and the buffers its
// blocks keep for their next pages.
func keptBytes(kv *kvCache) uint64 {
	n := kv.Bytes()
	for li := kv.lo; li < len(kv.layers); li++ {
		pg := &kv.layers[li]
		n += uint64(pg.mem.Spares()) * 4 * uint64(pg.pp)
	}
	return n
}

// TestTwoPicturesAreTwoKeyRuns runs a prompt of two pictures through each
// stated picture fixture on the CPU device: each square of each picture is
// a key run of its own -- the last pass's run is its last square's rows --
// and each picture's rows are the rows it has alone. The violation runs the
// prompt's passes as one key run, each over every pass's rows before it:
// where the two pictures' rows fit one pass, the second picture's rows are
// other rows and the last key run spans both.
func TestTwoPicturesAreTwoKeyRuns(t *testing.T) {
	a, b := passPicture(64, 48, 1), passPicture(48, 64, 2)
	ran, violated := 0, 0
	for _, src := range pictureFixtures(t) {
		t.Run(src.name, func(t *testing.T) {
			m, err := model.Open(pairContainer(t, src))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			i := m.InputOf(jlm.FrontInputPixels)
			tg := pixelGraphs(m)
			if i < 0 || tg.Chain {
				t.Skip("the fixture's picture runs as forms, not through a pass of the prefill")
			}
			alone := func(img image.Image) []float32 {
				s := testInstance(t, m, 2048)
				rows, err := testEncodePicture(s, img)
				if err != nil {
					t.Fatal(err)
				}
				return slices.Clone(rows)
			}
			wantA, wantB := alone(a), alone(b)
			spA, err := m.PictureSpan(a)
			if err != nil {
				t.Fatal(err)
			}
			spB, err := m.PictureSpan(b)
			if err != nil {
				t.Fatal(err)
			}
			spans := []model.Span{{Tokens: m.Vocab.Encode("One:", true)}, spA, {Tokens: m.Vocab.Encode(" and two:", false)}, spB,
				{Tokens: m.Vocab.Encode(" Which is brighter?", false)}}
			passRows := func(img image.Image, from int) int {
				var ps model.PictureSquares
				bd := img.Bounds()
				n, err := ps.Of(tg, bd.Dx(), bd.Dy())
				if err != nil {
					t.Fatal(err)
				}
				rows := 0
				for k := max(from, 0); k < n; k++ {
					if from < 0 && k < n-1 {
						continue
					}
					sq, err := ps.At(k)
					if err != nil {
						t.Fatal(err)
					}
					rows += tg.Lead + sq.Gw*sq.Gh + tg.Tail
				}
				return rows
			}
			lastRows := func(img image.Image) int { return passRows(img, -1) }
			check := func(join bool) error {
				s := testInstance(t, m, 2048)
				defer s.Close()
				s.joinPasses = join
				runs := s.ops.keyRuns
				if _, err := s.PrefillMixed(spans...); err != nil {
					return err
				}
				passes, want := s.ops.keyRuns-runs, pictureSquares(t, m, a)+pictureSquares(t, m, b)
				if passes != want {
					return fmt.Errorf("%d passes over the pictures' rows, want their %d squares'", passes, want)
				}
				if kr := s.ops.keyRun[0]; kr.Lo != 0 || kr.Hi != lastRows(b) {
					return fmt.Errorf("the last pass's key run is [%d, %d), want its %d rows", kr.Lo, kr.Hi, lastRows(b))
				}
				for k, want := range [][]float32{wantA, wantB} {
					got := s.encSpans[1+2*k].Embd
					if !slices.Equal(got, want) {
						return fmt.Errorf("picture %d's rows in the prompt are not its rows alone", k)
					}
				}
				return nil
			}
			if err := check(false); err != nil {
				t.Fatal(err)
			}
			ran++
			// The violation joins the passes' rows into one: only where the
			// pictures' rows fit one pass, and where the blocks read nothing
			// laid out over a pass's own rows (a grid table, windows, taps).
			g := inputGeom(m, i)
			if tg.Table != nil || tg.Window > 0 || len(tg.Taps) > 0 || passRows(a, 0)+passRows(b, 0) > g.maxSeq {
				t.Logf("the violation does not fit this fixture's passes")
				return
			}
			if err := check(true); err == nil {
				t.Fatal("VIOLATION: the two pictures ran as one key run and the gate saw nothing")
			} else {
				t.Logf("the violation: %v", err)
			}
			violated++
		})
	}
	if ran == 0 || violated == 0 {
		t.Fatalf("%d fixtures ran two pictures and %d carried the violation: the gate proved nothing", ran, violated)
	}
}

// TestBlockPlansAreTheModels holds every block of every input's pass to a
// plan made from the model's config and the block's own facts, not from the
// instance asking: two instances of different contexts plan each such block
// field for field alike. The history's pool (Spec) is left out. A text
// block's plan is the control: the two instances' differ, by their
// contexts, so the comparison sees a plan taken from the instance.
func TestBlockPlansAreTheModels(t *testing.T) {
	type arm struct {
		name string
		open func(*testing.T) *model.Model
	}
	arms := []arm{
		{"synth-qwen2vl", func(t *testing.T) *model.Model { m, _, _ := openQVLPictures(t, "synth-qwen2vl"); return m }},
		{"d1-omni", d1OmniOpen},
	}
	for _, a := range arms {
		t.Run(a.name, func(t *testing.T) {
			m := a.open(t)
			defer m.Close()
			short, long := testInstance(t, m, 32), testInstance(t, m, 64)
			ts, tl := *short.planFor(0), *long.planFor(0)
			ts.Spec, tl.Spec = nil, nil
			if reflect.DeepEqual(ts, tl) {
				t.Fatal("two contexts plan a text block alike: the arm cannot see a plan taken from the instance")
			}
			compared := 0
			for i := range m.Inputs {
				g := inputGeom(m, i)
				for li := g.lo; li < g.hi; li++ {
					got, want := *short.planFor(li), *long.planFor(li)
					got.Spec, want.Spec = nil, nil
					if !reflect.DeepEqual(got, want) {
						t.Fatalf("input %d block %d plans as %+v on one instance and %+v on another", i, li, got, want)
					}
					compared++
				}
			}
			if compared == 0 {
				t.Fatal("no block past the history was compared: the gate proved nothing")
			}
			t.Logf("%d blocks over %d inputs plan alike from two instances", compared, len(m.Inputs))
		})
	}
}

// TestAPictureComposesNothingAtAStepOnACard is the composition rule for a
// picture prompt with every block on the card: the picture's ops and blocks,
// the prompt's text and the tokens after it form no part on the card at a
// step (gpu.Stats.UnformedAtStep), compile nothing there, and ask no device
// the instance runs on for a form; the card formed them when the instance
// was placed. A rows program bound per class is run in each class, one
// picture of each: its call makes only memory. The violation, in a jitllmfault build, is a part formed again
// at a step (TestAPictureFormedAtAStepIsSeen).
func TestAPictureComposesNothingAtAStepOnACard(t *testing.T) {
	ran := 0
	eachPictureOnACard(t, func(t *testing.T, at pictureAtStep) {
		if err := at.run(nil); err != nil {
			t.Error(err)
		}
		ran++
	})
	if ran == 0 {
		nothingRan(t, "no fixture's picture prompt ran on a card: the gate proved nothing")
	}
}

// pictureAtStep is one fixture's picture prompt with every block on one card.
type pictureAtStep struct {
	t *testing.T
	m *model.Model
	// prompts are the picture prompts run, one a class where the rows
	// program is bound per class.
	prompts [][]model.Span
	// ctx is the positions the longest prompt and its tokens take.
	ctx   int
	nb    int
	chain bool
	dev   string
}

// eachPictureOnACard calls f for each stated picture fixture on each card.
func eachPictureOnACard(t *testing.T, f func(*testing.T, pictureAtStep)) {
	img := principlePicture()
	for _, src := range pictureFixtures(t) {
		t.Run(src.name, func(t *testing.T) {
			m, err := model.Open(pairContainer(t, src))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			if m.InputOf(jlm.FrontInputPixels) < 0 {
				t.Skip("the fixture reads no picture")
			}
			var prompts [][]model.Span
			ctx := 1024
			for i, img := range append([]image.Image{img}, classPictures(pixelGraphs(m))...) {
				sp, err := m.PictureSpan(img)
				if err != nil {
					t.Fatal(err)
				}
				// A class whose picture and the words around it are past the
				// model's context is not prompted: no prompt can hold it.
				if n, c := len(sp.Tokens)+inputRows(sp)+64, int(m.Cfg.NCtx); i > 0 && c > 0 && n > c {
					t.Logf("a %v picture needs %d positions and the context is %d: not prompted", img.Bounds().Size(), n, c)
					continue
				}
				t.Logf("a %v picture", img.Bounds().Size())
				ctx = max(ctx, len(sp.Tokens)+inputRows(sp)+64)
				prompts = append(prompts, []model.Span{{Tokens: m.Vocab.Encode("Look at this picture:", true)}, sp, {Tokens: m.Vocab.Encode(" What is in it?", false)}})
			}
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					f(t, pictureAtStep{t: t, m: m, prompts: prompts, ctx: ctx, nb: len(pixelGraphs(m).Blocks), chain: pixelGraphs(m).Chain, dev: dev})
				})
			}
		})
	}
}

// run places the prompt's instance on the card opened with opts, calls arm
// (when not nil) with the card, runs the prompt and four tokens twice, and
// says what the card or a device formed or was asked to form at a step.
func (at pictureAtStep) run(arm func(*gpu.GPU), opts ...gpu.Option) error {
	t, m := at.t, at.m
	gd, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(at.dev), gpu.WithDeviceTune(gpu.TuneOff)}, opts...)...)
	if err != nil || gd == nil {
		noDevice(t, at.dev, err)
	}
	defer gd.Close()
	// The context holds the longest picture prompt and its tokens.
	s := testInstance(t, m, at.ctx)
	defer s.Close()
	if err := s.SetDeviceLayers(gd, -1); err != nil {
		t.Fatalf("%v (%s)", err, gd.Err())
	}
	if on := rangeOn(s, inputOf(s, jlm.FrontInputPixels)); on != at.nb || s.GPULayers() != m.Cfg.NLayer {
		t.Fatalf("%d of the picture's %d blocks and %d of %d text blocks on %s: %s", on, at.nb, s.GPULayers(), m.Cfg.NLayer, at.dev, gd.Err())
	}
	f0, k0 := gd.Stats().UnformedAtStep, cardComposed(gd)
	if k0[0] == 0 || k0[1] == 0 {
		t.Fatalf("the placement formed %d requests and compiled %d parts: the count sees no composition", k0[0], k0[1])
	}
	asks := map[string]int64{nn.CPU: s.Account(nn.CPU).Asks}
	for _, d := range s.Locations() {
		if d != "" && d != nn.CPU {
			asks[d] = s.Account(d).Asks
		}
	}
	if arm != nil {
		arm(gd)
	}
	for _, spans := range at.prompts {
		for range 2 {
			s.Reset()
			lg, err := s.PrefillMixed(spans...)
			if err != nil {
				t.Fatalf("%v (%s)", err, gd.Err())
			}
			for range 4 {
				if lg, err = s.Forward(Greedy(lg)); err != nil {
					t.Fatal(err)
				}
			}
		}
	}
	// A picture whose blocks are chained runs each as its own rows form,
	// and no key run.
	if !at.chain && s.ops.keyRuns == 0 {
		t.Fatal("no pass ran over the picture's rows: the gate saw no picture")
	}
	stepAsks := map[string]int64{}
	for d, a := range asks {
		stepAsks[d] = s.Account(d).Asks - a
	}
	now := cardComposed(gd)
	t.Logf("%s: the placement formed %d requests and compiled %d parts; %d picture prompts' steps formed %d parts, %d requests, compiled %d, and asked %v",
		at.dev, k0[0], k0[1], len(at.prompts), gd.Stats().UnformedAtStep-f0, now[0]-k0[0], now[1]-k0[1], stepAsks)
	var errs []error
	if n := gd.Stats().UnformedAtStep - f0; n != 0 {
		errs = append(errs, fmt.Errorf("the card formed %d parts at a picture prompt's step (%v)", n, gd.Stats().UnformedAtStepParts))
	}
	if now != k0 {
		errs = append(errs, fmt.Errorf("a picture prompt and its tokens: the card's composer formed %d requests and compiled %d parts (%s)", now[0]-k0[0], now[1]-k0[1], gd.Err()))
	}
	for d, a := range asks {
		if n := s.Account(d).Asks - a; n != 0 {
			errs = append(errs, fmt.Errorf("a picture prompt and its tokens asked %s for %d forms", d, n))
		}
	}
	return errors.Join(errs...)
}

// inputRows is the positions span sp's input writes, none for a span of
// tokens or rows.
func inputRows(sp model.Span) int {
	if sp.Input == nil {
		return 0
	}
	return sp.Input.Rows
}

// classPictures is a picture of each class a rows program bound per class
// encodes in (model.InputGraphs.ClassHeads), the largest square the class
// holds, in 32-pixel steps: none where the program is one.
func classPictures(tg *model.InputGraphs) []image.Image {
	if len(tg.ClassHeads) == 0 {
		return nil
	}
	var out []image.Image
	seen := map[int]bool{}
	for _, cl := range tg.Classes {
		side := min(cl.Pic.PicW, cl.Pic.PicH, int(math.Sqrt(float64(cl.Pic.Area())))) / 32 * 32
		if side == 0 {
			continue
		}
		w, h := side, side
		c := 0
		for c < len(tg.Classes)-1 && !tg.Classes[c].Pic.Holds(w, h) {
			c++
		}
		if seen[c] {
			continue
		}
		seen[c] = true
		img := image.NewRGBA(image.Rect(0, 0, w, h))
		for y := range h {
			for x := range w {
				img.Set(x, y, color.RGBA{uint8(x * 255 / w), uint8(y * 255 / h), uint8((x + y) % 256), 255})
			}
		}
		out = append(out, img)
	}
	return out
}
