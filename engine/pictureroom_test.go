package engine

import (
	"context"
	"errors"
	"image"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// TestAPictureTheCardCannotHoldRuns places HunyuanOCR's picture input on each
// device and encodes a picture wider than the set the placement built, on
// cards with less room than a whole set at the picture's width takes. Each
// arm is held to the CPU device's rows:
//
//   - room for every block and the set's growth: the picture runs whole on
//     the card (the control);
//   - room for every block and half the blocks' growth: the set takes the
//     picture in row chunks (nn.RowChunker), every block still on the card.
//     The half is of the blocks' own growth, the picture's less what the head
//     over the blocks' rows makes at its call (most of it its output's grid,
//     stated at the most rows a picture merges to, whatever the picture).
//     Warming the head first would reserve nothing: what the rows calls hold
//     between calls goes back to the card when a block wants the room
//     (giveRowsCalls), so the blocks would find the head's buffers too and
//     run whole. The head runs after them and, finding no room, declines to
//     the CPU device; the rows are held either way;
//   - past a head warmed by a smaller picture, its own class's, the room
//     short of the blocks' growth by half what that head holds: the blocks
//     take the head's buffers back and run the picture whole;
//   - the text blocks on the card too, the budget at what the card holds past
//     a picture: a second session's prompt takes its history's room from the
//     head's call buffers, and no block leaves the card or pages out.
//
// A picture's call under the room arms composes nothing: the card's asks
// (Instance.Account) and its parts asked unformed at a step stay as the
// placement left them.
//   - room for every block and no more once the placement has formed the
//     picture's widths whole (another model or process took the rest): picture input
//     blocks go to the CPU device before the picture's first block runs, and
//     the rest run on the card;
//   - the same with relocation off: the picture is refused for room
//     (ErrNoRoom), naming room and what to set.
func TestAPictureTheCardCannotHoldRuns(t *testing.T) {
	text, proj := testmodels.Path("hunyuanvl/HunyuanOCR-Q8_0.gguf"), testmodels.Path("hunyuanvl/mmproj-HunyuanOCR-Q8_0.gguf")
	if !sourcePresent(text, proj) {
		testmodels.Missing(t, "MODEL MISSING: %s and %s (see docs/testing.md) -- this gate proved nothing", text, proj)
	}
	m, err := model.Open(jlmOfPair(t, text, proj))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	const w, h = 640, 320
	rgb := make([]byte, 3*w*h)
	for i := range rgb {
		rgb[i] = byte(i*37 + i/97*11)
	}
	img := rgbPicture(rgb, w, h)
	const sw, sh = 320, 320
	small := rgbPicture(rgb[:3*sw*sh], sw, sh)
	host := testInstance(t, m, 64)
	want, err := testEncodePicture(host, img)
	if err != nil {
		t.Fatal(err)
	}
	want = slices.Clone(want)
	host.Close()
	nb := len(pixelGraphs(m).Blocks)
	// A refusal's note on what the front end does not state reads a picture input
	// block as the picture input's, not as a text block past the model.
	if u, err := m.UncoveredAt(m.HistoryBlocks() + nb - 1); u != model.Covered || err != nil {
		t.Fatalf("the picture input's last block reads as %v, %v; want covered", u, err)
	}
	sq, _ := squareOf(t, pixelGraphs(m), w, h, 0)
	rows := pixelGraphs(m).Lead + sq.Gw*sq.Gh + pixelGraphs(m).Tail
	ssq, _ := squareOf(t, pixelGraphs(m), sw, sh, 0)
	smallRows := pixelGraphs(m).Lead + ssq.Gw*ssq.Gh + pixelGraphs(m).Tail
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			// place opens dev with budget bytes (0: the card's) and places
			// every block a picture runs through on it.
			place := func(budget uint64) (*gpu.GPU, *Instance) {
				t.Helper()
				opts := []gpu.Option{gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff)}
				if budget > 0 {
					opts = append(opts, gpu.WithBudget(sched.Bytes(budget)))
				}
				d, err := openGPU(t, opts...)
				if err != nil || d == nil {
					noDevice(t, dev, err)
				}
				s := testInstance(t, m, 64)
				s.SetDeviceFallback(false)
				if err := readyOf(s, jlm.FrontInputPixels); err != nil {
					t.Fatal(err)
				}
				if err := placeRangeOn(s, jlm.FrontInputPixels, d, devName(dev), nb); err != nil {
					t.Fatal(err)
				}
				if n := rangeOn(s, inputOf(s, jlm.FrontInputPixels)); n != nb {
					t.Fatalf("%d of the picture input's %d blocks placed on %s with a budget of %d: %s", n, nb, dev, budget, d.Err())
				}
				return d, s
			}
			// held holds an encode's rows to the CPU device's.
			held := func(arm string, got []float32) {
				t.Helper()
				e, worst := nmseOf(got, want)
				t.Logf("%s, %s: NMSE %.3e, max|d| %.3g from the CPU device's rows", dev, arm, e, worst)
				if math.IsNaN(e) || e > 1e-3 {
					t.Fatalf("%s on %s: the picture's rows sit at NMSE %.3e from the CPU device's", arm, dev, e)
				}
			}

			// sealed is the card's asks and parts asked unformed at a step,
			// read again by the func it returns: a call that moves either
			// composed.
			sealed := func(d *gpu.GPU, s *Instance) func(string) {
				a0, u0 := s.Account(devName(dev)).Asks, d.Stats().UnformedAtStep
				return func(arm string) {
					t.Helper()
					a, u := s.Account(devName(dev)).Asks, d.Stats().UnformedAtStep
					t.Logf("%s, %s: the picture's call asked %d forms, %d parts unformed at a step (%d placed)", dev, arm, a-a0, u, u0)
					if a != a0 || u != 0 {
						t.Fatalf("%s on %s: the picture's call asked %d forms and %d parts unformed at a step; want none", arm, dev, a-a0, u)
					}
				}
			}
			// tight leaves d a megabyte past what it holds.
			tight := func(d *gpu.GPU) {
				t.Helper()
				if _, err := d.SetBudget(d.Stats().BudgetUsed + 1<<20); err != nil {
					t.Fatal(err)
				}
			}
			d, s := place(0)
			st := d.Stats()
			used, first := st.BudgetUsed, st.RowsBuilt
			if c := &s.rowParts[inputOf(s, jlm.FrontInputPixels).headAt]; c.part == nil {
				t.Fatalf("%s: the head over the blocks' rows is not formed on the card its last block is on: %s", dev, d.Err())
			}
			got, err := testEncodePicture(s, img)
			if err != nil {
				t.Fatal(err)
			}
			held("whole on the card", got)
			// The parts over rows make their calls' buffers at the width a
			// picture takes, at its call: the placement holds none at the
			// largest width a picture could take.
			called := d.Stats()
			t.Logf("%s: the parts over rows hold %d bytes placed and %d after the picture; scratch %d, arena %d placed",
				dev, st.RowsBytes, called.RowsBytes, st.ScratchBytes, st.ComposedArena)
			if 4*st.RowsBytes > called.RowsBytes {
				t.Fatalf("%s: the parts over rows hold %d bytes at the placement and %d after a %d-row picture: "+
					"the placement made their buffers at the largest width, not the picture's", dev, st.RowsBytes, called.RowsBytes, rows)
			}
			// A card that holds the head and the blocks keeps the call's
			// buffers from one picture to the next: none is given back to be
			// remade.
			if _, err := testEncodePicture(s, img); err != nil {
				t.Fatal(err)
			}
			if n := d.Stats().RowsCallsGiven; n != 0 {
				t.Fatalf("%s: a card holding the head and the blocks gave the rows calls' buffers back %d times over two pictures", dev, n)
			}
			grown := called.BudgetUsed - used
			s.Close()
			d.Close()
			if rows <= first || grown == 0 {
				t.Fatalf("a picture of %d rows over a set built for %d grew the budget by %d bytes: no wider than the set, this gate proves nothing",
					rows, first, grown)
			}
			t.Logf("%s: %d blocks a picture runs through, a set of %d rows placed in %d bytes, a %d-row picture grows it by %d", dev, nb, first, used, rows, grown)

			blocks := grown - (called.RowsBytes - st.RowsBytes)
			t.Logf("%s: the head's call holds %d bytes; the blocks' growth is %d", dev, called.RowsBytes-st.RowsBytes, blocks)
			d, s = place(used + blocks/2)
			asked := sealed(d, s)
			got, err = testEncodePicture(s, img)
			asked("half the blocks' growth")
			if err != nil {
				t.Fatalf("half the set's growth on %s: %v", dev, err)
			}
			held("row-chunked", got)
			if st := d.Stats(); st.ChunkedSets == 0 || st.ChunkedPhases == 0 || rangeOn(s, inputOf(s, jlm.FrontInputPixels)) != nb {
				t.Fatalf("half the set's growth on %s: %d chunked sets, %d phase calls, %d of %d blocks on the card; "+
					"want the picture row-chunked with every block on the card", dev, st.ChunkedSets, st.ChunkedPhases, rangeOn(s, inputOf(s, jlm.FrontInputPixels)), nb)
			}
			s.Close()
			d.Close()

			if smallRows > first {
				t.Fatalf("the warming picture is %d rows, past the set's %d", smallRows, first)
			}
			d, s = place(0)
			if _, err := testEncodePicture(s, small); err != nil {
				t.Fatal(err)
			}
			warm := d.Stats()
			// The smaller picture warms its own class's head (one form per
			// class). The room is the blocks' growth less half of what that
			// head holds: the blocks run whole only by taking the head's
			// buffers back.
			if 4*warm.RowsBytes < blocks {
				t.Fatalf("VIOLATION: a warm head of %d bytes is under a quarter of the blocks' growth of %d on %s, so this arm proves nothing",
					warm.RowsBytes, blocks, dev)
			}
			if _, err := d.SetBudget(warm.BudgetUsed + blocks - warm.RowsBytes/2); err != nil {
				t.Fatal(err)
			}
			asked = sealed(d, s)
			got, err = testEncodePicture(s, img)
			asked("past a warm head")
			if err != nil {
				t.Fatalf("a warm head and half the blocks' growth on %s: %v", dev, err)
			}
			held("past a warm head", got)
			st = d.Stats()
			t.Logf("%s: a warm head held %d bytes of call buffers; past it the picture ran in %d chunked sets, the rows calls holding %d after",
				dev, warm.RowsBytes, st.ChunkedSets, st.RowsBytes)
			if st.RowsCallsGiven == warm.RowsCallsGiven {
				t.Fatalf("a warm head of %d bytes on %s: the rows calls' buffers were never given back, so the blocks did not take them", warm.RowsBytes, dev)
			}
			if st.ChunkedSets != 0 || rangeOn(s, inputOf(s, jlm.FrontInputPixels)) != nb {
				t.Fatalf("a warm head of %d bytes and half the blocks' growth on %s: %d chunked sets, %d of %d blocks on the card; "+
					"want the head's buffers given to the blocks and the picture whole", warm.RowsBytes, dev, st.ChunkedSets, rangeOn(s, inputOf(s, jlm.FrontInputPixels)), nb)
			}
			s.Close()
			d.Close()

			kvGivesTheHeadsRoom(t, m, dev, img, nb)

			d, s = place(0)
			tight(d)
			got, err = testEncodePicture(s, img)
			if err != nil {
				t.Fatalf("no room for the set's growth on %s: %v", dev, err)
			}
			held("blocks moved to the CPU device", got)
			rt := inputOf(s, jlm.FrontInputPixels)
			if on := rangeOn(s, rt); on == nb || on == 0 || s.Relocations() == 0 || s.Evacuations().Declined != 0 {
				t.Fatalf("no room for the set's growth on %s: %d of %d blocks on the card, %d relocated, %d declined; "+
					"want some moved to the CPU device before the picture and none declined", dev, on, nb, s.Relocations(), s.Evacuations().Declined)
			}
			t.Logf("%s: %d of %d blocks a picture runs through moved to the CPU device for the picture's room", dev, s.Relocations(), nb)
			s.Close()
			d.Close()

			d, s = place(0)
			tight(d)
			defer d.Close()
			defer s.Close()
			s.SetRelocate(false)
			_, err = testEncodePicture(s, img)
			switch {
			case err == nil:
				t.Fatalf("no room for the set's growth on %s and relocation off: the picture encoded", dev)
			case !errors.Is(err, ErrNoRoom) || !strings.Contains(err.Error(), "relocation is off"):
				t.Fatalf("no room for the set's growth on %s and relocation off: %v; want a refusal for room naming relocation", dev, err)
			case strings.Contains(err.Error(), "the front end"):
				t.Fatalf("a refusal for room on %s calls the block's graph unverified: %v", dev, err)
			}
			t.Logf("%s, relocation off: %v", dev, err)
		})
	}
}

// kvGivesTheHeadsRoom places every block of m on dev, encodes img, and
// leaves the card a megabyte past what it then holds: sessions' prompts,
// opened one after another and each holding its history, take the room the
// head's call buffers hold once the instance's own pages are used, and no
// block leaves the card or pages out.
func kvGivesTheHeadsRoom(t *testing.T, m *model.Model, dev string, img image.Image, nb int) {
	t.Helper()
	d, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || d == nil {
		noDevice(t, dev, err)
	}
	defer d.Close()
	const ctxLen = 1024
	s := testInstance(t, m, ctxLen)
	defer s.Close()
	s.SetDeviceFallback(false)
	if err := readyOf(s, jlm.FrontInputPixels); err != nil {
		t.Fatal(err)
	}
	if err := placeRangeOn(s, jlm.FrontInputPixels, d, devName(dev), nb); err != nil {
		t.Fatal(err)
	}
	text := m.HistoryBlocks()
	s.SetGPULayers(text)
	on := func() int {
		k := 0
		for li := range text {
			if _, ok := s.DeviceOf(li); ok {
				k++
			}
		}
		return k + rangeOn(s, inputOf(s, jlm.FrontInputPixels))
	}
	if n := on(); n != text+nb {
		t.Fatalf("%d of the model's %d blocks placed on %s: %s", n, text+nb, dev, d.Err())
	}
	if _, err := testEncodePicture(s, img); err != nil {
		t.Fatal(err)
	}
	pic := d.Stats()
	if pic.RowsBytes < 64<<20 {
		t.Fatalf("%s: the head's call holds %d bytes after the picture; this arm needs its room to matter", dev, pic.RowsBytes)
	}
	if _, err := d.SetBudget(pic.BudgetUsed + 1<<20); err != nil {
		t.Fatal(err)
	}
	pool := NewPool()
	if err := pool.Serve(s, 0); err != nil {
		t.Fatal(err)
	}
	defer pool.Unserve(s)
	ids := m.Vocab.Encode("The river runs past the old mill, under the stone bridge and on to the sea. ", true)
	prompt := make([]int32, 0, ctxLen-8)
	for len(prompt)+len(ids) < ctxLen-8 {
		prompt = append(prompt, ids...)
	}
	// Sessions open one after another, each holding its history, until one
	// takes the head's room: the instance's own pages hold the first few.
	st := pic
	n := 0
	for ; n < 12 && st.RowsBytes >= pic.RowsBytes; n++ {
		sess, err := pool.NewSession(ctxLen)
		if err != nil {
			t.Fatal(err)
		}
		defer sess.Close()
		if err := sess.Run(context.Background(), PhasePrefill, func(in *Instance) error {
			_, err := in.Prefill(prompt)
			return err
		}); err != nil {
			t.Fatalf("%s: session %d's %d-token prompt past a picture: %v", dev, n+1, len(prompt), err)
		}
		st = d.Stats()
	}
	t.Logf("%s: past the picture the head's call held %d bytes and the history %d; after %d sessions of %d tokens %d and %d, %d of %d blocks on the card, %d page-outs",
		dev, pic.RowsBytes, pic.KVBytes, n, len(prompt), st.RowsBytes, st.KVBytes, on(), text+nb, st.PageOuts-pic.PageOuts)
	if st.KVBytes <= pic.KVBytes+1<<20 || st.RowsBytes >= pic.RowsBytes || on() != text+nb || st.PageOuts != pic.PageOuts || s.Relocations() != 0 {
		t.Fatalf("%s: %d sessions' history past a picture: %d bytes of it on the card (%d before), the head's call %d (%d before), "+
			"%d of %d blocks on the card, %d page-outs, %d relocations; want a session's history in the head's room and every block where it was",
			dev, n, st.KVBytes, pic.KVBytes, st.RowsBytes, pic.RowsBytes, on(), text+nb, st.PageOuts-pic.PageOuts, s.Relocations())
	}
}
