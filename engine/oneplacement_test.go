package engine

import (
	"fmt"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// placeRecorder is a device that takes every block and every part over rows
// it is offered, and the head unless it refuses heads, and records each
// offer: the placements (BeginPlacement) and the blocks offered in and out
// of one, each form of a block over its own rows as that block, the block
// each other part was offered with, and the heads asked in and out of one.
type placeRecorder struct {
	unifiedFake
	forms            map[*graph.Graph]bool
	open, placements int
	offers, outside  map[int]int
	parts            map[*graph.Graph]int
	formed, released int
	refuseHead       bool
	heads, headsOut  int
}

func newPlaceRecorder(m *model.Model) *placeRecorder {
	d := &placeRecorder{unifiedFake: unifiedFake{held: map[int]bool{}}, forms: map[*graph.Graph]bool{},
		offers: map[int]int{}, outside: map[int]int{}, parts: map[*graph.Graph]int{}}
	for i := range m.Inputs {
		if tg := m.Inputs[i]; tg != nil && tg.Chain {
			for _, g := range tg.Blocks {
				d.forms[g] = true
			}
		}
	}
	return d
}

func (d *placeRecorder) BeginPlacement() { d.open++; d.placements++ }
func (d *placeRecorder) EndPlacement()   { d.open-- }

func (d *placeRecorder) offer(li int) {
	if d.open == 0 {
		d.outside[li]++
	}
	d.offers[li]++
}

func (d *placeRecorder) PrepLayer(li int, p *nn.LayerPlan, w *nn.LayerWeights) bool {
	d.offer(li)
	return d.unifiedFake.PrepLayer(li, p, w)
}

func (d *placeRecorder) PrepHead(*nn.Head) bool {
	d.heads++
	if d.open == 0 {
		d.headsOut++
	}
	return !d.refuseHead
}

func (d *placeRecorder) PrepRows(p *nn.RowsPart) bool {
	if d.forms[p.Graph] {
		d.offer(p.Block)
	} else {
		d.parts[p.Graph] = p.Block
	}
	d.formed++
	return true
}

// RunRows runs nothing: the gates attach and move, and run no call here.
func (d *placeRecorder) RunRows(*nn.RowsPart, int, []uint32, []uint32, []uint32, []float32, ...[]float32) bool {
	return false
}

func (d *placeRecorder) ReleaseRows(*nn.RowsPart) { d.released++ }

// onePlacement is why d's record is not one placement offering every one
// of the model's n blocks once, and the head inside it, nil where it is.
func onePlacement(d *placeRecorder, n int, head bool) error {
	if err := inOnePlacement(d, n, head); err != nil {
		return err
	}
	for li := range n {
		if d.offers[li] != 1 {
			return fmt.Errorf("block %d was offered %d times", li, d.offers[li])
		}
	}
	return nil
}

// inOnePlacement is why d's record is not one placement offering each of
// the model's n blocks and asking the head where it has one, nothing
// outside it, nil where it is.
func inOnePlacement(d *placeRecorder, n int, head bool) error {
	if d.placements != 1 {
		return fmt.Errorf("the attach made %d placements", d.placements)
	}
	for li := range n {
		if d.offers[li] == 0 || d.outside[li] != 0 {
			return fmt.Errorf("block %d was offered %d time(s), %d outside the placement", li, d.offers[li], d.outside[li])
		}
	}
	if len(d.offers) != n {
		return fmt.Errorf("%d blocks offered of the model's %d", len(d.offers), n)
	}
	if head && d.heads == 0 || d.headsOut != 0 {
		return fmt.Errorf("the head was asked %d time(s), %d outside the placement", d.heads, d.headsOut)
	}
	return nil
}

// placementModels are the models with blocks past their own the gates
// place: a picture's blocks, a chained clip's and a chained denoiser's
// (each block a form over its own rows), and a picture's with taps.
func placementModels() []struct {
	name string
	open func(*testing.T) (*model.Model, []Option)
} {
	qvl := func(name string) func(*testing.T) (*model.Model, []Option) {
		return func(t *testing.T) (*model.Model, []Option) {
			m, _, opts := openQVLPictures(t, name)
			return m, opts
		}
	}
	return []struct {
		name string
		open func(*testing.T) (*model.Model, []Option)
	}{
		{"synth-qwen2vl", qvl("synth-qwen2vl")},
		{"synth-qwen3vl", qvl("synth-qwen3vl")},
		{"d1-omni", func(t *testing.T) (*model.Model, []Option) { return d1OmniOpen(t), nil }},
		{"kimodo", func(t *testing.T) (*model.Model, []Option) {
			m, err := model.Open(kimodoMotion(t))
			if err != nil {
				t.Fatal(err)
			}
			return m, nil
		}},
	}
}

// TestEveryBlockIsPlacedOnce attaches an instance of each model with blocks
// past its own to a device that takes everything, and holds the attach to
// one placement offering every block of the model once: its own, a
// picture's, a clip's and a denoiser's, each chained block as the form it
// runs as, and the head inside it. A head the device refuses is settled in
// the same placement, the blocks it displaced offered again there. The
// violation is a second placement -- the model's own blocks placed first
// and every block after, as the blocks an input's rows cross once were placed apart -- which
// the gate must refuse.
func TestEveryBlockIsPlacedOnce(t *testing.T) {
	for _, a := range placementModels() {
		t.Run(a.name, func(t *testing.T) {
			m, opts := a.open(t)
			defer m.Close()
			n := len(m.Layers)
			if n <= m.Cfg.NLayer {
				t.Fatalf("%s has no block past its own %d: the gate proves nothing", a.name, m.Cfg.NLayer)
			}
			s := testInstance(t, m, 64, opts...)
			defer s.Close()
			d := newPlaceRecorder(m)
			if err := s.SetDeviceLayers(d, -1); err != nil {
				t.Fatal(err)
			}
			head := s.outW.Data != nil
			if err := onePlacement(d, n, head); err != nil {
				t.Fatal(err)
			}
			t.Logf("one placement offered each of %d blocks once (%d forms over their own rows) and the head", n, len(d.forms))

			if head {
				// A head the device refuses is settled inside the placement: the
				// blocks it displaces go home and are offered again in it, and
				// every block ends on the device.
				h := testInstance(t, m, 64, opts...)
				defer h.Close()
				dh := newPlaceRecorder(m)
				dh.refuseHead = true
				if err := h.SetDeviceLayers(dh, -1); err != nil {
					t.Fatal(err)
				}
				if err := inOnePlacement(dh, n, true); err != nil {
					t.Fatalf("a refused head: %v", err)
				}
				for li := h.lo; li < h.blockTop(); li++ {
					if !onDevice(h, li) {
						t.Fatalf("a refused head left block %d off the device", li)
					}
				}
				again := 0
				for li := range n {
					again += dh.offers[li] - 1
				}
				if again == 0 {
					t.Fatal("a refused head displaced no block: the trade inside the placement never ran")
				}
				t.Logf("a refused head asked %d time(s) in the one placement, %d offers of the blocks it displaced", dh.heads, again)
			}

			v := testInstance(t, m, 64, opts...)
			defer v.Close()
			dv := newPlaceRecorder(m)
			if err := v.SetDeviceLayers(dv, m.Cfg.NLayer); err != nil {
				t.Fatal(err)
			}
			if err := v.SetDeviceLayers(dv, -1); err != nil {
				t.Fatal(err)
			}
			if err := onePlacement(dv, n, head); err == nil {
				t.Fatalf("the violation's %d placements passed the gate", dv.placements)
			} else {
				t.Logf("violation: %v", err)
			}
		})
	}
}

// partsWithTheirBlocks is why instance s's parts over rows are not each on
// the card holding the block it feeds or reads -- formed there where forms
// says that card forms it, and on no card its block is not on -- nil where
// they are, with how many are on a card.
func partsWithTheirBlocks(s *Instance, forms func(*rowsCard) bool) (int, error) {
	on := 0
	for k := range s.rowParts {
		c := &s.rowParts[k]
		if c.self {
			continue
		}
		at, there := s.cardAt(c)
		formed := s.rowsCardOf(k) != nil
		switch {
		case there && forms(c) && !formed:
			return on, fmt.Errorf("part %d reads block %d on a card and runs on the CPU device", k, c.block)
		case !there && c.part != nil:
			return on, fmt.Errorf("part %d is held on a card its block %d is not on", k, c.block)
		case formed && at != "" && c.part.On != at:
			return on, fmt.Errorf("part %d is on %s and its block %d on %s", k, c.part.On, c.block, at)
		case formed && c.part.Block != c.block:
			return on, fmt.Errorf("part %d was formed for block %d, and goes with block %d", k, c.part.Block, c.block)
		}
		if formed {
			on++
		}
	}
	return on, nil
}

// lastRunBlock is the last block of the model's runs: what the head of the
// last run reads.
func lastRunBlock(s *Instance) int { return s.blockTop() - 1 }

// TestAPartGoesWithTheBlockItReads places every block of each model with
// blocks past its own on a device, and holds each of its parts over rows --
// an entry and its bands, which feed a run's first block, a head and each
// tap, which read a block -- to the device holding that block: formed
// there with every block placed, the head let go to the CPU device when
// the last block moves there and formed again when it comes back. On a
// card, its head and taps run there and the rows they give match the CPU
// device's; an entry over an input's words is declined there by name. The
// violation is the parts pinned to the CPU device's lanes, every block on
// the card.
func TestAPartGoesWithTheBlockItReads(t *testing.T) {
	all := func(*rowsCard) bool { return true }
	for _, a := range placementModels() {
		t.Run(a.name, func(t *testing.T) {
			m, opts := a.open(t)
			defer m.Close()
			s := testInstance(t, m, 64, opts...)
			defer s.Close()
			d := newPlaceRecorder(m)
			if err := s.SetDeviceLayers(d, -1); err != nil {
				t.Fatal(err)
			}
			if len(s.rowParts) == 0 {
				t.Fatal("the instance plans no part over rows: the gate proves nothing")
			}
			on, err := partsWithTheirBlocks(s, all)
			if err != nil {
				t.Fatal(err)
			}
			if on == 0 {
				t.Fatal("no part over rows went to the device: the gate proves nothing")
			}
			last := lastRunBlock(s)
			if err := s.SetDeviceLayers(d, last-s.lo); err != nil {
				t.Fatal(err)
			}
			if onDevice(s, last) {
				t.Fatalf("block %d stayed on the device past the placement's last", last)
			}
			off, err := partsWithTheirBlocks(s, all)
			if err != nil {
				t.Fatalf("block %d moved to the CPU device: %v", last, err)
			}
			if off >= on {
				t.Fatalf("%d parts on the device with block %d moved off it, %d with it there: none followed it", off, last, on)
			}
			if err := s.SetDeviceLayers(d, -1); err != nil {
				t.Fatal(err)
			}
			if back, err := partsWithTheirBlocks(s, all); err != nil || back != on {
				t.Fatalf("block %d back on the device: %d parts on it, %d before (%v)", last, back, on, err)
			}
			t.Logf("%d parts over rows on the device with every block, %d with block %d on the CPU device", on, off, last)

			// The parts let go to the CPU device's lanes, every block staying
			// on the card: a chained block's own form is the block, and stays.
			for k := range s.rowParts {
				if !s.rowParts[k].self {
					s.releaseRows(k)
				}
			}
			if _, err := partsWithTheirBlocks(s, all); err == nil {
				t.Fatal("the violation's parts on the CPU device's lanes passed the gate")
			} else {
				t.Logf("violation: %v", err)
			}
		})
	}
	t.Run("card", func(t *testing.T) {
		m, gold, opts := openQVLPictures(t, "synth-qwen3vl")
		defer m.Close()
		img := rgbPicture(gold.Image.RGB, gold.Image.W, gold.Image.H)
		host := testInstance(t, m, 64, opts...)
		want, wantTaps, err := testEncodePictureTaps(host, img)
		want, wantTaps = slices.Clone(want), slices.Clone(wantTaps)
		host.Close()
		if err != nil {
			t.Fatal(err)
		}
		// A card forms a part that reads rows a call hands it.
		rows := func(c *rowsCard) bool { return len(c.graph.In) > 0 }
		for _, dev := range stepDevices() {
			t.Run(dev, func(t *testing.T) {
				g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
				if err != nil || g == nil {
					noDevice(t, dev, err)
				}
				defer g.Close()
				s := testInstance(t, m, 64, opts...)
				defer s.Close()
				s.SetDeviceFallback(false)
				if err := s.SetDeviceLayers(g, -1); err != nil {
					t.Fatalf("%v (%s)", err, g.Err())
				}
				tr := inputOf(s, jlm.FrontInputPixels)
				if n := placedBlocks(s, tr); n != len(tr.graphs.Blocks) {
					t.Fatalf("%d of the picture's %d blocks on %s: %s", n, len(tr.graphs.Blocks), dev, g.Err())
				}
				encode := func(when string, onCard int) {
					t.Helper()
					on, err := partsWithTheirBlocks(s, rows)
					if err != nil {
						t.Fatalf("%s: %v", when, err)
					}
					if got := partsOnCard(s, tr); got != onCard {
						t.Fatalf("%s: %d of the head and %d taps on %s, want %d (declined %v)", when, got, len(tr.tapAt), dev, onCard, s.declines)
					}
					got, taps, err := testEncodePictureTaps(s, img)
					if err != nil {
						t.Fatalf("%s: %v (%s)", when, err, g.Err())
					}
					e, _ := nmseOf(got, want)
					te, _ := nmseOf(taps, wantTaps)
					t.Logf("%s on %s: %d parts on the card; rows at NMSE %.3e, taps %.3e from the CPU device's", when, dev, on, e, te)
					if !(e < 1e-3) || !(te < 1e-3) || len(taps) != len(wantTaps) {
						t.Fatalf("%s on %s: rows at NMSE %.3e and taps at %.3e from the CPU device's", when, dev, e, te)
					}
				}
				if len(tr.tapAt) == 0 {
					t.Fatal("the picture's run states no tap: the gate holds only its head")
				}
				every, last := 1+len(tr.tapAt), lastRunBlock(s)
				left := 0
				for _, k := range headAndTaps(tr) {
					if s.rowParts[k].block != last {
						left++
					}
				}
				encode("every block on the card", every)
				at, _ := s.DeviceOf(last)
				if _, err := s.MoveBlocks(last, last+1, nn.CPU); err != nil {
					t.Fatal(err)
				}
				encode(fmt.Sprintf("block %d on the CPU device", last), left)
				if mv, err := s.MoveBlocks(last, last+1, at); err != nil || !s.devAt(last) {
					t.Fatalf("block %d back to %s: %v (declined %v)", last, at, err, mv.Declined)
				}
				encode("every block back on the card", every)
				s.releaseAllRows()
				if _, err := partsWithTheirBlocks(s, rows); err == nil {
					t.Fatal("the violation's parts on the CPU device's lanes passed the gate")
				} else {
					t.Logf("violation: %v", err)
				}
			})
		}
	})
}
