package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
)

// placedBlocks is how many of run tr's blocks sit on a device.
func placedBlocks(s *Instance, tr *rowsEntry) int {
	if tr == nil {
		return -1
	}
	lo, hi := spanRange(s, tr)
	n := 0
	for li := lo; li < hi; li++ {
		if onDevice(s, li) {
			n++
		}
	}
	return n
}

// TestEveryBlockMovesWithTheInstance places a model's instance on a card
// (SetDeviceLayers) and counts each of the blocks its inputs' rows cross on it: every block
// the picture, the clip and the denoiser's rows run through moves, like any
// block that keeps a history.
//
// There is no cap of their own to pass: the blocks compete for the
// device's budget through the one offer path, so what moves is what the
// device had room for and nothing else. A cap would have been a second
// placement knob for one kind of block, which is the shape this removes.
func TestEveryBlockMovesWithTheInstance(t *testing.T) {
	type arm struct {
		name string
		open func(*testing.T) (*model.Model, []Option)
	}
	arms := []arm{
		{"synth-qwen2vl", func(t *testing.T) (*model.Model, []Option) {
			m, _, opts := openQVLPictures(t, "synth-qwen2vl")
			return m, opts
		}},
		{"d1-omni", func(t *testing.T) (*model.Model, []Option) { return d1OmniOpen(t), nil }},
		{"kimodo", func(t *testing.T) (*model.Model, []Option) {
			m, err := model.Open(kimodoMotion(t))
			if err != nil {
				t.Fatal(err)
			}
			return m, nil
		}},
	}
	for _, a := range arms {
		t.Run(a.name, func(t *testing.T) {
			m, opts := a.open(t)
			defer m.Close()
			for _, dev := range stepDevices() {
				t.Run(dev, func(t *testing.T) {
					gd, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
					if err != nil || gd == nil {
						noDevice(t, dev, err)
					}
					defer gd.Close()
					sizes := map[string]int{"picture input": 0, "audio": 0, "motion": 0}
					if pixelGraphs(m) != nil {
						sizes["picture input"] = len(pixelGraphs(m).Blocks)
					}
					if pcmGraphs(m) != nil {
						sizes["audio"] = len(pcmGraphs(m).Blocks)
					}
					if rowsGraphs(m) != nil {
						sizes["motion"] = len(rowsGraphs(m).Blocks)
					}
					{
						s := testInstance(t, m, 64, opts...)
						if err := s.SetDeviceLayers(gd, -1); err != nil {
							s.Close()
							t.Fatalf("%v (%s)", err, gd.Err())
						}
						got := map[string]int{"picture input": placedBlocks(s, inputOf(s, jlm.FrontInputPixels)), "audio": placedBlocks(s, inputOf(s, jlm.FrontInputSamples))}
						got["motion"] = -1
						own := 0
						for _, r := range s.blockRoutes[:m.Cfg.NLayer] {
							if r == routeView {
								own++
							}
						}
						if n := s.GPULayers(); n != own {
							s.Close()
							t.Fatalf("the instance counts %d blocks on %s, and %d of its own %d are there: the blocks an input's rows cross are counted in its call (frame [%d, %d) of %d routes; %v)",
								n, dev, own, m.Cfg.NLayer, s.lo, s.hi, len(s.blockRoutes), gd.Err())
						}
						if r := inputOf(s, jlm.FrontInputRows); r != nil && r.steps != nil {
							got["motion"] = placedBlocks(s, r)
						}
						s.Close()
						ran := 0
						for k, n := range sizes {
							if n == 0 {
								continue
							}
							if got[k] != n {
								t.Fatalf("%d of the %s run's %d blocks on %s, want all of them (%s)", got[k], k, n, dev, gd.Err())
							}
							ran++
						}
						if ran == 0 {
							t.Fatal("the model has no run past its own blocks: the arm proved nothing")
						}
						t.Logf("%s: placed %v of %v", dev, got, sizes)
					}
				})
			}
		})
	}
}

// TestAnInputReadsItsOwnProgram holds the clip input's instance to the
// clip input's sizes, graphs and statement, not the picture input's.
func TestAnInputReadsItsOwnProgram(t *testing.T) {
	m := d1OmniOpen(t)
	defer m.Close()
	s := testInstance(t, m, 64)
	if err := readyOf(s, jlm.FrontInputSamples); err != nil {
		t.Fatal(err)
	}
	a := inputOf(s, jlm.FrontInputSamples).frame
	pe, pf := embdOf(m, jlm.FrontInputPixels), 0
	if sg := pixelRec(m); sg != nil {
		pf = int(sg.NFFN)
	}
	ae, af, an := embdOf(m, jlm.FrontInputSamples), int(outOf(m, jlm.FrontInputSamples)), int(blocksOf(m, jlm.FrontInputSamples))
	if sg := inputRecOf(m, jlm.FrontInputSamples); sg != nil {
		af = int(sg.NFFN)
	}
	if a.entered == nil || a.entered != pcmGraphs(m) {
		t.Fatal("the input reading samples is not over its own graphs")
	}
	if pe == ae && pf == af {
		t.Fatal("the two runs share their sizes: the arm cannot tell them apart")
	}
	if a.c.NEmbd != int(ae) || a.c.NFFN != af || a.c.NLayer != inputOf(s, jlm.FrontInputSamples).base+an {
		t.Fatalf("the clip input's config is %d wide, %d ffn, %d layers; the program states %d, %d, %d",
			a.c.NEmbd, a.c.NFFN, a.c.NLayer, ae, af, inputOf(s, jlm.FrontInputSamples).base+an)
	}
}

// TestBlocksTurnByTheirOwnRotary gives an instance over blocks of an
// input that states no rotary and no table, in a model whose picture input
// states both: it composes none.
func TestBlocksTurnByTheirOwnRotary(t *testing.T) {
	m, _, opts := openQVLPictures(t, "synth-qwen2vl")
	defer m.Close()
	s := testInstance(t, m, 64, opts...)
	if err := readyOf(s, jlm.FrontInputPixels); err != nil {
		t.Fatal(err)
	}
	vis := inputOf(s, jlm.FrontInputPixels).frame
	if len(vis.rotaries()) == 0 || len(vis.tableGraphs()) == 0 || len(vis.gridPlanes()) == 0 || len(vis.tablePlanes(0)) == 0 {
		t.Fatal("the picture input states no rotary or table: the arm cannot tell the inputs apart")
	}
	bare := blockGeom{m: m, c: vis.c, lo: m.HistoryBlocks(), entered: &model.InputGraphs{}}
	if got := bare.rotaries(); len(got) != 0 {
		t.Fatalf("an input that states no rotary turns by %d of the picture input's", len(got))
	}
	if got := bare.tableGraphs(); len(got) != 0 {
		t.Fatalf("an input that states no table composes %d of the picture input's", len(got))
	}
	if got := bare.gridPlanes(); len(got) != 0 {
		t.Fatalf("an input with no planes reads %d of the picture input's", len(got))
	}
	if got := bare.tablePlanes(0); len(got) != 0 {
		t.Fatalf("an input with no planes reads %d of the picture input's", len(got))
	}
}

// TestEveryEncoderBlockIsWindowless asks every block's window of a model
// with an clip input, the blocks a picture's rows cross and the audio's alike.
func TestEveryEncoderBlockIsWindowless(t *testing.T) {
	m := d1OmniOpen(t)
	defer m.Close()
	wins := attendWindows(m, 0, len(m.Layers))
	if len(m.Layers) <= m.HistoryBlocks() {
		t.Fatal("the model has no blocks a picture runs through")
	}
	for li := m.HistoryBlocks(); li < len(m.Layers); li++ {
		if wins[li].w != 0 || wins[li].chunked {
			t.Fatalf("block %d of a picture input has a window of %d (chunked %v)", li, wins[li].w, wins[li].chunked)
		}
	}
}

// TestAClipSpanNamesItsRows keys a prompt with a clip in it: the clip's rows
// are named, so two clips do not share a prefix.
func TestAClipSpanNamesItsRows(t *testing.T) {
	m := d1OmniOpen(t)
	defer m.Close()
	clip, _ := voiceClip(t)
	other := clip
	other.PCM = append([]byte(nil), clip.PCM...)
	other.PCM[len(other.PCM)/2] ^= 0x40
	s := testInstance(t, m, 4096)
	key := func(c model.Clip) []int32 {
		sp, err := m.ClipSpan(c)
		if err != nil {
			t.Fatal(err)
		}
		return s.appendSpanKey(nil, 0, []model.Span{{Tokens: []int32{1}}, sp})
	}
	a, b := key(clip), key(other)
	if len(a) < 2 || len(a) != len(b) {
		t.Fatalf("the prompt's key is %d and %d long: the clip's rows are not named", len(a), len(b))
	}
	same := true
	for i := range a {
		same = same && a[i] == b[i]
	}
	if same {
		t.Fatal("two clips make one key")
	}
}
