package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
)

// placedBlocks is how many of a tower run's blocks sit on a device: the
// instance's own blocks, or a chain's parts.
func placedBlocks(tr *towerRun) int {
	if tr == nil {
		return -1
	}
	n := tr.s.GPULayers()
	for _, d := range tr.chainOn {
		if d != nil {
			n++
		}
	}
	return n
}

// TestTowerGPULayersCapsWhatMoves places a model's instance on a card
// (SetDeviceLayers) and counts the blocks of each of its towers on it: every
// block of the vision, audio and motion towers with no cap, and with
// WithTowerGPULayers(1) one block of each.
func TestTowerGPULayersCapsWhatMoves(t *testing.T) {
	type arm struct {
		name string
		open func(*testing.T) (*model.Model, []Option)
	}
	arms := []arm{
		{"synth-qwen2vl", func(t *testing.T) (*model.Model, []Option) {
			m, _, opts := openQVLTower(t, "synth-qwen2vl")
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
					sizes := map[string]int{"tower": 0, "audio": 0, "motion": 0}
					if pixelGraphs(m) != nil {
						sizes["tower"] = len(pixelGraphs(m).Blocks)
					}
					if pcmGraphs(m) != nil {
						sizes["audio"] = len(pcmGraphs(m).Blocks)
					}
					if rowsGraphs(m) != nil {
						sizes["motion"] = len(rowsGraphs(m).Blocks)
					}
					for _, capped := range []bool{false, true} {
						o := opts
						if capped {
							o = append(append([]Option(nil), opts...), WithTowerGPULayers(1))
						}
						s := testInstance(t, m, 64, o...)
						if err := s.SetDeviceLayers(gd, -1); err != nil {
							s.Close()
							t.Fatalf("%v (%s)", err, gd.Err())
						}
						got := map[string]int{"tower": placedBlocks(runOf(s, jlm.ReadsPixels)), "audio": placedBlocks(runOf(s, jlm.ReadsSamples))}
						got["motion"] = -1
						if r := runOf(s, jlm.ReadsRows); r != nil && r.steps != nil {
							got["motion"] = placedBlocks(r.steps.tr)
						}
						s.Close()
						ran := 0
						for k, n := range sizes {
							if n == 0 {
								continue
							}
							want := n
							if capped {
								want = 1
								if n < 2 {
									t.Fatalf("the %s has %d block: a cap of 1 moves as many as none", k, n)
								}
							}
							if got[k] != want {
								t.Fatalf("capped %v: %d of the %s's %d blocks on %s, want %d (%s)", capped, got[k], k, n, dev, want, gd.Err())
							}
							ran++
						}
						if ran == 0 {
							t.Fatal("the model has no tower: the arm proved nothing")
						}
						t.Logf("%s capped %v: placed %v of %v", dev, capped, got, sizes)
					}
				})
			}
		})
	}
}

// TestARunReadsItsOwnStatement holds an audio run's instance to the audio
// tower's sizes, graphs and statement, not the vision tower's.
func TestARunReadsItsOwnStatement(t *testing.T) {
	m := d1OmniOpen(t)
	defer m.Close()
	s := testInstance(t, m, 64)
	if err := readyOf(s, jlm.ReadsSamples); err != nil {
		t.Fatal(err)
	}
	a := runOf(s, jlm.ReadsSamples).s
	pe, pf := embdOf(m, jlm.ReadsPixels), 0
	if sg := pixelSeg(m); sg != nil {
		pf = int(sg.NFFN)
	}
	ae, af, an := embdOf(m, jlm.ReadsSamples), int(outOf(m, jlm.ReadsSamples)), int(blocksOf(m, jlm.ReadsSamples))
	if sg := segOf(m, jlm.ReadsSamples); sg != nil {
		af = int(sg.NFFN)
	}
	if a.seg == nil || a.seg.Graphs != pcmGraphs(m) {
		t.Fatal("the run reading samples is not over its own graphs")
	}
	if pe == ae && pf == af {
		t.Fatal("the two runs share their sizes: the arm cannot tell them apart")
	}
	if a.c.NEmbd != int(ae) || a.c.NFFN != af || a.c.NLayer != runOf(s, jlm.ReadsSamples).base+an {
		t.Fatalf("the clip run's config is %d wide, %d ffn, %d layers; the run states %d, %d, %d",
			a.c.NEmbd, a.c.NFFN, a.c.NLayer, ae, af, runOf(s, jlm.ReadsSamples).base+an)
	}
}

// TestARunTurnsByItsOwnRotary gives an instance over blocks of a
// segment that states no rotary and no table, in a model whose vision tower
// states both: it composes none.
func TestARunTurnsByItsOwnRotary(t *testing.T) {
	m, _, opts := openQVLTower(t, "synth-qwen2vl")
	defer m.Close()
	s := testInstance(t, m, 64, opts...)
	if err := readyOf(s, jlm.ReadsPixels); err != nil {
		t.Fatal(err)
	}
	vis := runOf(s, jlm.ReadsPixels).s
	if len(vis.rotaries()) == 0 || len(vis.tableGraphs()) == 0 || len(vis.gridPlanes()) == 0 || len(vis.tablePlanes(0)) == 0 {
		t.Fatal("the vision tower states no rotary or table: the arm cannot tell the segments apart")
	}
	bare := &Instance{m: m, lo: m.RunBase(), seg: &model.Run{Graphs: &model.RunGraphs{}, Stated: &jlm.Statement{}}}
	if got := bare.rotaries(); len(got) != 0 {
		t.Fatalf("a segment that states no rotary turns by %d of the vision tower's", len(got))
	}
	if got := bare.tableGraphs(); len(got) != 0 {
		t.Fatalf("a segment that states no table composes %d of the vision tower's", len(got))
	}
	if got := bare.gridPlanes(); len(got) != 0 {
		t.Fatalf("a segment with no planes reads %d of the vision tower's", len(got))
	}
	if got := bare.tablePlanes(0); len(got) != 0 {
		t.Fatalf("a segment with no planes reads %d of the vision tower's", len(got))
	}
}

// TestEveryEncoderBlockIsWindowless asks every block's window of a model
// with an audio tower, the vision tower's blocks and the audio's alike.
func TestEveryEncoderBlockIsWindowless(t *testing.T) {
	m := d1OmniOpen(t)
	defer m.Close()
	wins := attendWindows(m, 0, len(m.Layers))
	if len(m.Layers) <= m.RunBase() {
		t.Fatal("the model has no tower blocks")
	}
	for li := m.RunBase(); li < len(m.Layers); li++ {
		if wins[li].w != 0 || wins[li].chunked {
			t.Fatalf("block %d of a tower has a window of %d (chunked %v)", li, wins[li].w, wins[li].chunked)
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
