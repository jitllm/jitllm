package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
)

// placedBlocks is how many of a segment run's blocks sit on a device: the
// instance's own blocks, or a chain's parts.
func placedBlocks(tr *segmentRun) int {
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

// TestSegmentGPULayersCapsWhatMoves places a model's instance on a card
// (SetDeviceLayers) and counts the blocks of each of its segments on it: every
// block of the vision, audio and motion segments with no cap, and with
// WithSegmentGPULayers(1) one block of each.
func TestSegmentGPULayersCapsWhatMoves(t *testing.T) {
	type arm struct {
		name string
		open func(*testing.T) (*model.Model, []Option)
	}
	arms := []arm{
		{"synth-qwen2vl", func(t *testing.T) (*model.Model, []Option) {
			m, _, opts := openQVLSegment(t, "synth-qwen2vl")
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
					sizes := map[string]int{"segment": 0, "audio": 0, "motion": 0}
					if pixelGraphs(m) != nil {
						sizes["segment"] = len(pixelGraphs(m).Blocks)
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
							o = append(append([]Option(nil), opts...), WithSegmentGPULayers(1))
						}
						s := testInstance(t, m, 64, o...)
						if err := s.SetDeviceLayers(gd, -1); err != nil {
							s.Close()
							t.Fatalf("%v (%s)", err, gd.Err())
						}
						got := map[string]int{"segment": placedBlocks(runOf(s, model.InputPixels)), "audio": placedBlocks(runOf(s, model.InputPCM))}
						got["motion"] = -1
						if r := runOf(s, model.InputRows); r != nil && r.steps != nil {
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
							t.Fatal("the model has no segment: the arm proved nothing")
						}
						t.Logf("%s capped %v: placed %v of %v", dev, capped, got, sizes)
					}
				})
			}
		})
	}
}

// TestASegmentReadsItsOwnStatement holds an audio run's instance to the audio
// segment's sizes, graphs and statement, not the vision segment's.
func TestASegmentReadsItsOwnStatement(t *testing.T) {
	m := d1OmniOpen(t)
	defer m.Close()
	s := testInstance(t, m, 64)
	if err := readyOf(s, model.InputPCM); err != nil {
		t.Fatal(err)
	}
	a, v := runOf(s, model.InputPCM).s, m.Container.Vision()
	if a.seg == nil || a.seg.Graphs != pcmGraphs(m) {
		t.Fatal("the audio run's instance is not over the audio segment's graphs")
	}
	if v.NEmbd == v.Audio.NEmbd && v.NFFN == v.Audio.NFFN {
		t.Fatal("the vision and audio segments share their sizes: the arm cannot tell them apart")
	}
	if a.c.NEmbd != int(v.Audio.NEmbd) || a.c.NFFN != int(v.Audio.NFFN) || a.c.NLayer != runOf(s, model.InputPCM).base+int(v.Audio.NLayer) {
		t.Fatalf("the audio run's config is %d wide, %d ffn, %d layers; the audio segment's are %d, %d, %d",
			a.c.NEmbd, a.c.NFFN, a.c.NLayer, v.Audio.NEmbd, v.Audio.NFFN, runOf(s, model.InputPCM).base+int(v.Audio.NLayer))
	}
}

// TestASegmentTurnsByItsOwnRotary gives an instance over blocks of a
// segment that states no rotary and no table, in a model whose vision segment
// states both: it composes none.
func TestASegmentTurnsByItsOwnRotary(t *testing.T) {
	m, _, opts := openQVLSegment(t, "synth-qwen2vl")
	defer m.Close()
	s := testInstance(t, m, 64, opts...)
	if err := readyOf(s, model.InputPixels); err != nil {
		t.Fatal(err)
	}
	vis := runOf(s, model.InputPixels).s
	if len(vis.rotaries()) == 0 || len(vis.tableGraphs()) == 0 || len(vis.gridPlanes()) == 0 || len(vis.tablePlanes(0)) == 0 {
		t.Fatal("the vision segment states no rotary or table: the arm cannot tell the segments apart")
	}
	bare := &Instance{m: m, lo: m.SegmentBase(), seg: &model.Segment{Graphs: &model.SegmentGraphs{}, Stated: &jlm.Segment{}}}
	if got := bare.rotaries(); len(got) != 0 {
		t.Fatalf("a segment that states no rotary turns by %d of the vision segment's", len(got))
	}
	if got := bare.tableGraphs(); len(got) != 0 {
		t.Fatalf("a segment that states no table composes %d of the vision segment's", len(got))
	}
	if got := bare.gridPlanes(); len(got) != 0 {
		t.Fatalf("a segment with no planes reads %d of the vision segment's", len(got))
	}
	if got := bare.tablePlanes(0); len(got) != 0 {
		t.Fatalf("a segment with no planes reads %d of the vision segment's", len(got))
	}
}

// TestEveryEncoderBlockIsWindowless asks every block's window of a model
// with an audio segment, the vision segment's blocks and the audio's alike.
func TestEveryEncoderBlockIsWindowless(t *testing.T) {
	m := d1OmniOpen(t)
	defer m.Close()
	wins := attendWindows(m, 0, len(m.Layers))
	if len(m.Layers) <= m.SegmentBase() {
		t.Fatal("the model has no segment blocks")
	}
	for li := m.SegmentBase(); li < len(m.Layers); li++ {
		if wins[li].w != 0 || wins[li].chunked {
			t.Fatalf("block %d of a segment has a window of %d (chunked %v)", li, wins[li].w, wins[li].chunked)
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
