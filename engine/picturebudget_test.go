package engine

import (
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// TestAPictureUnderACardBudget runs a picture prompt with the card's budget
// below the model and above it, and moves the seam under it, so that the
// picture's blocks are on the card and the model's own are not: the budget
// does it where the placement leaves them off, the seam at 0 everywhere. The
// picture's blocks keep no history and are not under the seam: a placement
// that fails or shrinks leaves them where they are, and the answer is the
// CPU's. Without that,
// the walk that brings histories home reaches a block with no KV layer.
func TestAPictureUnderACardBudget(t *testing.T) {
	m, g, opts := openQVLPictures(t, "synth-qwen2vl")
	defer m.Close()
	img := rgbPicture(g.Image.RGB, g.Image.W, g.Image.H)
	ask := func(t *testing.T, s *Instance) [][]float32 {
		t.Helper()
		sp, err := m.PictureSpan(img)
		if err != nil {
			t.Fatal(err)
		}
		s.Reset()
		// A refusal names the call that refused: never the reason the
		// device held from an earlier call, a placement's among them.
		before := ""
		if e, ok := s.ld.(nn.ErrReporter); ok {
			before = e.Err()
		}
		refused := func(err error) {
			t.Helper()
			if before != "" && strings.Contains(err.Error(), before) {
				t.Fatalf("the refusal names the reason an earlier call left (%q), not its own: %v", before, err)
			}
			t.Fatal(err)
		}
		// Past a cache chunk of text before the picture, so a store has a
		// prefix to give back.
		head := slices.Repeat([]int32{1, 7, 3, 11}, 10)
		lg, err := s.PrefillCachedMixed(model.Span{Tokens: head}, sp, model.Span{Tokens: []int32{3, 11}})
		if err != nil {
			refused(err)
		}
		out := [][]float32{slices.Clone(lg)}
		if lg, err = s.Forward(5); err != nil {
			refused(err)
		}
		return append(out, slices.Clone(lg))
	}
	want := ask(t, testInstance(t, m, 256, opts...))
	same := func(t *testing.T, what string, got [][]float32) {
		t.Helper()
		for i := range want {
			finite(t, what, got[i])
			if e := nmseF32(want[i], got[i]); e > 1e-2 {
				t.Fatalf("%s: answer %d is at NMSE %.3e from the CPU's", what, i, e)
			}
		}
	}
	nl := m.Cfg.NLayer
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			below, placed, restored := false, 0, 0
			for k := range uint64(8) {
				budget := m.WeightBytes() * (k + 1) / 4
				spec := testdevices.Like(t, dev) + "=" + strconv.FormatUint(budget, 10)
				gd, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff))
				if err != nil || gd == nil {
					noDevice(t, spec, err)
				}
				s := testInstance(t, m, 256, opts...)
				if err := s.SetDevice(gd); err != nil {
					t.Fatalf("budget %d: %v (%s)", budget, err, gd.Err())
				}
				same(t, spec+" placed", ask(t, s))
				run, own := placedBlocks(s, inputOf(s, jlm.FrontInputPixels)), s.GPULayers()
				t.Logf("%s: %d of the picture's blocks and %d of %d others on the card", spec, run, own, nl)
				below = below || own < nl && run > 0
				if run > 0 {
					placed++
					// The seam goes to nothing and back with the picture's
					// blocks on the card, and the card is let go and taken
					// again.
					s.SetGPULayers(0)
					same(t, spec+" seam at 0", ask(t, s))
					if now := placedBlocks(s, inputOf(s, jlm.FrontInputPixels)); now != run {
						t.Fatalf("%s: a seam move changed the picture's blocks on the card from %d to %d", spec, run, now)
					}
					if n := s.GPULayers(); n != 0 {
						t.Fatalf("%s: the seam at 0 left %d of the model's own blocks on the card", spec, n)
					}
					below = true
					s.SetGPULayers(nl)
					same(t, spec+" seam back", ask(t, s))
					if err := s.SetDevice(nil); err != nil {
						t.Fatalf("%s: detaching: %v", spec, err)
					}
					same(t, spec+" detached", ask(t, s))
					if err := s.SetDevice(gd); err != nil {
						t.Fatalf("%s: attaching again: %v (%s)", spec, err, gd.Err())
					}
					same(t, spec+" attached again", ask(t, s))
					// A prefix restored from the store goes up to the blocks
					// that keep a history, and to no other.
					s.Reset()
					s.SetKVStore(NewMemStore())
					mustKey(t, s, "budget/"+spec)
					same(t, spec+" stored", ask(t, s))
					same(t, spec+" restored", ask(t, s))
					if s.GPULayers() > 0 {
						if s.KVRestored() == 0 {
							t.Fatalf("%s: the second prompt restored nothing", spec)
						}
						restored++
					}
				}
				s.Close()
				gd.Close()
			}
			if !below || placed == 0 || restored == 0 {
				t.Fatalf("no arm held the picture's blocks on the card with the model's own off it (%t), placed a block a picture runs through (%d arms) and restored a prefix onto it (%d): the gate proved nothing", below, placed, restored)
			}
		})
	}
}
