package engine

import (
	"image"
	"path/filepath"
	"testing"

	"github.com/jitllm/jitllm/internal/oracle"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestWarmImageEncodeDoesNotAllocate encodes a picture twice and then a
// third time under an allocation profile: the warm encode makes no engine
// heap allocation (RULE 2f) -- on a segment of one square (SmolVLM's) and on
// one of pictures of their own size, its entry formed for classes and its
// buffers grown to the largest picture yet (synth-qwen2vl), and on every
// stated segment's fixture over a picture of no segment's square, and on
// moondream2's, whose processor resizes by libvips' passes
// (model.SegmentGraphs.Vips) -- a box, a reduce and strips of columns for a
// picture this size. The counter
// must see an allocation where there is one: the first encode, which grows
// the segment's buffers and its forms' own.
func TestWarmImageEncodeDoesNotAllocate(t *testing.T) {
	type encodeArm struct {
		name string
		open func(*testing.T) (*model.Model, image.Image, []Option)
	}
	arms := []encodeArm{
		{"smolvlm", func(t *testing.T) (*model.Model, image.Image, []Option) { m, img := openSmolVLM(t); return m, img, nil }},
		{"qwen2vl", func(t *testing.T) (*model.Model, image.Image, []Option) {
			m, g, openOpts := openQVLSegment(t, "synth-qwen2vl")
			return m, rgbPicture(g.Image.RGB, g.Image.W, g.Image.H), openOpts
		}},
	}
	arms = append(arms, encodeArm{"moondream2", func(t *testing.T) (*model.Model, image.Image, []Option) {
		text := testmodels.Path("moondream2/moondream2-text-model-f16_ct-vicuna.gguf")
		mm := testmodels.Path("moondream2/moondream2-mmproj-f16-20250414.gguf")
		if !sourcePresent(text, mm) {
			testmodels.Missing(t, "MODEL MISSING: %s and %s (see docs/testing.md) -- this arm proved nothing", text, mm)
		}
		m, err := model.Open(jlmWithConfig(t, text, mm, filepath.Join("testdata", "configs", "moondream2")))
		if err != nil {
			t.Fatal(err)
		}
		if pixelGraphs(m).Vips == nil {
			t.Fatal("moondream2's segment resizes by no libvips passes: its config was not read")
		}
		return m, rgbPicture(oracle.PILPattern(1600, 1200), 1600, 1200), nil
	}})
	for _, src := range segmentFixtures(t) {
		arms = append(arms, encodeArm{src.name, func(t *testing.T) (*model.Model, image.Image, []Option) {
			m, err := model.Open(pairContainer(t, src))
			if err != nil {
				t.Fatal(err)
			}
			return m, principlePicture(), nil
		}})
	}
	t.Run("d1-omni-audio", func(t *testing.T) {
		m := d1OmniOpen(t)
		defer m.Close()
		clip, _ := voiceClip(t)
		s := testInstance(t, m, 256)
		defer s.Close()
		sp, err := m.ClipSpan(clip)
		if err != nil {
			t.Fatal(err)
		}
		e := &inputEncoder{s: s}
		encode := func() {
			if _, _, err := e.encode(*sp.Input); err != nil {
				t.Fatal(err)
			}
		}
		cold := countAllocs(encode)
		if cold.engine == 0 {
			t.Fatal("VIOLATION: the first clip, which grows the audio segment's buffers, counted no allocation")
		}
		encode()
		warm := countAllocs(encode)
		if warm.engine != 0 {
			t.Fatalf("a warm clip made %d engine allocations:\n%s", warm.engine, warm.where)
		}
		t.Logf("cold %d engine allocations, warm %d", cold.engine, warm.engine)
	})
	for _, arm := range arms {
		t.Run(arm.name, func(t *testing.T) {
			m, img, io := arm.open(t)
			defer m.Close()
			s := testInstance(t, m, 64, io...)
			defer s.Close()
			e := &inputEncoder{s: s}
			encode := func() {
				if _, _, err := e.picture(img); err != nil {
					t.Fatal(err)
				}
			}
			cold := countAllocs(encode)
			if cold.engine == 0 {
				t.Fatal("VIOLATION: the first encode, which grows the segment's buffers, counted no allocation")
			}
			encode()
			warm := countAllocs(encode)
			if warm.engine != 0 {
				t.Fatalf("a warm encode made %d engine allocations:\n%s", warm.engine, warm.where)
			}
			t.Logf("cold %d engine allocations, warm %d (%d in the runtime's caches)", cold.engine, warm.engine, warm.caches)
		})
	}
}
