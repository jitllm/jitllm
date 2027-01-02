package jlm

import (
	"strings"
	"testing"
)

// samplePictures is a picture input's statement of every part, SmolVLM's
// shape: its steps, its grid's side and its geometry.
type samplePictures struct {
	pre   []PreStep
	side  int32
	geom  *PictureGeometry
	video *Video
}

func newSamplePictures() *samplePictures {
	return &samplePictures{
		pre: []PreStep{
			{Kind: PreResize, Ints: []int32{512, 512, int32(FilterTwoTap), int32(PrecFloat)}},
			{Kind: PreNormalize, Floats: []float32{0.5, 0.5, 0.5, 0.5, 0.5, 0.5}},
			{Kind: PreResizeLive, Ints: []int32{int32(FilterPILBicubic), int32(PrecPIL)}},
			{Kind: PreCanvas, Ints: []int32{127, 127, 127, 0, 0}},
		},
		side: 32,
		geom: testGeometry(),
	}
}

func (p *samplePictures) valid(chained bool) error {
	return PicturesValid(p.pre, p.side, p.geom, p.video, chained)
}

// TestAPictureInputRefusesWhatItCannotRead runs PicturesValid, which an
// input program's picture op is held to, against each violation it exists
// to catch, and AsksValid against a request it cannot honour.
func TestAPictureInputRefusesWhatItCannotRead(t *testing.T) {
	cases := []struct {
		name, want string
		break_     func(*samplePictures)
	}{
		{"an unknown step", "kind", func(p *samplePictures) { p.pre[0].Kind = 99 }},
		{"a filter in the wrong arithmetic", "resizes", func(p *samplePictures) { p.pre[0].Ints[3] = int32(PrecPIL) }},
		{"a std of zero", "std of 0", func(p *samplePictures) { p.pre[1].Floats[4] = 0 }},
		{"a processor's own step", "kind", func(p *samplePictures) { p.pre[2].Kind = 100 }},
		{"a live resize in the wrong arithmetic", "each square's size", func(p *samplePictures) { p.pre[2].Ints[1] = int32(PrecFloat) }},
		{"a canvas before any live resize", "canvas", func(p *samplePictures) { p.pre[2], p.pre[3] = p.pre[3], p.pre[2] }},
		{"a canvas colour past a byte", "canvas", func(p *samplePictures) { p.pre[3].Ints[1] = 256 }},
		{"a canvas of a width and no height", "canvas", func(p *samplePictures) { p.pre[3].Ints[3] = 384 }},
		{"a geometry of no grid", "grid of 0", func(p *samplePictures) { p.side = 0 }},
	}
	if err := newSamplePictures().valid(false); err != nil {
		t.Fatalf("the sample does not validate: %v", err)
	}
	for _, c := range cases {
		p := newSamplePictures()
		c.break_(p)
		if err := p.valid(false); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: PicturesValid = %v, want an error naming %q", c.name, err, c.want)
		}
	}
	if err := AsksValid(&Asks{Steps: 10, DefaultSteps: 4, Windows: 3, FreeWindows: 2}); err != nil {
		t.Fatalf("the sample request is refused: %v", err)
	}
	if err := AsksValid(&Asks{Steps: 10, DefaultSteps: 4, Windows: 3, FreeWindows: 4}); err == nil ||
		!strings.Contains(err.Error(), "under no constraint") {
		t.Errorf("more free guidance windows than windows: AsksValid = %v", err)
	}
}
