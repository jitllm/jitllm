package jlm

import "testing"

// TestOnlyAStatedTowerIsAPicture holds that the vision record's presence is
// not a picture entry. A container states its audio and motion entries inside
// that record, so a model that reads only a clip carries one, and reading the
// record's presence as picture support advertises a tower the model has not
// got.
func TestOnlyAStatedTowerIsAPicture(t *testing.T) {
	for _, c := range []struct {
		name  string
		vis   *Vision
		wants bool
	}{
		{"no record at all", nil, false},
		{"a clip's entry alone", &Vision{Audio: &Audio{NLayer: 17, Tower: &Tower{}}}, false},
		{"a denoiser's entry alone", &Vision{Motion: &Motion{NLayer: 8, Tower: &Tower{}}}, false},
		{"a stated tower", &Vision{NLayer: 12, Tower: &Tower{}}, true},
		{"a tower beside a clip's entry", &Vision{NLayer: 12, Tower: &Tower{}, Audio: &Audio{NLayer: 17, Tower: &Tower{}}}, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			f := &File{vis: c.vis}
			if got := f.StatesAPicture(); got != c.wants {
				t.Errorf("VIOLATION: %s states a picture = %v, wants %v", c.name, got, c.wants)
			}
		})
	}
}
