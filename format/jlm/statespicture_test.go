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
		vis   *before36
		wants bool
	}{
		{"no record at all", nil, false},
		{"a clip's entry alone", &before36{Audio: &clipBefore36{NLayer: 17, Tower: &Tower{}}}, false},
		{"a denoiser's entry alone", &before36{Motion: &rowsBefore36{NLayer: 8, Tower: &Tower{}}}, false},
		{"a stated tower", &before36{NLayer: 12, Tower: &Tower{}}, true},
		{"a tower beside a clip's entry", &before36{NLayer: 12, Tower: &Tower{}, Audio: &clipBefore36{NLayer: 17, Tower: &Tower{}}}, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			f := &File{vis: c.vis}
			if got := f.StatesAPicture(); got != c.wants {
				t.Errorf("VIOLATION: %s states a picture = %v, wants %v", c.name, got, c.wants)
			}
		})
	}
}

// TestAPageIsNotTheLastPageOfTheOtherArray holds that an entry of no page is
// no page whichever inventory binds it. The second array's pages follow the
// first's, so adding the first's count to an entry of no page names the
// first's LAST page, which is a page: a caller holding it reads another
// block's bytes, at the right size, with nothing to tell it so.
func TestAPageIsNotTheLastPageOfTheOtherArray(t *testing.T) {
	f := &File{H: &Header{NBlocks: 24, NVisBlocks: 12}}
	for _, c := range []struct {
		name  string
		e     Entry
		wants int
	}{
		{"a token block's page", Entry{Block: 3, Owner: OwnerTokens}, 3},
		{"another block's page", Entry{Block: 3, Owner: OwnerOther}, 27},
		{"a token-side tensor of no page", Entry{Block: DenseBlock, Owner: OwnerTokens}, DenseBlock},
		{"another inventory's tensor of no page", Entry{Block: DenseBlock, Owner: OwnerOther}, DenseBlock},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := f.BlockOf(&c.e); got != c.wants {
				t.Errorf("VIOLATION: %s is page %d, wants %d", c.name, got, c.wants)
			}
		})
	}
}
