package jlm

import "testing"

// TestOnlyAStatedTowerIsAPicture holds that a run the prompt's inputs go
// through is not a picture entry. A model that reads only a clip, or only
// rows a caller brings, states runs of its own, and reading the presence of
// ANY such run as picture support advertises a tower the model has not got.
//
// What makes a picture is the STATEMENT: a run whose statement gives a
// picture's geometry reads pixels, and a run with no statement reads nothing
// at all (BlockRun.Decodes). There is no run that claims pixels and states
// nothing, because the claim and the statement are the same thing -- the case
// this gate used to carry for that ("a picture's run stating nothing") is not
// expressible, and a run with a bare statement, which once passed for a
// picture's on the strength of a label beside it, now reads as nothing.
func TestOnlyAStatedTowerIsAPicture(t *testing.T) {
	// A statement that decodes each thing, as the container states it.
	decoding := func(r Reads) *Statement {
		t := &Statement{Version: StatementVersion, Side: 32}
		switch r {
		case ReadsPixels:
			t.Geometry = testGeometry()
		case ReadsSamples:
			t.MostSamples = 16000
		case ReadsRows:
			t.Asks = &Asks{}
		}
		return t
	}
	reads := func(r Reads, blocks uint32) BlockRun {
		return BlockRun{Use: UseReads, Owner: OwnerOther, Blocks: blocks, Stated: decoding(r)}
	}
	bare := func(blocks uint32) BlockRun {
		return BlockRun{Use: UseReads, Owner: OwnerOther, Blocks: blocks, Stated: &Statement{Version: StatementVersion}}
	}
	trunk := BlockRun{Use: UseTrunk, Owner: OwnerTokens, Blocks: 12}
	for _, c := range []struct {
		name  string
		runs  []BlockRun
		wants bool
	}{
		{"no run but the trunk", []BlockRun{trunk}, false},
		{"a clip's run alone", []BlockRun{trunk, reads(ReadsSamples, 17)}, false},
		{"a denoiser's run alone", []BlockRun{trunk, reads(ReadsRows, 8)}, false},
		{"a run of no statement", []BlockRun{trunk, {Use: UseReads, Owner: OwnerOther, Blocks: 12}}, false},
		{"a run stating none of the three", []BlockRun{trunk, bare(12)}, false},
		{"a stated picture run", []BlockRun{trunk, reads(ReadsPixels, 12)}, true},
		{"a stated picture run beside a clip's", []BlockRun{trunk,
			reads(ReadsPixels, 12), reads(ReadsSamples, 17)}, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			f := &File{cfg: &Config{Runs: c.runs}}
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
	f := &File{H: &Header{NBlocks: 24, NRunBlocks: 12}}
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
