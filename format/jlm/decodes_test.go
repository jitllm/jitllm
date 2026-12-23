package jlm

import "testing"

// TestWhatARunReadsIsItsStatementAlone holds the rule the container was made
// to keep: a run of blocks carries no label for what it reads, and what it
// reads is read off the statement it carries. The two used to be written
// side by side, which let a container say one thing twice and, once the
// counts beside them moved, say two different things.
//
// The gate reads the derivation at every statement a run may carry, and the
// round trip beside it proves the label is not on the wire: a run encoded and
// read back keeps what it reads only because its statement came back.
func TestWhatARunReadsIsItsStatementAlone(t *testing.T) {
	pic := &Statement{Version: StatementVersion, Side: 32, Geometry: testGeometry()}
	clip := &Statement{Version: StatementVersion, MostSamples: 16000, Rate: 16000}
	rows := &Statement{Version: StatementVersion, Asks: &Asks{}}
	bare := &Statement{Version: StatementVersion}
	for _, c := range []struct {
		name  string
		run   BlockRun
		wants Reads
	}{
		{"a run of no statement", BlockRun{Use: UseReads, Owner: OwnerOther, Blocks: 4}, ReadsNothing},
		{"a statement of none of the three", BlockRun{Use: UseReads, Owner: OwnerOther, Blocks: 4, Stated: bare}, ReadsNothing},
		{"a picture's geometry", BlockRun{Use: UseReads, Owner: OwnerOther, Blocks: 4, Stated: pic}, ReadsPixels},
		{"a bound on the samples taken", BlockRun{Use: UseReads, Owner: OwnerOther, Blocks: 4, Stated: clip}, ReadsSamples},
		{"what a request may ask", BlockRun{Use: UseReads, Owner: OwnerOther, Blocks: 4, Stated: rows}, ReadsRows},
		{"the trunk", BlockRun{Use: UseTrunk, Owner: OwnerTokens, Blocks: 24}, ReadsNothing},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := c.run.Decodes(); got != c.wants {
				t.Errorf("VIOLATION: %s reads %v, wants %v", c.name, got, c.wants)
			}
		})
	}

	// The three are told apart, or the derivation is one answer wearing three
	// names and this gate is about nothing.
	seen := map[Reads]bool{}
	for _, st := range []*Statement{pic, clip, rows} {
		r := BlockRun{Use: UseReads, Owner: OwnerOther, Blocks: 4, Stated: st}.Decodes()
		if seen[r] {
			t.Fatalf("two of the statements read as %v: the derivation does not tell them apart", r)
		}
		seen[r] = true
	}

	// On the wire: what a run reads survives a round trip only through its
	// statement. A run whose statement is dropped reads nothing, which is the
	// arm that would still pass if a label were quietly written beside it.
	in := []BlockRun{
		{Use: UseTrunk, Owner: OwnerTokens, Blocks: 24, NEmbd: 64, NFFN: 128},
		{Use: UseReads, Owner: OwnerOther, First: 0, Blocks: 4, NEmbd: 16, NFFN: 32, Out: 32, Stated: pic},
		{Use: UseReads, Owner: OwnerOther, First: 4, Blocks: 2, NEmbd: 16, NFFN: 32, Out: 32},
	}
	w := &wbuf{}
	encodeBlockRuns(w, in)
	got := decodeBlockRuns(&rbuf{b: w.b})
	if len(got) != len(in) {
		t.Fatalf("VIOLATION: %d runs written, %d read back", len(in), len(got))
	}
	for i := range in {
		if a, b := in[i].Decodes(), got[i].Decodes(); a != b {
			t.Errorf("VIOLATION: run %d was written reading %v and read back reading %v", i, a, b)
		}
	}
	if got[2].Stated != nil || got[2].Decodes() != ReadsNothing {
		t.Errorf("VIOLATION: a run written with no statement read back reading %v", got[2].Decodes())
	}
	if got[1].Decodes() != ReadsPixels {
		t.Errorf("VIOLATION: a run whose statement states a picture's geometry read back reading %v", got[1].Decodes())
	}
}
