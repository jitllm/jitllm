package jlm

import "testing"

// TestARunHasOneTableOfGraphs holds that every program a run runs is in one
// table: its blocks' graphs and, beside them, its entry, its head, its
// readout and its taps. A run carried two tables -- the blocks' here, and the
// rest as strings on the statement, written inline and undeduplicated -- and
// the second existed because attaching the blocks' graphs REPLACED the table
// rather than merging into it, so anything stated before them was thrown
// away.
//
// The arms: a program stated twice is stored once; attaching the blocks'
// graphs keeps the programs stated before them; and every block still names
// the graph it named, by its text and not by its index, since merging moves
// the indices.
func TestARunHasOneTableOfGraphs(t *testing.T) {
	runs := []BlockRun{
		{Use: UseTrunk, Owner: OwnerTokens, Blocks: 4},
		reading(t, 0, 3),
	}
	runs[1].Stated = &Statement{Version: StatementVersion, Side: 32, Geometry: testGeometry()}

	// The first pass: the family's statement, read before any block's graph.
	g := &BlockGraphs{}
	g.SetEntry("the entry's ops")
	g.SetHead("the head's ops")
	g.AddTap("the first tap's ops")
	g.AddTap("the head's ops") // stated twice, stored once
	runs[1].Graphs = g

	// The second pass: the blocks' own graphs, two distinct over three blocks.
	blocks := &BlockGraphs{Graphs: []string{"block A", "block B"}, Of: []uint16{0, 1, 0}}
	runs = WithRunGraphs(runs, ReadsPixels, blocks)

	got := runs[1].Graphs
	if got == nil {
		t.Fatal("VIOLATION: the run carries no table at all")
	}
	// The first pass survived the second.
	for _, c := range []struct{ what, want string }{
		{"entry", "the entry's ops"},
		{"head", "the head's ops"},
	} {
		var have string
		if c.what == "entry" {
			have = got.Entry()
		} else {
			have = got.Head()
		}
		if have != c.want {
			t.Errorf("VIOLATION: after the blocks' graphs the %s reads %q, wants %q", c.what, have, c.want)
		}
	}
	if got.NTaps() != 2 || got.Tap(0) != "the first tap's ops" || got.Tap(1) != "the head's ops" {
		t.Errorf("VIOLATION: the taps read %q and %q", got.Tap(0), got.Tap(1))
	}
	// Every block names the graph it named, by text.
	for j, want := range []string{"block A", "block B", "block A"} {
		if have := got.Graph(j); have != want {
			t.Errorf("VIOLATION: block %d runs %q, wants %q", j, have, want)
		}
	}
	// Stored once: the head's ops is a tap too, and there are four distinct
	// programs in all -- entry, head, the first tap, block A, block B.
	if n := len(got.Graphs); n != 5 {
		t.Errorf("VIOLATION: the table holds %d graphs, wants 5 (%q)", n, got.Graphs)
	}
	seen := map[string]int{}
	for _, s := range got.Graphs {
		seen[s]++
		if seen[s] > 1 {
			t.Errorf("VIOLATION: %q is stored %d times in one table", s, seen[s])
		}
	}

	// And the whole thing survives the wire.
	c := &Config{NLayer: 4, NEmbd: 32, NFFN: 64, Runs: runs}
	back, err := decodeConfig(encodeConfig(c))
	if err != nil {
		t.Fatalf("reading back what it wrote: %v", err)
	}
	rt := back.Runs[1].Graphs
	if rt == nil {
		t.Fatal("VIOLATION: the run read back no table")
	}
	if rt.Entry() != "the entry's ops" || rt.Head() != "the head's ops" || rt.Tap(0) != "the first tap's ops" {
		t.Errorf("VIOLATION: read back entry %q, head %q, tap 0 %q", rt.Entry(), rt.Head(), rt.Tap(0))
	}
	for j, want := range []string{"block A", "block B", "block A"} {
		if have := rt.Graph(j); have != want {
			t.Errorf("VIOLATION: read back block %d runs %q, wants %q", j, have, want)
		}
	}
}
