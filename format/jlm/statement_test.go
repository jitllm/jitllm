package jlm

import (
	"strings"
	"testing"
)

// sampleTower is a statement of every part, SmolVLM's shape. What its blocks
// ARE is not here: a run states that itself (sampleRun).
func sampleTower(t *testing.T) *Statement {
	t.Helper()
	return &Statement{
		Version: StatementVersion,
		Pre: []PreStep{
			{Kind: PreResize, Ints: []int32{512, 512, int32(FilterTwoTap), int32(PrecFloat)}},
			{Kind: PreNormalize, Floats: []float32{0.5, 0.5, 0.5, 0.5, 0.5, 0.5}},
			{Kind: PreResizeLive, Ints: []int32{int32(FilterPILBicubic), int32(PrecPIL)}},
			{Kind: PreCanvas, Ints: []int32{127, 127, 127, 0, 0}},
		},
		// What it decodes, which is the statement's to say: a picture's
		// geometry, and the grid a 512-pixel square is read as at a 16-pixel
		// patch beside it, since a geometry with no side is refused
		// (Statement.Valid). The fixture used to rely on a label on the run
		// saying "pixels" while stating nothing that reads one.
		Geometry: testGeometry(),
		Side:     32,
		Span: PromptSpan{Before: []int32{198, 49189, 49152}, After: []int32{49189},
			BeforeText: "\n\n<start_of_image>", AfterText: "<end_of_image>\n\n", Bidir: true, Mark: "<image>\n", GridDiv: 2},
		Taps: []StatedTap{{Block: 1}, {Block: 5}},
	}
}

// statedConfig is a config whose one run carries tw, as a container holds it
// from version 36 on: a statement reaches a reader on its run and nowhere
// else, so this is the only way to put one into bytes and get it back.
func statedConfig(tw *Statement, gs *BlockGraphs, blocks uint32) *Config {
	// The run states what its blocks ARE beside the statement that says how
	// its input becomes rows: a run whose blocks do not add up is refused
	// where it is read (blocksValid), so the fixture states them.
	act, err := FlaggedActivation(FlagGELU, false)
	if err != nil {
		panic(err)
	}
	run := BlockRun{Use: UseReads, Owner: OwnerOther, First: 0, Blocks: blocks,
		NEmbd: 8, NFFN: 16, Out: 8, Stated: tw, Graphs: gs,
		NHead: 2, NKVHead: 2, HeadDim: 4, Norm: NormRMS, Eps: 1e-5, Act: act}
	return &Config{NLayer: 1, NEmbd: 8, NHead: 2, NKVHead: 2, HeadDim: 4, NRot: 4, NFFN: 16,
		NVocab: 8, NCtx: 32, RMSEps: 1e-5, RopeBase: 10000, EmbdScale: 1, AttnFactor: 1,
		Runs: []BlockRun{
			{Use: UseTrunk, Owner: OwnerTokens, First: 0, Blocks: 1, NEmbd: 8, NFFN: 16},
			run,
		}}
}

// TestTowerRefusesWhatItCannotRead runs Valid against each violation it
// exists to catch, on the statement and through the decoder that reads it off
// a run, and a truncated record, which must be an error and not a panic.
func TestTowerRefusesWhatItCannotRead(t *testing.T) {
	cases := []struct {
		name, want string
		break_     func(*Statement)
	}{
		{"a later revision", "revision", func(t *Statement) { t.Version = StatementVersion + 1 }},
		{"an unknown step", "kind", func(t *Statement) { t.Pre[0].Kind = 99 }},
		{"a filter in the wrong arithmetic", "resizes", func(t *Statement) { t.Pre[0].Ints[3] = int32(PrecPIL) }},
		{"a std of zero", "std of 0", func(t *Statement) { t.Pre[1].Floats[4] = 0 }},
		{"a processor's own step", "kind", func(t *Statement) { t.Pre[2].Kind = 100 }},
		{"a live resize in the wrong arithmetic", "each square's size", func(t *Statement) { t.Pre[2].Ints[1] = int32(PrecFloat) }},
		{"a canvas before any live resize", "canvas", func(t *Statement) { t.Pre[2], t.Pre[3] = t.Pre[3], t.Pre[2] }},
		{"a canvas colour past a byte", "canvas", func(t *Statement) { t.Pre[3].Ints[1] = 256 }},
		{"a canvas of a width and no height", "canvas", func(t *Statement) { t.Pre[3].Ints[3] = 384 }},
		{"taps out of their blocks' order", "not after the tap before it", func(t *Statement) { t.Taps[1].Block = 1 }},
		{"more free guidance windows than windows", "under no constraint",
			func(t *Statement) { t.Asks = &Asks{Windows: 3, FreeWindows: 4} }},
	}
	if err := sampleTower(t).Valid(); err != nil {
		t.Fatalf("the sample does not validate: %v", err)
	}
	// The sample on a run must read back, or every arm below would "refuse"
	// bytes that were never readable and the gate would see nothing.
	if _, err := decodeConfig(encodeConfig(statedConfig(sampleTower(t), &BlockGraphs{}, 12))); err != nil {
		t.Fatalf("the sample on a run is refused: %v", err)
	}
	for _, c := range cases {
		tw := sampleTower(t)
		c.break_(tw)
		err := tw.Valid()
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: Valid = %v, want an error naming %q", c.name, err, c.want)
			continue
		}
		if _, err := decodeConfig(encodeConfig(statedConfig(tw, &BlockGraphs{}, 12))); err == nil {
			t.Errorf("%s: the decoder read it off the run", c.name)
		}
	}

	// A cut inside a run's statement must be an error and not a zero
	// statement: a run whose blocks run graphs nobody wrote is worse than a
	// refusal. The cut is made in the RUNS record rather than in the whole
	// config record, because the config record ends where its bytes end --
	// it reads optional tails while bytes remain, so an arbitrary cut is a
	// SHORTER record and not a corrupt one, and a truncated container is
	// caught by the length the header states for it (Header.CfgLen).
	w := &wbuf{}
	encodeBlockRuns(w, statedConfig(sampleTower(t), &BlockGraphs{}, 12).Runs)
	if len(w.b) == 0 {
		t.Fatal("VIOLATION: the runs encoded to nothing, so this gate cuts nothing")
	}
	if r := (&rbuf{b: w.b}); len(decodeBlockRuns(r)) != 2 || r.err != nil {
		t.Fatalf("the whole runs record does not read back: %v", r.err)
	}
	for n := len(w.b) - 1; n >= 0; n-- {
		r := &rbuf{b: w.b[:n]}
		runs := decodeBlockRuns(r)
		if r.err == nil {
			t.Fatalf("a runs record cut to %d of %d bytes read back %d runs with no error",
				n, len(w.b), len(runs))
		}
	}
}

// TestATowersStoredGraphsReadBack holds that the entry and head graphs a
// container is written with are the ones it is read back with, and that a
// tower carrying neither is the bytes it was.
//
// A graph is what a reader RUNS, so a container that wrote one and read back
// nothing would run the programs instead and nobody would see the difference
// until a class did not divide. And the record is written in the section's
// tail, so a container from before it must still be byte for byte itself.
func TestATowersStoredGraphsReadBack(t *testing.T) {
	mk := func() *Statement { return sampleTower(t) }
	// The bare arm is a statement that names no graph of any kind and no
	// shape, which is what an old container holds and what the engine
	// refuses by name rather than running.
	old := mk()
	old.Shape = nil
	bare := encodeConfig(statedConfig(old, &BlockGraphs{}, 12))

	v, tbl := mk(), &BlockGraphs{}
	tbl.SetEntry("the entry's ops")
	tbl.SetHead("the head's ops")
	with := encodeConfig(statedConfig(v, tbl, 12))
	if len(with) <= len(bare) {
		t.Fatalf("VIOLATION: a statement with graphs encodes to %d bytes and one without to %d",
			len(with), len(bare))
	}

	got, err := decodeConfig(with)
	if err != nil {
		t.Fatalf("reading back what it wrote: %v", err)
	}
	tw := tableOf(got, ReadsPixels)
	if tw == nil {
		t.Fatal("VIOLATION: the run read back no table of graphs")
	}
	if tw.Entry() != "the entry's ops" || tw.Head() != "the head's ops" {
		t.Errorf("VIOLATION: it was written with %q and %q and read back with %q and %q",
			"the entry's ops", "the head's ops", tw.Entry(), tw.Head())
	}
	// And one written with none reads back with none rather than with empty
	// strings that came from a record nobody wrote.
	none, err := decodeConfig(bare)
	if err != nil {
		t.Fatalf("reading back a statement with no graphs: %v", err)
	}
	if nt := tableOf(none, ReadsPixels); nt != nil && (nt.Entry() != "" || nt.Head() != "") {
		t.Errorf("VIOLATION: a run naming no graphs read back an entry of %q and a head of %q",
			nt.Entry(), nt.Head())
	}
}

// tableOf is the one table of graphs the run reading r carries, nil where
// there is no such run or it carries none.
func tableOf(c *Config, r Reads) *BlockGraphs {
	for i := range c.Runs {
		if c.Runs[i].Use == UseReads && c.Runs[i].Decodes() == r {
			return c.Runs[i].Graphs
		}
	}
	return nil
}

// statedOf is the statement the run reading r carries, nil where there is no
// such run or it states nothing.
func statedOf(c *Config, r Reads) *Statement {
	for i := range c.Runs {
		if c.Runs[i].Use == UseReads && c.Runs[i].Decodes() == r {
			return c.Runs[i].Stated
		}
	}
	return nil
}
