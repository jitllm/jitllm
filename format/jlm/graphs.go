package jlm

import "fmt"

// BlockGraphs are the blocks' graphs where the converter states them: each
// distinct block's graph as the graph package stores one (graph.Encode),
// and Of each block's index into them, the trunk's blocks, the head blocks
// (Config.HeadBlocks) then the prediction blocks. The engine decodes a stated block's graph rather than
// building it. Empty where the converter states none. The twenty-eighth
// optional tail; see encodeConfig.
type BlockGraphs struct {
	Graphs []string
	Of     []uint16
	// The programs a run runs BESIDE its blocks, as places in Graphs so one
	// table holds every graph of the run and a graph stated twice is stored
	// once: its entry, its head, its readout, and one per tap. They were
	// strings on the statement, written inline and undeduplicated, which made
	// two graph tables for one run -- a chained run stated its blocks' graphs
	// in one and every other run stated theirs in the other.
	//
	// They are counted from one so the zero value of a table is a table that
	// states none of them, and they are reached only through the methods
	// below: an index a caller could set by hand would read graph 0 as the
	// entry of every run that states no entry at all.
	entry, head, readout, video int32
	taps                        []int32
}

// Entry, Head and Readout are the run's entry, head and readout graphs as
// the graph package stores one, empty where it states none. Tap is tap i's.
func (g *BlockGraphs) Entry() string   { return g.at(g.entry) }
func (g *BlockGraphs) Head() string    { return g.at(g.head) }
func (g *BlockGraphs) Readout() string { return g.at(g.readout) }

// Video is the entry a video's frames read as a group, empty where the family
// states none.
func (g *BlockGraphs) Video() string { return g.at(g.video) }

// NTaps is how many taps the run states graphs for.
func (g *BlockGraphs) NTaps() int {
	if g == nil {
		return 0
	}
	return len(g.taps)
}

// Tap is tap i's graph, empty past the taps stated.
func (g *BlockGraphs) Tap(i int) string {
	if g == nil || i < 0 || i >= len(g.taps) {
		return ""
	}
	return g.at(g.taps[i])
}

// Set states the program named slot, which is how a caller that is walking a
// table of parts names the slot beside the part. An unknown slot states
// nothing, which is what a part with no slot of its own takes.
func (g *BlockGraphs) Set(slot, s string) {
	switch slot {
	case "entry":
		g.SetEntry(s)
	case "head":
		g.SetHead(s)
	case "readout":
		g.SetReadout(s)
	case "video":
		g.SetVideo(s)
	}
}

// SetEntry, SetHead, SetReadout and AddTap state those programs, each stored
// once however many times it is stated. An empty graph states none.
func (g *BlockGraphs) SetEntry(s string)   { g.entry = g.add(s) }
func (g *BlockGraphs) SetHead(s string)    { g.head = g.add(s) }
func (g *BlockGraphs) SetReadout(s string) { g.readout = g.add(s) }

// SetVideo states the entry a video's frames read as a GROUP, where the family
// states one of its own; a video with none reads each frame through the
// picture entry (Video.AsPictures), which is a statement and not a gap.
func (g *BlockGraphs) SetVideo(s string) { g.video = g.add(s) }
func (g *BlockGraphs) AddTap(s string)   { g.taps = append(g.taps, g.add(s)) }

// SetBlock states the graph of the run's jth block, growing Of to reach it.
// A chained run states each block as a program of its own and reaches this one
// block at a time; a run of one repeating block states Of whole.
func (g *BlockGraphs) SetBlock(j int, s string) {
	at := g.place(s)
	for len(g.Of) <= j {
		g.Of = append(g.Of, at)
	}
	g.Of[j] = at
}

// at is the graph one past place i, empty for a place of none.
func (g *BlockGraphs) at(i int32) string {
	if g == nil || i <= 0 || int(i) > len(g.Graphs) {
		return ""
	}
	return g.Graphs[i-1]
}

// add is the place of s in the table, appending it where it is not there
// yet. Zero for an empty graph, which is no graph at all.
func (g *BlockGraphs) add(s string) int32 {
	if s == "" {
		return 0
	}
	for i, have := range g.Graphs {
		if have == s {
			return int32(i + 1)
		}
	}
	g.Graphs = append(g.Graphs, s)
	return int32(len(g.Graphs))
}

// place is the index of s among g's graphs, appending it where it is not
// there yet. Unlike add it counts from zero, as Of does, and an empty graph
// takes a place of its own: Of must point somewhere for every block, and a
// block the converter states nothing for states an empty graph rather than no
// graph at all.
func (g *BlockGraphs) place(s string) uint16 {
	for i, have := range g.Graphs {
		if have == s {
			return uint16(i)
		}
	}
	g.Graphs = append(g.Graphs, s)
	return uint16(len(g.Graphs) - 1)
}

// mergeBlocks takes o's per-block graphs into g, keeping the programs g
// already states: each of o's graphs is added to g's table, stored once, and
// Of is rewritten to g's places. One run, one table.
func (g *BlockGraphs) mergeBlocks(o *BlockGraphs) {
	at := make([]uint16, len(o.Graphs))
	for i, s := range o.Graphs {
		at[i] = g.place(s)
	}
	g.Of = g.Of[:0]
	for _, j := range o.Of {
		if int(j) < len(at) {
			g.Of = append(g.Of, at[j])
			continue
		}
		g.Of = append(g.Of, j)
	}
}

// MaxBlockGraph is the most bytes one stated graph may hold.
const MaxBlockGraph = 1 << 24

func encodeBlockGraphs(w *wbuf, g *BlockGraphs) {
	w.u32(uint32(len(g.Graphs)))
	for _, s := range g.Graphs {
		w.str(s)
	}
	w.u32(uint32(len(g.Of)))
	for _, i := range g.Of {
		w.u16(i)
	}
	w.i32(g.entry)
	w.i32(g.head)
	w.i32(g.readout)
	w.i32(g.video)
	w.u32(uint32(len(g.taps)))
	for _, i := range g.taps {
		w.i32(i)
	}
}

func decodeBlockGraphs(r *rbuf) BlockGraphs {
	var g BlockGraphs
	// A graph is at least its length, an index two bytes.
	for range r.count(4) {
		g.Graphs = append(g.Graphs, r.str())
	}
	for range r.count(2) {
		g.Of = append(g.Of, r.u16())
	}
	g.entry, g.head, g.readout, g.video = r.i32(), r.i32(), r.i32(), r.i32()
	for range r.count(4) {
		g.taps = append(g.taps, r.i32())
	}
	return g
}

// PredictionBlocks is how many prediction blocks follow the trunk: the
// blocks the graph statement states past the trunk's NLayer in a model with
// no head blocks, which follow the trunk instead. A prediction block is a
// block like any other; what it reads and produces is its graph's and its
// tensors', and the record keeps no count of them.
func (c *Config) PredictionBlocks() uint32 {
	if n, ok := c.runBlocks(UsePredict); ok {
		return n
	}
	if c.HeadBlocks() != 0 || len(c.Blocks.Of) <= int(c.NLayer) {
		return 0
	}
	return uint32(len(c.Blocks.Of)) - c.NLayer
}

// runBlocks is how many blocks the runs this record STATES are run for use,
// and whether it states any at all. Where it states them they are the
// authority; the subtraction below is what a container written before them
// is read by, and nothing else.
func (c *Config) runBlocks(use BlockUse) (uint32, bool) {
	if len(c.Runs) == 0 {
		return 0, false
	}
	n := uint32(0)
	for _, r := range c.Runs {
		if r.Use == use {
			n += r.Blocks
		}
	}
	return n, true
}

// TextBlocks is the trunk's blocks and the prediction blocks after it.
func (c *Config) TextBlocks() uint32 { return c.NLayer + c.PredictionBlocks() }

// statedBlocks is how many blocks' graphs c states, and the count a
// container written before HeadGraphsRevision may state instead, its head
// blocks left to the config.
func (c *Config) statedBlocks() (blocks, short int) {
	blocks = int(c.NLayer + c.HeadBlocks() + c.PredictionBlocks())
	if c.Revision < HeadGraphsRevision {
		return blocks, int(c.TextBlocks())
	}
	return blocks, blocks
}

// valid refuses a statement that names a graph it does not hold, leaves a
// block out, or states a graph no block reads; short is the count an older
// container may state (Config.statedBlocks).
func (g *BlockGraphs) valid(blocks, short int) error {
	if len(g.Graphs) == 0 && len(g.Of) == 0 {
		return nil
	}
	if len(g.Of) != blocks && len(g.Of) != short {
		return fmt.Errorf("jlm: graphs stated for %d blocks of %d", len(g.Of), blocks)
	}
	read := make([]bool, len(g.Graphs))
	for li, i := range g.Of {
		if int(i) >= len(g.Graphs) {
			return fmt.Errorf("jlm: block %d's graph is %d of %d", li, i, len(g.Graphs))
		}
		read[i] = true
	}
	for i, s := range g.Graphs {
		switch {
		case !read[i]:
			return fmt.Errorf("jlm: stated graph %d is no block's", i)
		case len(s) == 0 || len(s) > MaxBlockGraph:
			return fmt.Errorf("jlm: stated graph %d is %d bytes", i, len(s))
		}
	}
	return nil
}

// Graph is block li's stated graph, empty where the converter states none.
func (g *BlockGraphs) Graph(li int) string {
	if li < 0 || li >= len(g.Of) {
		return ""
	}
	return g.Graphs[g.Of[li]]
}
