package convert

import (
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// What a converted container says about the blocks an input's rows run
// through, read back off its one block space into the conversion's staging
// terms: the input program's ops, the programs over its blocks' rows, and
// the blocks' records. A gate holding a staged run to what it wrote reads
// what the container states through these.

func frontName(r reads) string {
	switch r {
	case readsPixels:
		return jlm.FrontInputPixels
	case readsSamples:
		return jlm.FrontInputSamples
	case readsRows:
		return jlm.FrontInputRows
	}
	return ""
}

// frontProgram is the stored program enc's graph with its statement ops
// taken off, its input op's and its output op's attributes, and the
// program as it ran in staging, encoded.
func frontProgram(enc string) (in graph.Input, out graph.Output, stripped string) {
	g, err := graph.DecodeUnverified([]byte(enc), -1)
	if err != nil {
		return in, out, ""
	}
	if o := g.InputOp(); o != nil {
		in = o.Attr.In()
	}
	if o := g.WriteOp(); o != nil {
		out = o.Attr.Out()
	}
	b, err := graph.Encode(g.Stripped())
	if err != nil {
		return in, out, ""
	}
	return in, out, string(b)
}

func runFor(f *jlm.File, r reads) blockRun {
	c := f.Config()
	name := frontName(r)
	var run blockRun
	first := -1
	gs := &runGraphs{}
	st := &inputStatement{}
	for i, n := range c.Front.Names {
		if n != name {
			continue
		}
		in, out, enc := frontProgram(c.Front.Graphs[i])
		first = out.Of
		gs.SetEntry(enc)
		st.Pre, st.Side, st.Geometry, st.Video = in.Steps, uint32(in.Side), in.Geometry, in.Video
		st.Rate, st.Hop, st.MostSamples, st.EntryDrop = uint32(in.Rate), uint32(in.Hop), uint32(in.MostSamples), int32(in.EntryDrop)
		st.Asks, st.CondWidth, st.CondRows = in.Asks, uint32(in.CondWidth), uint32(in.CondRows)
		st.ChainGroup = int32(out.Group)
	}
	if first < 0 {
		return run
	}
	end := len(c.Geoms)
	for i, n := range c.Front.Names {
		switch n {
		case jlm.FrontInputPixels, jlm.FrontInputSamples, jlm.FrontInputRows:
			if _, out, _ := frontProgram(c.Front.Graphs[i]); out.Of > first && out.Of < end {
				end = out.Of
			}
		}
	}
	local := func(b int32) int32 {
		if b == jlm.ChainBounds {
			return b
		}
		return b - int32(first)
	}
	mine := func(b int32) bool { return int(b) >= first && int(b) < end }
	for i, n := range c.Front.Names {
		_, out, enc := frontProgram(c.Front.Graphs[i])
		switch {
		case n == jlm.FrontInputFrames && out.Of == first:
			gs.SetVideo(enc)
		case n == jlm.FrontRows && len(out.From) > 0 && mine(out.From[0]):
			gs.SetHead(enc)
			if out.Prompt != nil {
				st.Span = *out.Prompt
			}
			st.Shape = out.Shape
			for _, b := range out.From[1:] {
				st.HeadFrom = append(st.HeadFrom, local(b))
			}
			g, _ := graph.DecodeUnverified([]byte(enc), -1)
			if g != nil && len(g.Out) == 1 {
				run.Out = uint32(g.Values[g.Out[0]].Width)
			}
		case n == jlm.FrontReadout && mine(int32(out.Of)):
			gs.SetReadout(enc)
			st.ReadoutRows, st.RowParts = uint32(out.ReadoutRows), uint32(out.RowParts)
		case n == jlm.FrontTap && len(out.From) == 1 && mine(out.From[0]):
			gs.AddTap(enc)
			st.Taps = append(st.Taps, stagedTap{Block: local(out.From[0])})
		}
	}
	ge := c.Geoms[first]
	run.Blocks, run.NEmbd, run.NFFN = uint32(end-first), ge.NEmbd, ge.NFFN
	run.NHead, run.NKVHead, run.HeadDim = ge.NHead, ge.NKVHead, ge.HeadDim
	run.Norm, run.Eps, run.AttnScale, run.Act, run.Window, run.VNorm = ge.Norm, ge.Eps, ge.AttnScale, ge.Act, ge.Window, ge.VNorm
	if ge.Rotary > 0 {
		run.Rope = c.Rotaries[ge.Rotary-1]
	}
	for j := range end - first {
		g := c.Geoms[first+j]
		if g.Whole {
			run.Full = append(run.Full, int32(j))
		}
		if g.Rows > 0 {
			cb := chainBlock{Rows: g.Rows, Width: int32(g.NEmbd)}
			for _, b := range g.From {
				cb.From = append(cb.From, local(b))
			}
			st.Chain = append(st.Chain, cb)
		}
		gs.SetBlock(j, c.Blocks.Graph(first+j))
	}
	run.First, run.Stated, run.Graphs = uint32(first), st, gs
	return run
}

// stagedIn is every input the container states, read back as runFor reads
// each.
func stagedIn(f *jlm.File) []blockRun {
	var out []blockRun
	for _, r := range []reads{readsPixels, readsSamples, readsRows} {
		if f.Config().Front.Reads(frontName(r)) {
			out = append(out, runFor(f, r))
		}
	}
	return out
}

func statedFor(f *jlm.File, r reads) *inputStatement { return runFor(f, r).Stated }
func blocksFor(f *jlm.File, r reads) uint32          { return runFor(f, r).Blocks }
func embdFor(f *jlm.File, r reads) uint32            { return runFor(f, r).NEmbd }
func outFor(f *jlm.File, r reads) uint32             { return runFor(f, r).Out }

// tableFor is every program the input r's rows run through: its entry, the
// rows program, the readout, a video's own entry, the blocks' graphs and the
// taps'.
func tableFor(f *jlm.File, r reads) *runGraphs { return runFor(f, r).Graphs }

// mustStated is s as the container states it.
func mustStated(t testing.TB, s *source) *jlm.Source {
	t.Helper()
	out, err := s.stated()
	if err != nil {
		t.Fatal(err)
	}
	return out
}
