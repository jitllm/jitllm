package jlm

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// FrontGraphs are the graphs of the model's parts outside its blocks where
// the converter states them, each as the graph package stores one
// (graph.Encode), by name (FrontGraphs.valid): the input rows, the head and
// its forms, a readout, and each prediction block's entry and head. The
// engine decodes a stated part's graph rather than building it. The
// thirty-first optional tail; see encodeConfig.
type FrontGraphs struct {
	Names  []string
	Graphs []string
}

// The parts a front statement names. A prediction block's parts are named
// with its index among the prediction blocks after a dot (predict.entry.0).
const (
	FrontEmbed           = "embed"
	FrontGiven           = "given"
	FrontHead            = "head"
	FrontHeadHidden      = "head.hidden"
	FrontCollapsed       = "head.collapsed"
	FrontCollapsedHidden = "head.collapsed.hidden"
	FrontOutNorm         = "outnorm"
	FrontPool            = "pool"
	FrontPredictEntry    = "predict.entry"
	FrontPredictHead     = "predict.head"
	FrontPredictHidden   = "predict.hidden"
)

// The programs outside the blocks that rows a request brings run through,
// each named by what it is; what it reads and where its rows go its own
// input and output ops state (graph.OpPicture, graph.OpSound, graph.OpRowsIn,
// graph.OpWrite). A model may state several of each but the inputs, one per
// thing a request may bring.
const (
	// FrontInputPixels reads a picture's pixels, FrontInputFrames a video's
	// frames as a group, FrontInputSamples a clip's samples and
	// FrontInputRows the rows a request hands in; each writes the rows the
	// block its output op names runs over.
	FrontInputPixels  = "input.pixels"
	FrontInputFrames  = "input.frames"
	FrontInputSamples = "input.samples"
	FrontInputRows    = "input.rows"
	// FrontRows reads blocks' rows and writes the prompt's rows at a span.
	FrontRows = "rows"
	// FrontReadout reads blocks' rows and writes the caller's output.
	FrontReadout = "readout"
	// FrontTap reads a block's rows and adds them into another block's.
	FrontTap = "tap"
)

// frontInput says n names a program a request's input is read by.
func frontInput(n string) bool {
	switch n {
	case FrontInputPixels, FrontInputFrames, FrontInputSamples, FrontInputRows:
		return true
	}
	return false
}

// OverRequestRows says the program named n runs over rows a request brings:
// an input, the rows a span writes, or a readout. Its dense tensors are
// its own; no token block and no head reads them.
func OverRequestRows(n string) bool { return frontInput(n) || n == FrontRows || n == FrontReadout }

// frontRepeated says a model may state the program named n more than once.
func frontRepeated(n string) bool { return n == FrontRows || n == FrontReadout || n == FrontTap }

// FrontPredict is prediction block i's part named part (FrontPredictEntry,
// FrontPredictHead, FrontPredictHidden).
func FrontPredict(part string, i int) string { return part + "." + strconv.Itoa(i) }

func encodeFrontGraphs(w *wbuf, g *FrontGraphs) {
	w.u32(uint32(len(g.Names)))
	for i, n := range g.Names {
		w.str(n)
		w.str(g.Graphs[i])
	}
}

func decodeFrontGraphs(r *rbuf) FrontGraphs {
	var g FrontGraphs
	// A part is at least its name's length and its graph's.
	for range r.count(8) {
		g.Names = append(g.Names, r.str())
		g.Graphs = append(g.Graphs, r.str())
	}
	return g
}

// valid refuses a statement naming a part twice, a part no model has, a
// prediction block past the predict blocks there are, or an empty graph.
func (g *FrontGraphs) valid(predict int) error {
	if len(g.Names) != len(g.Graphs) {
		return fmt.Errorf("jlm: %d front parts named for %d graphs", len(g.Names), len(g.Graphs))
	}
	parts := []string{FrontEmbed, FrontGiven, FrontHead, FrontHeadHidden, FrontCollapsed, FrontCollapsedHidden, FrontOutNorm,
		FrontPool}
	for i, n := range g.Names {
		if slices.Contains(g.Names[:i], n) && !frontRepeated(n) {
			return fmt.Errorf("jlm: the front part %q is stated twice", n)
		}
		if len(g.Graphs[i]) == 0 || len(g.Graphs[i]) > MaxBlockGraph {
			return fmt.Errorf("jlm: the front part %q's graph is %d bytes", n, len(g.Graphs[i]))
		}
		if slices.Contains(parts, n) || frontInput(n) || frontRepeated(n) {
			continue
		}
		part, at, ok := strings.Cut(n[min(len(n), len("predict.")):], ".")
		k, err := strconv.Atoi(at)
		if !ok || !strings.HasPrefix(n, "predict.") || err != nil || strconv.Itoa(k) != at ||
			!slices.Contains([]string{"entry", "head", "hidden"}, part) {
			return fmt.Errorf("jlm: %q names no front part", n)
		}
		if k >= predict {
			return fmt.Errorf("jlm: the front part %q names prediction block %d of %d", n, k, predict)
		}
	}
	return nil
}

// Graph is the stated graph of the part named name, empty where the
// converter states none.
func (g *FrontGraphs) Graph(name string) string {
	if i := slices.Index(g.Names, name); i >= 0 {
		return g.Graphs[i]
	}
	return ""
}

// Stated reports whether the converter states the parts a token runs
// through: any part but the programs a request's input runs through.
func (g *FrontGraphs) Stated() bool {
	for _, n := range g.Names {
		if !frontInput(n) && !frontRepeated(n) {
			return true
		}
	}
	return false
}

// Reads reports whether a program named name reads a request's input.
func (g *FrontGraphs) Reads(name string) bool { return slices.Contains(g.Names, name) }

// Named is every stated graph of the parts named name, in their order.
func (g *FrontGraphs) Named(name string) []string {
	var out []string
	for i, n := range g.Names {
		if n == name {
			out = append(out, g.Graphs[i])
		}
	}
	return out
}
