package convert

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"slices"
	"strings"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/tok/jinja"
)

// hfBlockRun is one run of a safetensors model's blocks: the prefix its
// tensors carry before the block's index, and the role each name past the
// index takes.
type hfBlockRun struct {
	prefix string
	// graph is what this run's blocks compute, stated in the one language.
	graph *mjGraph
	roles map[string]jlm.Role
	// model are the run's tensors of no block, by the name the source gives
	// them: a projector's matrices and a position table are the run's as
	// much as its blocks' norms are, and nothing about their roles says so.
	model map[string]jlm.Role
}

// mjBlockRun is a run of blocks as a statement names it: Prefix the name a
// block's tensors carry before its index, and Map the role each name past the
// index takes.
type mjBlockRun struct {
	Prefix string            `json:"prefix"`
	Map    map[string]string `json:"map"`
	// Model are the run's tensors of no block, by their whole name.
	Model map[string]string `json:"model"`
	// Graph is what its blocks compute, in the same language the token
	// blocks' graph is stated in. A block is stated as a block whatever its
	// graph reads.
	Graph *mjGraph `json:"graph"`
}

// runBlocks is how many blocks the source carries under a run's prefix: one
// past the highest index it names, so a run with a gap still reaches its last
// block rather than stopping at the gap.
func runBlocks(names []string, prefix string) int {
	most := -1
	for _, n := range names {
		if !strings.HasPrefix(n, prefix) {
			continue
		}
		i, _, err := leadingIndex(n, n[len(prefix):])
		if err != nil {
			continue
		}
		if int(i) > most {
			most = int(i)
		}
	}
	return most + 1
}

// mjPictureSide is a model's picture blocks as a statement names them:
// Projector the library statement that runs them, and each of Layers, Embd,
// Heads, FFN, PatchSize, Square, ProjDim, Scale and Eps an expression over the
// source's own configuration.
type mjPictureSide struct {
	Projector string `json:"projector"`
	Layers    string `json:"layers"`
	Embd      string `json:"embd"`
	Heads     string `json:"heads"`
	FFN       string `json:"ffn"`
	PatchSize string `json:"patch_size"`
	Square    string `json:"square"`
	ProjDim   string `json:"proj_dim"`
	Scale     string `json:"scale"`
	Eps       string `json:"eps"`
	// GELU says the blocks' activation is the error function's, as the
	// source states it; an expression over the configuration.
	GELU string `json:"gelu"`
	// Mean and Std are the three channels a picture is normalised by, each
	// an expression. A publisher's processor config states them; where it
	// states none the expression names the class's own default, which is
	// what its reference processor uses.
	Mean []string `json:"mean"`
	Std  []string `json:"std"`
}

// processorNormalisation reads the publisher's processor config beside the
// source and takes the channels it states over the ones the statement named.
// A statement names the class's own default, which is what its reference
// processor uses; a checkpoint whose processor states its own is normalised
// by that, since the weights were trained under it.
func processorNormalisation(dir hfDir, v *vision) error {
	raw, err := dir.read("preprocessor_config.json")
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("convert: %w", err)
	}
	var p processorNormalisationP
	if err := json.Unmarshal(raw, &p); err != nil {
		return fmt.Errorf("convert: %s: %w", dir.path("preprocessor_config.json"), err)
	}
	for _, c := range []processorNormalisationRow{{"image_mean", p.Mean, &v.Mean}, {"image_std", p.Std, &v.Std}} {
		if len(c.from) == 0 {
			continue
		}
		if len(c.from) != 3 {
			return fmt.Errorf("convert: %s states %d channels of %s", dir.path("preprocessor_config.json"), len(c.from), c.what)
		}
		copy(c.to[:], c.from)
	}
	for i, x := range v.Std {
		if x == 0 {
			return fmt.Errorf("convert: %s divides channel %d by a standard deviation of zero",
				dir.path("preprocessor_config.json"), i)
		}
	}
	return nil
}

type processorNormalisationRow struct {
	what string
	from []float32
	to   *[3]float32
}

type processorNormalisationP struct {
	Mean []float32 `json:"image_mean"`
	Std  []float32 `json:"image_std"`
}

// ownerOf is the inventory the statement that names tensor name binds it to:
// a run's, where a run states it, and the token blocks' otherwise. It is the
// statement that decides, never what the tensor is called.
func (a *hfArch) ownerOf(name string) jlm.Owner {
	for _, run := range a.blockRuns {
		if _, ok := run.model[name]; ok {
			return jlm.OwnerOther
		}
		if strings.HasPrefix(name, run.prefix) {
			return jlm.OwnerOther
		}
	}
	return jlm.OwnerTokens
}

// pageIn is the page block li of inventory own reads its weights from. The
// token blocks may share pages, which their statement says (Config.WeightsOf);
// another inventory's blocks read the page of their own index, counted within
// their own array.
func pageIn(c *jlm.Config, li int, own jlm.Owner) int {
	if own == jlm.OwnerTokens {
		return c.PageOf(li)
	}
	return li
}

// ownTensors says which inventory binds each of a source's tensors. It is
// idempotent and is run again wherever a statement has added tensors of its
// own, so no producer has to remember. Until a
// container states it, the only thing that says so for a tensor read from a
// picture's own file is what its role is called, so this is the one place on
// the writing side that reads the role for it -- as Open is the one place on
// the reading side. Every filter past here asks the tensor.
func ownTensors(s *source) {
	for i := range s.Tensors {
		t := &s.Tensors[i]
		if t.Role.InRun() {
			t.Owner = jlm.OwnerOther
		}
	}
}

// runConfig is the configuration a run's blocks are stated under: their
// geometry, and nothing of the token blocks'. The token blocks' config says
// what a token runs; a run's blocks are a different width, a different count
// and attend both ways, so a graph of theirs is built under their own.
func runConfig(v *vision) *jlm.Config {
	heads := v.NHead
	if heads == 0 {
		heads = 1
	}
	c := &jlm.Config{
		NLayer: v.NLayer, NEmbd: v.NEmbd, NHead: v.NHead, NKVHead: v.NHead,
		HeadDim: v.NEmbd / heads, NFFN: v.NFFN, RMSEps: v.Eps,
	}
	// Every row of a picture reads every other: its blocks are no token's.
	c.Flags |= jlm.FlagNonCausal
	if v.Statement != nil {
		// The activation its blocks apply, as the RUN states it.
		c.Acts = []jlm.Expr{v.Blocks.Act}
		// And the rotary they turn by. A run's rotary is its own: stated here,
		// a rope turns by the run's grid, and left out it would turn by
		// nothing -- NRot 0 over a base of 0, which runs and rotates nothing.
		b := &v.Blocks
		c.RopeBase = b.Rope.Base
		for _, run := range b.Rope.Runs {
			c.NRot += 2 * uint32(run.Pairs)
		}
		if b.Rope.Neox {
			c.Flags |= jlm.FlagRopeNeox
		}
		if b.HeadDim != 0 {
			c.HeadDim = b.HeadDim
		}
		if b.NHead != 0 {
			c.NHead, c.NKVHead = b.NHead, b.NKVHead
		}
		// Which of its blocks attend within their row's window and which the
		// whole picture. A windowed block's attention is local, which is what
		// a config says with a window per block, so a statement names it by
		// the fact every block statement already reads.
		if b.Window > 0 {
			c.Windows = make([]uint32, v.NLayer)
			for i := range c.Windows {
				if !slices.Contains(b.Full, int32(i)) {
					c.Windows[i] = uint32(b.Window)
				}
			}
		}
	}
	return c
}

// stateRunGraphs states the graphs of every block a run covers into the run
// itself: Of[j] names the graph of its jth block, built at that block's place
// in its own inventory and at its place in the model's one block space, which
// are two numbers (blockGraphOf). A run that states a graph language states
// one for every block it covers.
func stateRunGraphs(run hfBlockRun, rc *jlm.Config, s *source, blocks, base int, src jinja.Value,
	names tensorNames, taken map[string]bool) (*jlm.BlockGraphs, error) {
	if run.graph == nil {
		return nil, nil
	}
	used, err := usedGraphs(run.graph)
	if err != nil {
		return nil, err
	}
	out := &jlm.BlockGraphs{}
	at := map[string]uint16{}
	for j := range blocks {
		bg, _, err := blockGraphOf(rc, s, j, base+j, jlm.OwnerOther, run.graph, used, src, names, taken)
		if err != nil {
			return nil, fmt.Errorf("convert: the run at %q: block %d: %w", run.prefix, j, err)
		}
		b, err := graph.Encode(bg)
		if err != nil {
			return nil, err
		}
		i, ok := at[string(b)]
		if !ok {
			if len(out.Graphs) > math.MaxUint16 {
				return nil, fmt.Errorf("convert: the run at %q states more than %d distinct graphs", run.prefix, math.MaxUint16)
			}
			i = uint16(len(out.Graphs))
			at[string(b)] = i
			out.Graphs = append(out.Graphs, string(b))
		}
		out.Of = append(out.Of, i)
	}
	return out, nil
}
