package cpudev

import (
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/graph"
)

// KVConvDevice is a device converting a history's rows: narrowing the
// floats f of head rows hd wide into the history's bytes h, or widening h
// into f, reporting whether it served them.
type KVConvDevice interface {
	Convert(narrow bool, hd int, f []float32, h []byte) bool
}

// HeadDevice is a device running the head and the samplers: the head over a
// row (Head) or a call's rows (HeadRows), the output norm alone, a label
// pick, the greedy token, a draw at a uniform, a draw's distribution (every
// draw's, Mirostat's and the infill sampler's among them), a constrained
// draw's mask, the log-softmax with its most likely tokens and a
// label readout's distribution over a question's options (Decide:
// graph.DecisionScores' inputs and outputs, in their order), adaptive-p's
// transform of a draw's distribution (Adaptive: graph.SampleAdaptive's) and
// one stage of a sampler chain in an order of its own (Stage:
// graph.SampleStage's).
//
// A head reads a residual of the instance's planes (PartsPlan.Planes): a
// row's at x[k*D] for Head, and n rows of plane k from x[k*plane] for
// HeadRows.
type HeadDevice interface {
	Head(x, logits, hidden []float32) device.Decline
	HeadRows(x, logits, hidden []float32, n, plane int) device.Decline
	OutNorm(dst, x []float32, n int) device.Decline
	Pick(x []float32, ids []int32, vals []float32) device.Decline
	Greedy(logits []float32) (int32, bool)
	Draw(logits []float32, a graph.DrawArgs, u float32) (int32, bool)
	Dist(logits []float32, a graph.DrawArgs, pall []float32) (dense bool, ids []uint32, vals []float32, ok bool)
	Mask(dst, logits, mask []float32) bool
	Logprobs(logits []float32, n int) (row []float32, ids []uint32, ok bool)
	Decide(vals, keep, params, prior, probs, stats []float32) bool
	Adaptive(p []float32, ids []uint32, cand []float32, w [6]float32, logits, q, pd []float32) (sum, weight float32, ok bool)
	Stage(logits, p []float32, ids []uint32, cand []float32, a graph.DrawArgs, w [4]float32, out []float32) bool
	Keep(logits, p []float32, ids []uint32, cand []float32, w [2]float32, out []float32) bool
}

// EntryDevice is a device writing a prediction block's entry: `rows` rows
// of z, the rows the block reads, from the tokens toks and the trunk's
// hidden rows x, reporting why it did not serve them.
type EntryDevice interface {
	Entry(z, x []float32, toks []int32, rows int) device.Decline
}

// TablesDevice is a device writing a call's rotary tables: row i at the
// cache position desc[2i], its sequence's marks from desc[2i+1] in marks,
// into each of cs's tables; SetGrid makes them a grid table's over a picture, its
// request req and its rows pos.
type TablesDevice interface {
	Tables(desc, marks []uint32, cs graph.RopeTables) error
	SetGrid(req, pos []uint32)
}

// InputsDevice is a device writing a call's input rows: the vocabulary rows
// of toks at positions pos into x and, where the model has them, their
// per-layer inputs into ple (Embed), or an embedding span's given rows with
// what the model adds to them (Given), each reporting why it did not serve
// them. The rows of residual plane k are written from x[k*plane]
// (PartsPlan.InPlanes of them).
type InputsDevice interface {
	Embed(x, ple []float32, toks []int32, pos []int, plane int) device.Decline
	Given(x, ple, rows []float32, toks []int32, pos []int, plane int) device.Decline
}

// PoolDevice is a device reading an embedding model's readout: the pooled
// row of a call's n rows of x into out, normalised as norm asks
// (EmbedNorm's codes; 2 is unit length) -- with raw, the row before
// the dense heads -- reporting whether it served it; or a marker head's, the
// scores of the rows the request words req name.
type PoolDevice interface {
	Pool(x []float32, n int, req []uint32, out []float32, raw bool, norm float32) bool
}
