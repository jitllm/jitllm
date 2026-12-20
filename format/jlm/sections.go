package jlm

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"slices"
)

// The encoders and decoders for the container's own sections. One encoding
// for every section: little-endian fixed widths; a string is u32 length then
// bytes; a slice is u32 count then elements. There is no tag or type byte
// inside a record: the schema files beside this one are the description, and
// the container's version says which revision of them to read.

type wbuf struct{ b []byte }

func (w *wbuf) u8(v uint8)    { w.b = append(w.b, v) }
func (w *wbuf) u16(v uint16)  { w.b = binary.LittleEndian.AppendUint16(w.b, v) }
func (w *wbuf) u32(v uint32)  { w.b = binary.LittleEndian.AppendUint32(w.b, v) }
func (w *wbuf) i32(v int32)   { w.u32(uint32(v)) }
func (w *wbuf) u64(v uint64)  { w.b = binary.LittleEndian.AppendUint64(w.b, v) }
func (w *wbuf) f32(v float32) { w.u32(math.Float32bits(v)) }
func (w *wbuf) bool(v bool) {
	if v {
		w.u8(1)
	} else {
		w.u8(0)
	}
}
func (w *wbuf) str(s string) { w.u32(uint32(len(s))); w.b = append(w.b, s...) }

type rbuf struct {
	b   []byte
	err error
}

// want is the one bounds check. A container is untrusted input: every
// accessor goes through here, the error is sticky, and a short read yields a
// zero rather than a panic.
func (r *rbuf) want(n int) bool {
	if r.err != nil {
		return false
	}
	if len(r.b) < n {
		r.err = fmt.Errorf("jlm: section truncated: wanted %d bytes, %d left", n, len(r.b))
		return false
	}
	return true
}
func (r *rbuf) u8() uint8 {
	if !r.want(1) {
		return 0
	}
	v := r.b[0]
	r.b = r.b[1:]
	return v
}
func (r *rbuf) u16() uint16 {
	if !r.want(2) {
		return 0
	}
	v := binary.LittleEndian.Uint16(r.b)
	r.b = r.b[2:]
	return v
}
func (r *rbuf) u32() uint32 {
	if !r.want(4) {
		return 0
	}
	v := binary.LittleEndian.Uint32(r.b)
	r.b = r.b[4:]
	return v
}
func (r *rbuf) u64() uint64 {
	lo := uint64(r.u32())
	return lo | uint64(r.u32())<<32
}
func (r *rbuf) i32() int32   { return int32(r.u32()) }
func (r *rbuf) f32() float32 { return math.Float32frombits(r.u32()) }
func (r *rbuf) bool() bool   { return r.u8() != 0 }
func (r *rbuf) str() string {
	n := int(r.u32())
	// Size nothing from untrusted input: the length is checked against what
	// is left, before any allocation.
	if !r.want(n) {
		return ""
	}
	s := string(r.b[:n])
	r.b = r.b[n:]
	return s
}

// count reads a slice length and refuses one the remaining bytes cannot hold,
// given a minimum per element. Same rule as str, one level up.
func (r *rbuf) count(minPer int) int {
	n := int(r.u32())
	if r.err != nil {
		return 0
	}
	if n < 0 || (minPer > 0 && n > len(r.b)/minPer) {
		r.err = fmt.Errorf("jlm: section claims %d elements, %d bytes left", n, len(r.b))
		return 0
	}
	return n
}

// --- Config -------------------------------------------------------------

func encodeConfig(c *Config) []byte { return encodeConfigAt(c, Version) }

// encodeConfigAt encodes c as a version v container's record: a migration
// writes the version after the one it read (migrate.go). Write refuses a
// config that version cannot state (writeAt).
func encodeConfigAt(c *Config, v uint32) []byte {
	w := &wbuf{}
	// From v31 the record names no architecture; the slot stays, zero, so
	// nothing after it moves.
	if v >= 31 {
		w.u16(0)
	} else {
		w.u16(c.legacy)
	}
	for _, v := range []uint32{c.NLayer, c.NEmbd, c.NHead, c.NKVHead, c.HeadDim, c.NRot,
		c.NFFN, c.NVocab, c.NCtx, c.NExpert, c.NExpertUsed, c.NFFNExp, c.SWAWindow, c.SWAPeriod} {
		w.u32(v)
	}
	for _, v := range []float32{c.RMSEps, c.RopeBase, c.AttnFactor, c.EmbdScale, c.RopeBaseSWA} {
		w.f32(v)
	}
	w.u32(uint32(c.Flags))
	w.u32(c.NFFNShExp)
	for _, v := range []uint32{c.SSM.ConvKernel, c.SSM.Groups, c.SSM.Inner, c.SSM.StateSize, c.SSM.NHeadV} {
		w.u32(v)
	}
	w.u32(uint32(len(c.LayerKinds)))
	for _, k := range c.LayerKinds {
		w.u8(uint8(k))
	}
	for _, v := range c.RopeSections {
		w.u32(v)
	}
	// Fields are appended at the end; the version bump stops an older
	// container being decoded with a newer layout.
	w.f32(c.AttnSoftcap)
	w.f32(c.FinalSoftcap)
	w.f32(c.YarnFactor)
	w.u32(c.YarnOrigCtx)
	w.f32(c.YarnBetaFast)
	w.f32(c.YarnBetaSlow)
	w.f32(c.RopeLinear)
	// v23: MLA, the leading dense run, and the grouped router's three knobs.
	w.u32(c.HeadDimV)
	w.u32(c.NDenseLead)
	w.u32(c.QLoraRank)
	w.u32(c.KVLoraRank)
	w.f32(c.YarnLogMul)
	w.f32(c.ExpertScale)
	w.u32(c.NExpertGroup)
	w.u32(c.NExpertGroupUsed)
	// v28 to v32: the count of prediction blocks after the trunk, which v33
	// reads from the graph statement instead.
	if v >= 28 && v < 33 {
		n := c.legacyPredict
		if n == 0 {
			n = c.PredictionBlocks()
		}
		w.u32(n)
	}
	// The optional tails, each written when a field of it or of a later one
	// is set, costing no version bump: the record is length-delimited
	// (CfgLen), so an older reader stops before a tail it does not know, and
	// a model that sets none writes the bytes it did before the tails.
	//
	// Each tail implies every one before it, zeros and all, so a reader never
	// guesses which a lone tail is. The first is the mixture's interleave and
	// the attention temperature; the second the three scales (an older
	// reader drops a score scale, as it did before the field existed); the
	// third the q/k/v clamp; the fourth Flags2 with the shared-KV and
	// per-layer-embedding widths; the fifth the indexer's heads; the sixth
	// the predicted residual streams and the gate's sparsity; the seventh the
	// indexer's block selection; the eighth the hyper-connections, the
	// grouped output and the compressed blocks; the ninth the residual
	// attention, the latent mixture, the situ bounds, the decay bound and
	// the latent norm epsilon, which a model may set alone (an older reader
	// drops it and norms at RMSEps, as it did before the field existed). The
	// tenth, a decision model's head blocks and temperatures, implies the
	// first nine; an older reader drops it and runs the model as the
	// backbone it is, a model that generates.
	// Its first byte named a readout by code before the readouts were
	// stated: it is written zero and read as nothing.
	// The eleventh, the low-rank stream gate, the sparse attention's block
	// ratio and the n-gram embedding, implies the first ten.
	// The twelfth, a joint head's routing blocks and head epsilon, implies
	// the first eleven.
	// The thirteenth, the stated activations, implies the first twelve; an
	// older reader drops it and runs the activation its flags name. The
	// fourteenth, the router's stated score, implies the first thirteen; an
	// older reader drops it and routes by the gating its flags name. The
	// fifteenth, the router's stated weight, implies the first fourteen; an
	// older reader drops it and weighs by the router its flags name. The
	// sixteenth, the residual's stated streams, implies the first fifteen;
	// an older reader drops it and refuses the streams it cannot state. The
	// seventeenth, the statement revision with the sliding layers' rotary
	// magnitude and the layers a picture's rows see each other on, implies
	// the first sixteen; an older reader drops it.
	// The eighteenth, the activation quantization, implies the first
	// seventeen; an older reader drops it.
	// The nineteenth, the streams' expansions and writes, implies the first
	// eighteen; the twentieth, the selection, the first nineteen; the
	// twenty-first, the blocks' additions before their attention, the first
	// twenty. An older reader drops each.
	// The twenty-second, the streams' posts, implies the first twenty-one;
	// the twenty-third, the blocks' own geometries (Geoms), the first
	// twenty-two; the twenty-fourth, the delta rule's stated decay and gate,
	// the first twenty-three. An older reader drops each.
	// The twenty-fifth, a label readout's statement, implies the first
	// twenty-four; an older reader drops it and opens the model as the
	// backbone it is. The twenty-sixth, a marker head's prompt, implies the
	// first twenty-five, an empty label statement standing for none.
	// The twenty-seventh, a joint head's statement, implies the first
	// twenty-six, an empty marker prompt standing for none. The
	// twenty-eighth, the blocks' graphs, implies the first twenty-seven, a
	// joint head of zeros standing for none (an older reader builds a
	// decision graph no request reaches).
	// The twenty-ninth, the rotary's table and a picture's layout on it,
	// implies the first twenty-eight, no graphs standing for none. The
	// thirtieth, the stated generation defaults, implies the first
	// twenty-nine, an empty table standing for none; an older reader drops it
	// and generates as it did before the field existed. The thirty-first,
	// the parts' graphs outside the blocks, implies the first thirty, no
	// generation defaults standing for none. The thirty-second, the pages
	// blocks read their weights from, implies the first thirty-one, no
	// parts' graphs standing for none; an older reader drops it and finds
	// blocks whose graphs name weights they do not hold,
	// which its Open refuses. The thirty-third, each block's window,
	// implies the first thirty-two, no shared pages standing for none; an
	// older reader drops it and reads the windows its blocks' graphs state.
	// The thirty-fourth, a token classifier's labels, implies the first
	// thirty-three, no windows standing for none; an older reader drops it
	// and opens the model as the encoder it is. The thirty-fifth, the rows a
	// mean pool skips, implies the first thirty-four, no labels standing for
	// none; an older reader drops it and pools every row.
	// The thirty-sixth, the instruction a text is embedded in, implies the
	// first thirty-five, a pool of every row standing for none; an older
	// reader drops it and embeds the bare text.
	runs := v >= 35 && len(c.Runs) != 0
	wrap := runs || c.EmbedWrap != [2]string{}
	poolFrom := wrap || c.PoolFrom != 0
	tokenLabels := poolFrom || len(c.TokenLabels) != 0
	windows := tokenLabels || len(c.Windows) != 0
	shared := windows || len(c.WeightsOf) != 0
	front := shared || c.Front.Stated()
	gen := front || c.Generation != nil
	rope := gen || len(c.RopeTable) != 0 || c.PictureRope != (PictureRope{})
	graphs := rope || len(c.Blocks.Graphs) != 0 || len(c.Blocks.Of) != 0
	joint := graphs || c.JointHead != nil
	marker := joint || c.MarkerPrompt != nil
	labels := marker || c.DecisionLabels != nil
	delta := labels || c.DeltaDecay != nil || c.DeltaGate != nil
	geoms := delta || len(c.Geoms) != 0
	post := geoms || c.Streams.sharesWrites()
	pre := post || c.Streams.addsBefore()
	sel := pre || c.Selection != nil
	sw := sel || c.Streams.writesStreams()
	aq := sw || c.ActQuant != ActQuantNone
	rev := aq || c.Revision != 0 || c.RopeScaleSWA != 0 || len(c.BidirLayers) != 0
	streams := rev || c.Streams.N > 1
	weight := streams || len(c.RouterWeight.Terms) != 0
	score := weight || len(c.RouterScore.Terms) != 0
	acts := score || len(c.Acts) != 0 || len(c.ActLayers) != 0
	routing := acts || c.DecisionRouting != 0 || c.DecisionEps != 0
	ngram := routing || c.HCLowRank != 0 || c.SparseRatio != 0 || c.NGramBlock != 0
	dec := ngram || c.DecisionBlocks != 0 || c.DecisionHeadTokens != 0 || len(c.DecisionTemps) != 0 ||
		c.DecisionHeads != 0
	resAttn := dec || c.AttnResBlock != 0 || c.ExpertLatent != 0 || c.SituBeta != 0 || c.SituLinearBeta != 0 ||
		c.KDALowerBound != 0 || c.LatentNormEps != 0
	hyper := resAttn || c.HCMult != 0 || len(c.CompKinds) != 0
	blockSel := hyper || c.IdxBlock != 0 || c.IdxLocal != 0
	predicted := blockSel || c.PredStreams != 0 || c.NSparse != 0
	idx := predicted || c.IdxHeads != 0
	geom := idx || c.Flags2 != 0 || c.NKVShared != 0 || c.PLEDim != 0
	clamp := geom || c.ClampKQV != 0
	scales := clamp || c.AttnScale != 0 || c.ResidualScale != 0 || c.LogitScale != 0
	if scales || c.MoEStep != 0 || c.AttnTempScale != 0 || c.AttnTempFloor != 0 || c.AttnTempOffset != 0 {
		w.u32(c.MoEStep)
		w.f32(c.AttnTempScale)
		w.u32(c.AttnTempFloor)
		w.f32(c.AttnTempOffset)
	}
	if scales {
		w.f32(c.AttnScale)
		w.f32(c.ResidualScale)
		w.f32(c.LogitScale)
	}
	if clamp {
		w.f32(c.ClampKQV)
	}
	if geom {
		// Three slots an older writer filled with the sliding layers'
		// geometry; decodeConfigAt reads them into Geoms.
		w.u32(0)
		w.u32(0)
		w.u32(0)
		w.u32(uint32(c.Flags2))
		w.u32(c.NKVShared)
		w.u32(c.PLEDim)
	}
	if idx {
		w.u32(c.IdxHeads)
		w.u32(c.IdxHeadDim)
		w.u32(c.IdxTopK)
	}
	if predicted {
		w.u32(c.PredStreams)
		w.u32(c.NSparse)
		w.f32(c.SparseStd)
	}
	if blockSel {
		w.u32(c.IdxBlock)
		w.u32(c.IdxLocal)
	}
	if hyper {
		w.u32(c.HCMult)
		w.u32(c.HCIters)
		w.f32(c.HCEps)
		w.u32(c.OGroups)
		w.u32(c.OLoraRank)
		w.u32(c.CompRateCSA)
		w.u32(c.CompRateHCA)
		w.u32(c.NHashLayers)
		w.u32(uint32(len(c.CompKinds)))
		for _, k := range c.CompKinds {
			w.u8(uint8(k))
		}
	}
	if resAttn {
		w.u32(c.AttnResBlock)
		w.u32(c.ExpertLatent)
		w.f32(c.SituBeta)
		w.f32(c.SituLinearBeta)
		w.f32(c.KDALowerBound)
		w.f32(c.LatentNormEps)
	}
	if dec {
		w.u8(0)
		w.u32(c.DecisionBlocks)
		w.u32(c.DecisionHeadTokens)
		w.u32(c.DecisionHeads)
		w.u32(uint32(len(c.DecisionTemps)))
		for _, d := range c.DecisionTemps {
			w.u8(uint8(d.Type))
			w.u32(d.MinOptions)
			w.u32(d.MaxOptions)
			w.f32(d.T)
		}
	}
	if ngram {
		for _, v := range []uint32{c.HCLowRank, c.SparseRatio, c.NGramBlock, c.NGram, c.NGramHeadsPer,
			c.NGramRowDim, c.NGramConv, c.NGramEOS, c.NGramImage} {
			w.u32(v)
		}
		for _, a := range [][]uint64{c.NGramMul, c.NGramOff, c.NGramVoc} {
			w.u32(uint32(len(a)))
			for _, v := range a {
				w.u64(v)
			}
		}
	}
	if routing {
		w.u32(c.DecisionRouting)
		w.f32(c.DecisionEps)
	}
	if acts {
		encodeExprs(w, c)
	}
	if score {
		encodeExpr(w, &c.RouterScore)
	}
	if weight {
		encodeExpr(w, &c.RouterWeight)
	}
	if streams {
		encodeStreams(w, &c.Streams)
	}
	if rev {
		w.u8(c.Revision)
		w.f32(c.RopeScaleSWA)
		w.u32(uint32(len(c.BidirLayers)))
		for _, b := range c.BidirLayers {
			w.bool(b)
		}
	}
	if aq {
		w.u8(uint8(c.ActQuant))
	}
	if sw {
		encodeStreamWrites(w, &c.Streams)
	}
	if sel {
		encodeSelection(w, c.Selection)
	}
	if pre {
		encodeStreamPre(w, &c.Streams)
	}
	if post {
		encodeStreamPosts(w, &c.Streams)
	}
	if geoms {
		w.u32(uint32(len(c.Geoms)))
		for _, g := range c.Geoms {
			w.u32(g.NKVHead)
			w.u32(g.HeadDim)
			w.u32(g.NRot)
			w.u32(g.NFFN)
		}
	}
	if delta {
		encodePrograms(w, []*Program{c.DeltaDecay, c.DeltaGate})
	}
	if labels {
		l := c.DecisionLabels
		if l == nil {
			l = &DecisionLabels{}
		}
		encodeDecisionLabels(w, l)
	}
	if marker {
		p := c.MarkerPrompt
		if p == nil {
			p = &MarkerPrompt{}
		}
		encodeMarkerPrompt(w, p)
	}
	if joint {
		j := c.JointHead
		if j == nil {
			j = &JointHead{}
		}
		encodeJointHead(w, j)
	}
	if graphs {
		encodeBlockGraphs(w, &c.Blocks)
	}
	if rope {
		w.u32(uint32(len(c.RopeTable)))
		for _, p := range c.RopeTable {
			w.u8(uint8(p.Axis))
			w.u32(uint32(p.Freq))
		}
		for _, x := range c.PictureRope.Axes {
			for _, t := range [...]PicTerm{x.Base, x.Mul, x.Div, x.Mod} {
				w.u8(uint8(t))
			}
			w.bool(x.Pos)
		}
		w.bool(c.PictureRope.Side)
	}
	if gen {
		// No draw stated is the zero record, which no draw is (its
		// repetition penalty is 0).
		g := c.Generation
		if g == nil {
			g = &Generation{}
		}
		encodeGeneration(w, g)
	}
	if front {
		encodeFrontGraphs(w, &c.Front)
	}
	if shared {
		w.u32(uint32(len(c.WeightsOf)))
		for _, p := range c.WeightsOf {
			w.u32(p)
		}
	}
	if windows {
		w.u32(uint32(len(c.Windows)))
		for _, n := range c.Windows {
			w.u32(n)
		}
	}
	if tokenLabels {
		encodeStrs(w, c.TokenLabels)
	}
	if poolFrom {
		w.u32(c.PoolFrom)
	}
	if wrap {
		w.str(c.EmbedWrap[0])
		w.str(c.EmbedWrap[1])
	}
	if runs {
		encodeBlockRuns(w, c.Runs, v)
	}
	return w.b
}

func decodeConfig(b []byte) (*Config, error) { return decodeConfigAt(b, Version) }

// decodeConfigAt decodes the config record of a version v container: a
// migration reads an older one (migrate.go).
func decodeConfigAt(b []byte, v uint32) (*Config, error) {
	r := &rbuf{b: b}
	c := &Config{}
	if a := r.u16(); v < 31 {
		c.legacy = a
	}
	for _, p := range []*uint32{&c.NLayer, &c.NEmbd, &c.NHead, &c.NKVHead, &c.HeadDim, &c.NRot,
		&c.NFFN, &c.NVocab, &c.NCtx, &c.NExpert, &c.NExpertUsed, &c.NFFNExp, &c.SWAWindow, &c.SWAPeriod} {
		*p = r.u32()
	}
	for _, p := range []*float32{&c.RMSEps, &c.RopeBase, &c.AttnFactor, &c.EmbdScale, &c.RopeBaseSWA} {
		*p = r.f32()
	}
	c.Flags = Flags(r.u32())
	c.NFFNShExp = r.u32()
	for _, p := range []*uint32{&c.SSM.ConvKernel, &c.SSM.Groups, &c.SSM.Inner, &c.SSM.StateSize, &c.SSM.NHeadV} {
		*p = r.u32()
	}
	if n := r.count(1); n > 0 {
		c.LayerKinds = make([]LayerKind, n)
		for i := range c.LayerKinds {
			c.LayerKinds[i] = LayerKind(r.u8())
		}
	}
	for i := range c.RopeSections {
		c.RopeSections[i] = r.u32()
	}
	c.AttnSoftcap = r.f32()
	c.FinalSoftcap = r.f32()
	c.YarnFactor = r.f32()
	c.YarnOrigCtx = r.u32()
	c.YarnBetaFast = r.f32()
	c.YarnBetaSlow = r.f32()
	c.RopeLinear = r.f32()
	c.HeadDimV = r.u32()
	c.NDenseLead = r.u32()
	c.QLoraRank = r.u32()
	c.KVLoraRank = r.u32()
	c.YarnLogMul = r.f32()
	c.ExpertScale = r.f32()
	c.NExpertGroup = r.u32()
	c.NExpertGroupUsed = r.u32()
	// v28 to v32 carried the prediction blocks' count, which v33 reads from
	// the graph statement.
	if v >= 28 && v < 33 {
		c.legacyPredict = r.u32()
	}
	// The optional tails; see encodeConfig. Absent means all zero.
	if r.err == nil && len(r.b) > 0 {
		c.MoEStep = r.u32()
		c.AttnTempScale = r.f32()
		c.AttnTempFloor = r.u32()
		c.AttnTempOffset = r.f32()
	}
	if r.err == nil && len(r.b) > 0 {
		c.AttnScale = r.f32()
		c.ResidualScale = r.f32()
		c.LogitScale = r.f32()
	}
	if r.err == nil && len(r.b) > 0 {
		c.ClampKQV = r.f32()
	}
	var swa Geom
	if r.err == nil && len(r.b) > 0 {
		swa.HeadDim = r.u32()
		swa.NKVHead = r.u32()
		swa.NRot = r.u32()
		c.Flags2 = Flags2(r.u32())
		c.NKVShared = r.u32()
		c.PLEDim = r.u32()
	}
	if r.err == nil && len(r.b) > 0 {
		c.IdxHeads = r.u32()
		c.IdxHeadDim = r.u32()
		c.IdxTopK = r.u32()
	}
	if r.err == nil && len(r.b) > 0 {
		c.PredStreams = r.u32()
		c.NSparse = r.u32()
		c.SparseStd = r.f32()
	}
	if r.err == nil && len(r.b) > 0 {
		c.IdxBlock = r.u32()
		c.IdxLocal = r.u32()
	}
	if r.err == nil && len(r.b) > 0 {
		c.HCMult = r.u32()
		c.HCIters = r.u32()
		c.HCEps = r.f32()
		c.OGroups = r.u32()
		c.OLoraRank = r.u32()
		c.CompRateCSA = r.u32()
		c.CompRateHCA = r.u32()
		c.NHashLayers = r.u32()
		if n := r.count(1); n > 0 {
			c.CompKinds = make([]CompKind, n)
			for i := range c.CompKinds {
				c.CompKinds[i] = CompKind(r.u8())
			}
		}
	}
	if r.err == nil && len(r.b) > 0 {
		c.AttnResBlock = r.u32()
		c.ExpertLatent = r.u32()
		c.SituBeta = r.f32()
		c.SituLinearBeta = r.f32()
		c.KDALowerBound = r.f32()
		c.LatentNormEps = r.f32()
	}
	if r.err == nil && len(r.b) > 0 {
		r.u8()
		c.DecisionBlocks = r.u32()
		c.DecisionHeadTokens = r.u32()
		c.DecisionHeads = r.u32()
		if n := r.count(13); n > 0 {
			c.DecisionTemps = make([]DecisionTemp, n)
			for i := range c.DecisionTemps {
				d := &c.DecisionTemps[i]
				d.Type = QuestionType(r.u8())
				d.MinOptions = r.u32()
				d.MaxOptions = r.u32()
				d.T = r.f32()
			}
		}
	}
	if r.err == nil && len(r.b) > 0 {
		for _, p := range []*uint32{&c.HCLowRank, &c.SparseRatio, &c.NGramBlock, &c.NGram, &c.NGramHeadsPer,
			&c.NGramRowDim, &c.NGramConv, &c.NGramEOS, &c.NGramImage} {
			*p = r.u32()
		}
		for _, a := range []*[]uint64{&c.NGramMul, &c.NGramOff, &c.NGramVoc} {
			if n := r.count(8); n > 0 {
				*a = make([]uint64, n)
				for i := range *a {
					(*a)[i] = r.u64()
				}
			}
		}
	}
	if r.err == nil && len(r.b) > 0 {
		c.DecisionRouting = r.u32()
		c.DecisionEps = r.f32()
	}
	if r.err == nil && len(r.b) > 0 {
		decodeExprs(r, c)
	}
	if r.err == nil && len(r.b) > 0 {
		decodeExpr(r, &c.RouterScore)
	}
	if r.err == nil && len(r.b) > 0 {
		decodeExpr(r, &c.RouterWeight)
	}
	if r.err == nil && len(r.b) > 0 {
		decodeStreams(r, &c.Streams)
	}
	if r.err == nil && len(r.b) > 0 {
		c.Revision = r.u8()
		c.RopeScaleSWA = r.f32()
		for range r.count(1) {
			c.BidirLayers = append(c.BidirLayers, r.bool())
		}
	}
	if r.err == nil && len(r.b) > 0 {
		c.ActQuant = ActQuant(r.u8())
	}
	if r.err == nil && len(r.b) > 0 {
		decodeStreamWrites(r, &c.Streams)
	}
	if r.err == nil && len(r.b) > 0 {
		c.Selection = decodeSelection(r)
	}
	if r.err == nil && len(r.b) > 0 {
		decodeStreamPre(r, &c.Streams)
	}
	if r.err == nil && len(r.b) > 0 {
		decodeStreamPosts(r, &c.Streams)
	}
	if r.err == nil && len(r.b) > 0 {
		for range r.count(16) {
			c.Geoms = append(c.Geoms, Geom{NKVHead: r.u32(), HeadDim: r.u32(), NRot: r.u32(), NFFN: r.u32()})
		}
	}
	if r.err == nil && len(r.b) > 0 {
		ps := decodePrograms(r)
		if len(ps) != 2 && r.err == nil {
			r.err = fmt.Errorf("jlm: the delta rule's statement holds %d programs", len(ps))
		}
		if len(ps) == 2 {
			c.DeltaDecay, c.DeltaGate = ps[0], ps[1]
		}
	}
	if r.err == nil && len(r.b) > 0 {
		if l := decodeDecisionLabels(r); l.MaxOptions != 0 {
			c.DecisionLabels = l
		}
	}
	if r.err == nil && len(r.b) > 0 {
		if p := decodeMarkerPrompt(r); len(p.Nodes) > 0 {
			c.MarkerPrompt = p
		}
	}
	if r.err == nil && len(r.b) > 0 {
		if j := decodeJointHead(r); *j != (JointHead{}) {
			c.JointHead = j
		}
	}
	if r.err == nil && len(r.b) > 0 {
		c.Blocks = decodeBlockGraphs(r)
	}
	if r.err == nil && len(r.b) > 0 {
		for range r.count(5) {
			c.RopeTable = append(c.RopeTable, RopePair{Axis: int(r.u8()), Freq: int(r.u32())})
		}
		for a := range c.PictureRope.Axes {
			x := &c.PictureRope.Axes[a]
			for _, t := range [...]*PicTerm{&x.Base, &x.Mul, &x.Div, &x.Mod} {
				*t = PicTerm(r.u8())
			}
			x.Pos = r.bool()
		}
		c.PictureRope.Side = r.bool()
	}
	if r.err == nil && len(r.b) > 0 {
		if g := decodeGeneration(r); *g != (Generation{}) {
			c.Generation = g
		}
	}
	if r.err == nil && len(r.b) > 0 {
		c.Front = decodeFrontGraphs(r)
	}
	if r.err == nil && len(r.b) > 0 {
		for range r.count(4) {
			c.WeightsOf = append(c.WeightsOf, r.u32())
		}
	}
	if r.err == nil && len(r.b) > 0 {
		for range r.count(4) {
			c.Windows = append(c.Windows, r.u32())
		}
	}
	if r.err == nil && len(r.b) > 0 {
		c.TokenLabels = decodeStrs(r)
	}
	if r.err == nil && len(r.b) > 0 {
		c.PoolFrom = r.u32()
	}
	if r.err == nil && len(r.b) > 0 {
		c.EmbedWrap = [2]string{r.str(), r.str()}
	}
	if r.err == nil && len(r.b) > 0 {
		c.Runs = decodeBlockRuns(r, v)
	}
	if r.err != nil {
		return nil, r.err
	}
	if c.Generation != nil {
		if err := c.Generation.Valid(); err != nil {
			return nil, err
		}
	}
	if err := c.olderGeoms(swa); err != nil {
		return nil, err
	}
	if err := c.ropeTableValid(); err != nil {
		return nil, err
	}
	if err := c.geomsValid(); err != nil {
		return nil, err
	}
	if err := c.deltaValid(); err != nil {
		return nil, err
	}
	if err := exprsValid(c); err != nil {
		return nil, err
	}
	if err := c.Streams.valid(int(c.TextBlocks())); err != nil {
		return nil, err
	}
	if err := c.Selection.valid(int(c.TextBlocks()), func(li int) bool { return li < len(c.CompKinds) && c.CompKinds[li] != CompNone }); err != nil {
		return nil, err
	}
	if c.ActQuant > ActQuantRowInt8 {
		return nil, fmt.Errorf("jlm: activation quantization %d is not one this format defines", c.ActQuant)
	}
	if n := len(c.BidirLayers); n != 0 && n != int(c.NLayer) {
		return nil, fmt.Errorf("jlm: %d layers' bidirectional statement for %d layers", n, c.NLayer)
	}
	if err := ngramValid(c); err != nil {
		return nil, err
	}
	if err := c.Front.valid(int(c.PredictionBlocks())); err != nil {
		return nil, err
	}
	if err := c.Blocks.valid(c.statedBlocks()); err != nil {
		return nil, err
	}
	if err := c.windowsValid(); err != nil {
		return nil, err
	}
	if err := c.weightsOfValid(); err != nil {
		return nil, err
	}
	if err := c.olderStatements(); err != nil {
		return nil, err
	}
	// One kind per layer or none at all: a short array would leave the tail
	// reading as LayerNone, and the graph would run nothing for those layers.
	if n := len(c.LayerKinds); n != 0 && uint32(n) != c.NLayer {
		return nil, fmt.Errorf("jlm: %d layer kinds for %d layers", n, c.NLayer)
	}
	for i, k := range c.LayerKinds {
		if !k.Attends() && !k.Recurrent() {
			return nil, fmt.Errorf("jlm: layer %d has kind %d, which this format does not define", i, k)
		}
	}
	// The compression kinds are one per layer too, or none.
	if n := len(c.CompKinds); n != 0 && uint32(n) != c.NLayer {
		return nil, fmt.Errorf("jlm: %d compression kinds for %d layers", n, c.NLayer)
	}
	for _, d := range c.DecisionTemps {
		if d.Type > QuestionNoul || !(d.T > 0) {
			return nil, fmt.Errorf("jlm: decision temperature %v for %v is not a positive temperature of a question type", d.T, d.Type)
		}
	}
	for i, k := range c.CompKinds {
		if k > CompHCA {
			return nil, fmt.Errorf("jlm: layer %d has compression kind %d, which this format does not define", i, k)
		}
	}
	// The MLA block is all-or-nothing: a rank with no rope width would
	// attend over a key of the wrong length, fluently.
	if c.KVLoraRank != 0 {
		switch {
		case c.NRot == 0:
			return nil, fmt.Errorf("jlm: kv_lora_rank %d with no rotary head width", c.KVLoraRank)
		case c.NRot >= c.HeadDim:
			return nil, fmt.Errorf("jlm: rotary width %d leaves no un-rotated half of a %d-wide head",
				c.NRot, c.HeadDim)
		case c.HeadDimV == 0:
			return nil, fmt.Errorf("jlm: kv_lora_rank %d with no value head width", c.KVLoraRank)
		}
	}
	// A group count that does not divide the experts would leave a ragged
	// final group whose score means something different from the others'.
	if c.NExpertGroup > 1 {
		switch {
		case c.NExpert%c.NExpertGroup != 0:
			return nil, fmt.Errorf("jlm: %d experts do not divide into %d groups",
				c.NExpert, c.NExpertGroup)
		case c.NExpertGroupUsed == 0 || c.NExpertGroupUsed > c.NExpertGroup:
			return nil, fmt.Errorf("jlm: %d of %d expert groups selected",
				c.NExpertGroupUsed, c.NExpertGroup)
		}
	}
	// Two readouts at once is not a model anyone ships; refusing it keeps
	// Flags.Pooling a function rather than a precedence rule.
	if n := bitsSet(c.Flags & (FlagPoolMean | FlagPoolCLS | FlagPoolLast)); n > 1 {
		return nil, fmt.Errorf("jlm: %d pooling kinds set; an embedding has one", n)
	}
	if c.NDenseLead > c.NLayer {
		return nil, fmt.Errorf("jlm: %d leading dense blocks in a %d-block model", c.NDenseLead, c.NLayer)
	}
	// A temperature with no floor divides by zero at every position.
	if c.AttnTempScale != 0 && c.AttnTempFloor == 0 {
		return nil, fmt.Errorf("jlm: attention temperature %g with no floor", c.AttnTempScale)
	}
	// A scale is a positive finite number or zero (meaning the default); a
	// negative logit scale would flip every argmax and read as a model.
	for _, v := range []float32{c.AttnScale, c.ResidualScale, c.LogitScale, c.ClampKQV} {
		if !(v >= 0) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("jlm: scale %g in the config record", v)
		}
	}
	// A shared run that leaves no layer to share from, or a layer of one kind
	// with no earlier layer of its kind, attends to a history nobody wrote.
	if c.NKVShared != 0 {
		if c.NKVShared >= c.NLayer {
			return nil, fmt.Errorf("jlm: %d KV-sharing layers of %d", c.NKVShared, c.NLayer)
		}
		for b := int(c.NLayer - c.NKVShared); b < int(c.NLayer); b++ {
			if c.KVSource(b) < 0 {
				return nil, fmt.Errorf("jlm: KV-sharing block %d has no earlier block of its kind", b)
			}
		}
	}
	// A chunk of zero positions is a mask with no keys in it.
	if c.Flags.Has(FlagSWAChunked) && c.SWAWindow == 0 {
		return nil, fmt.Errorf("jlm: chunked attention with no chunk size")
	}
	return c, nil
}

func bitsSet(f Flags) int {
	n := 0
	for ; f != 0; f &= f - 1 {
		n++
	}
	return n
}

// --- before36 -------------------------------------------------------------

func encodeVision(v *before36) []byte {
	if v == nil {
		return nil
	}
	w := &wbuf{}
	for _, x := range []uint32{v.NLayer, v.NEmbd, v.NHead, v.NFFN, v.ImageSize, v.PatchSize,
		v.ProjDim, v.Scale} {
		w.u32(x)
	}
	w.f32(v.Eps)
	w.u16(v.Projector.Code)
	for i := 0; i < 3; i++ {
		w.f32(v.Mean[i])
	}
	for i := 0; i < 3; i++ {
		w.f32(v.Std[i])
	}
	w.u32(uint32(v.Flags))
	// The optional tail: a tiling preprocessor's crop count bounds, then the
	// window attention, each written only when it or a field after it is set,
	// so every earlier tower's section is byte-identical. The pixel bounds of
	// a tower read at its own size come third, and a tiler's tile size and
	// tolerance fourth.
	label := v.Projector.Name != "" || v.Audio != nil && v.Audio.Projector.Name != ""
	tile := v.TileSize != 0 || v.Tolerance != 0 || v.Audio != nil || v.Tower != nil || v.Motion != nil || label
	pix := v.MinPixels != 0 || v.MaxPixels != 0 || tile
	if v.MinTiles != 0 || v.MaxTiles != 0 || v.WinPattern != 0 || v.WinSize != 0 || pix {
		w.u32(v.MinTiles)
		w.u32(v.MaxTiles)
	}
	if v.WinPattern != 0 || v.WinSize != 0 || pix {
		w.u32(v.WinPattern)
		w.u32(v.WinSize)
	}
	if pix {
		w.u32(v.MinPixels)
		w.u32(v.MaxPixels)
	}
	if tile {
		w.u32(v.TileSize)
		w.f32(v.Tolerance)
	}
	switch {
	case v.Audio != nil:
		encodeAudio(w, v.Audio)
	case v.Tower != nil || v.Motion != nil || label:
		encodeAudio(w, &clipBefore36{})
	}
	// The motion denoiser before the vision tower's record, opened by its
	// tag: a container with no motion is the bytes it was.
	if v.Motion != nil {
		encodeMotion(w, v.Motion)
	}
	if v.Tower != nil {
		encodeTower(w, v.Tower)
	}
	// The audio tower after the vision tower's record, which a reader takes
	// whole: a container with no audio tower is the bytes it was.
	if a := v.Audio; a != nil && a.Tower != nil && v.Tower != nil {
		w.u32(a.MaxSamples)
		encodeTower(w, a.Tower)
	}
	// The video record last, after the audio tower's where there is one: a
	// container with no video is the bytes it was.
	if v.Tower != nil && v.Tower.Video != nil {
		encodeVideo(w, v.Tower.Video)
	}
	// The picture's geometry after it, each record opened by its own tag.
	if v.Tower != nil && v.Tower.Geometry != nil {
		encodeGeometry(w, v.Tower.Geometry)
		if v.Tower.Video != nil && v.Tower.Video.Frames != nil {
			encodeGeometry(w, v.Tower.Video.Frames)
		}
	}
	// The chain's grouping after them, opened by its own tag: a tower whose
	// chain groups no rows and whose blocks read no earlier block's is the
	// bytes it was.
	if ts := groupedTowers(v); len(ts) > 0 {
		encodeGroups(w, ts)
	}
	// The projectors' labels after them, opened by their tag: a container
	// written before them carries only the codes.
	if label {
		w.u32(labelTag)
		w.str(v.Projector.Name)
		name := ""
		if v.Audio != nil {
			name = v.Audio.Projector.Name
		}
		w.str(name)
	}
	// The towers' entry and head graphs last, opened by their own tag, with
	// what a picture's rows are beside them: a tower carrying none of the
	// three is the bytes it was. A chained tower stores no graphs and states
	// its shape, so the shape alone opens the record.
	if ts := graphTowers(v); slices.ContainsFunc(ts, func(t *Tower) bool {
		return t != nil && (t.EntryGraph != "" || t.HeadGraph != "" || t.Shape != nil ||
			t.Video != nil && t.Video.EntryGraph != "" || t.ReadoutGraph != "" ||
			slices.ContainsFunc(t.Chain, func(c ChainBlock) bool { return c.Graph != "" }) ||
			slices.ContainsFunc(t.Taps, func(p TowerTap) bool { return p.Graph != "" }))
	}) {
		encodeGraphs(w, ts)
	}
	return w.b
}

// labelTag opens the projectors' labels in the vision section's tail.
const labelTag = 0x7fc00004

// graphsTag opens the towers' entry and head graphs in the vision section's
// tail, after the labels: a quiet NaN of a payload no other tail record's is.
const graphsTag = 0x7fc00007

// graphsRecord is the graph record's revision: 6 carries a denoiser's readout
// as a graph, 5 a tower's taps, 4 a chained tower's blocks, 3 a video's entry
// beside the picture's, and 2 what a picture's rows are beside the graphs.
const graphsRecord = 6

// encodeGraphs writes each tower's entry and head graphs, in the order the
// towers were encoded.
func encodeGraphs(w *wbuf, ts []*Tower) {
	w.u32(graphsTag)
	w.u32(graphsRecord)
	w.u32(uint32(len(ts)))
	for _, t := range ts {
		w.str(t.EntryGraph)
		w.str(t.HeadGraph)
		if v := t.Video; v != nil {
			w.str(v.EntryGraph)
		} else {
			w.str("")
		}
		w.u32(uint32(len(t.Chain)))
		for i := range t.Chain {
			w.str(t.Chain[i].Graph)
		}
		w.u32(uint32(len(t.Taps)))
		for i := range t.Taps {
			w.str(t.Taps[i].Graph)
		}
		w.str(t.ReadoutGraph)
		w.bool(t.Shape != nil)
		if t.Shape != nil {
			sh := t.Shape
			for _, n := range [...]int32{sh.Patch, sh.Lead, sh.Tail, sh.Merge, sh.Window,
				sh.Marks, sh.Line, sh.Frame, sh.Trim, sh.Ends} {
				w.i32(n)
			}
			w.bool(sh.RowsAttend)
		}
	}
}

// decodeGraphs reads the graph record into the towers given, in the order
// they were encoded; a record for more towers than there are is refused.
func decodeGraphs(r *rbuf, ts []*Tower) {
	if tag := r.u32(); r.err == nil && tag != graphsTag {
		r.err = fmt.Errorf("jlm: tower graphs tagged %#x", tag)
		return
	}
	if rev := r.u32(); r.err == nil && rev != graphsRecord {
		r.err = fmt.Errorf("jlm: tower graphs of revision %d, which this build does not read", rev)
		return
	}
	n := r.u32()
	if r.err == nil && int(n) > len(ts) {
		r.err = fmt.Errorf("jlm: graphs for %d towers and the container states %d", n, len(ts))
		return
	}
	for i := range int(n) {
		e, h, ve := r.str(), r.str(), r.str()
		if r.err != nil {
			return
		}
		ts[i].EntryGraph, ts[i].HeadGraph = e, h
		if v := ts[i].Video; v != nil {
			v.EntryGraph = ve
		} else if ve != "" {
			r.err = fmt.Errorf("jlm: tower %d carries a video's entry graph and states no video", i)
			return
		}
		cn := r.u32()
		if r.err == nil && int(cn) != len(ts[i].Chain) {
			r.err = fmt.Errorf("jlm: graphs for %d chained blocks and tower %d chains %d", cn, i, len(ts[i].Chain))
			return
		}
		for k := range int(cn) {
			ts[i].Chain[k].Graph = r.str()
		}
		tn := r.u32()
		if r.err == nil && int(tn) != len(ts[i].Taps) {
			r.err = fmt.Errorf("jlm: graphs for %d taps and tower %d taps %d", tn, i, len(ts[i].Taps))
			return
		}
		for k := range int(tn) {
			ts[i].Taps[k].Graph = r.str()
		}
		ro := r.str()
		if r.err != nil {
			return
		}
		ts[i].ReadoutGraph = ro
		if !r.bool() || r.err != nil {
			continue
		}
		sh := &TowerShape{}
		for _, f := range [...]*int32{&sh.Patch, &sh.Lead, &sh.Tail, &sh.Merge, &sh.Window,
			&sh.Marks, &sh.Line, &sh.Frame, &sh.Trim, &sh.Ends} {
			*f = r.i32()
		}
		sh.RowsAttend = r.bool()
		if r.err != nil {
			return
		}
		ts[i].Shape = sh
	}
}

func decodeVision(b []byte) (*before36, error) {
	if len(b) == 0 {
		return nil, nil
	}
	r := &rbuf{b: b}
	v := &before36{}
	for _, p := range []*uint32{&v.NLayer, &v.NEmbd, &v.NHead, &v.NFFN, &v.ImageSize, &v.PatchSize,
		&v.ProjDim, &v.Scale} {
		*p = r.u32()
	}
	v.Eps = r.f32()
	v.Projector = Projector{Code: r.u16()}
	for i := 0; i < 3; i++ {
		v.Mean[i] = r.f32()
	}
	for i := 0; i < 3; i++ {
		v.Std[i] = r.f32()
	}
	v.Flags = Flags(r.u32())
	// The optional tail; absent is a tower that takes one square and has no
	// windows.
	if r.err == nil && len(r.b) > 0 {
		v.MinTiles, v.MaxTiles = r.u32(), r.u32()
	}
	if r.err == nil && len(r.b) > 0 {
		v.WinPattern, v.WinSize = r.u32(), r.u32()
	}
	if r.err == nil && len(r.b) > 0 {
		v.MinPixels, v.MaxPixels = r.u32(), r.u32()
	}
	if r.err == nil && len(r.b) > 0 {
		v.TileSize, v.Tolerance = r.u32(), r.f32()
	}
	if r.err == nil && len(r.b) > 0 {
		if v.Audio = decodeAudio(r); v.Audio.NLayer == 0 {
			v.Audio = nil
		}
	}
	if r.err == nil && len(r.b) > 0 && tailTag(r) == motionTag {
		v.Motion = decodeMotion(r)
	}
	more := func() bool {
		t := tailTag(r)
		return r.err == nil && len(r.b) > 0 && t != labelTag && t != groupTag && t != graphsTag
	}
	if more() {
		v.Tower = decodeTower(r)
	}
	if more() && v.Audio != nil {
		v.Audio.MaxSamples = r.u32()
		v.Audio.Tower = decodeTower(r)
	}
	if more() && v.Tower != nil && tailTag(r) != geometryTag {
		v.Tower.Video = decodeVideo(r)
	}
	if more() && v.Tower != nil {
		v.Tower.Geometry = decodeGeometry(r)
	}
	if more() && v.Tower != nil && v.Tower.Video != nil {
		v.Tower.Video.Frames = decodeGeometry(r)
	}
	if r.err == nil && len(r.b) > 0 && tailTag(r) == groupTag {
		decodeGroups(r, towersOf(v))
	}
	if r.err == nil && len(r.b) > 0 && tailTag(r) == labelTag {
		r.u32()
		v.Projector.Name = r.str()
		if name := r.str(); v.Audio != nil {
			v.Audio.Projector.Name = name
		}
	}
	if r.err == nil && len(r.b) > 0 && tailTag(r) == graphsTag {
		decodeGraphs(r, graphTowers(v))
	}
	if r.err == nil && len(r.b) > 0 {
		r.err = fmt.Errorf("jlm: %d bytes after the vision section's last record", len(r.b))
	}
	if r.err != nil {
		return nil, r.err
	}
	if v.Tower != nil {
		if err := v.Tower.Valid(); err != nil {
			return nil, err
		}
	}
	if v.Audio != nil && v.Audio.Tower != nil {
		if err := v.Audio.Tower.Valid(); err != nil {
			return nil, fmt.Errorf("jlm: the audio tower: %w", err)
		}
	}
	if v.Motion != nil {
		if err := v.Motion.Valid(); err != nil {
			return nil, err
		}
	}
	return v, nil
}

// --- Vocab --------------------------------------------------------------

func encodeVocab(v *Vocab) []byte {
	if v == nil {
		return nil
	}
	w := &wbuf{}
	w.u8(uint8(v.Kind))
	w.u32(uint32(len(v.Tokens)))
	for _, t := range v.Tokens {
		w.str(t)
	}
	w.u32(uint32(len(v.Scores)))
	for _, s := range v.Scores {
		w.f32(s)
	}
	w.u32(uint32(len(v.Kinds)))
	for _, k := range v.Kinds {
		w.u8(uint8(k))
	}
	w.u32(uint32(len(v.Merges)))
	for _, m := range v.Merges {
		w.str(m.Left)
		w.str(m.Right)
	}
	w.u32(uint32(len(v.Added)))
	for _, a := range v.Added {
		w.i32(a.ID)
		w.str(a.Content)
		w.bool(a.Special)
		w.bool(a.LStrip)
		w.bool(a.RStrip)
		w.bool(a.Normalized)
		w.bool(a.SingleWord)
	}
	for _, id := range []int32{v.BOS, v.EOS, v.Unk, v.Pad, v.Sep, v.Mask} {
		w.i32(id)
	}
	for _, f := range []bool{v.AddBOS, v.AddEOS, v.AddSpacePrefix, v.ByteFallback, v.IgnoreMerges} {
		w.bool(f)
	}
	w.u32(uint32(len(v.Pre)))
	for _, op := range v.Pre {
		w.u8(uint8(op.Kind))
		w.bool(op.Contractions)
		w.bool(op.CaseFold)
		w.bool(op.LetterMarks)
		w.u8(op.DigitGroup)
		w.bool(op.UseRegex)
		w.bool(op.AddPrefixSpace)
		w.bool(op.Individual)
		w.str(op.Behavior)
		w.bool(op.CaseRuns)
		w.bool(op.SuffixContract)
		w.bool(op.PunctSlash)
		w.bool(op.HanRuns)
	}
	w.str(v.PreName)
	w.u32(uint32(len(v.Templates)))
	for _, t := range v.Templates {
		w.str(t.Name)
		w.str(t.Body)
	}
	// The optional tails, each written only when it holds something (or a
	// later one follows), so every vocabulary without one writes the bytes it
	// wrote before. First one flag per op, then the stop ids.
	tools := len(v.Tools.Calls) > 0
	patterns := false
	for _, op := range v.Pre {
		patterns = patterns || op.Kind == PrePattern
	}
	tail := len(v.Stop) > 0 || tools || patterns
	for _, op := range v.Pre {
		tail = tail || op.PunctNoNewline
	}
	if tail {
		w.u32(uint32(len(v.Pre)))
		for _, op := range v.Pre {
			w.bool(op.PunctNoNewline)
		}
	}
	if len(v.Stop) > 0 || tools || patterns {
		w.u32(uint32(len(v.Stop)))
		for _, id := range v.Stop {
			w.i32(id)
		}
	}
	// Then the tool-call form, as JSON: a record of templates that grows
	// with what forms state, read by name.
	if tools {
		// Strings, lists of them and a string map: nothing in it fails to
		// marshal.
		b, _ := json.Marshal(v.Tools)
		w.str(string(b))
	} else if patterns {
		w.str("")
	}
	// Then each op's pattern and invert flag, written only when a stage is a
	// pattern.
	if patterns {
		w.u32(uint32(len(v.Pre)))
		for _, op := range v.Pre {
			w.str(op.Pattern)
			w.bool(op.Invert)
		}
	}
	return w.b
}

func decodeVocab(b []byte) (*Vocab, error) {
	if len(b) == 0 {
		return nil, nil
	}
	r := &rbuf{b: b}
	v := &Vocab{Kind: VocabKind(r.u8())}
	if n := r.count(4); n > 0 {
		v.Tokens = make([]string, n)
		for i := range v.Tokens {
			v.Tokens[i] = r.str()
		}
	}
	if n := r.count(4); n > 0 {
		v.Scores = make([]float32, n)
		for i := range v.Scores {
			v.Scores[i] = r.f32()
		}
	}
	if n := r.count(1); n > 0 {
		v.Kinds = make([]TokenKind, n)
		for i := range v.Kinds {
			v.Kinds[i] = TokenKind(r.u8())
		}
	}
	if n := r.count(8); n > 0 {
		v.Merges = make([]Merge, n)
		for i := range v.Merges {
			v.Merges[i].Left = r.str()
			v.Merges[i].Right = r.str()
		}
	}
	if n := r.count(13); n > 0 {
		v.Added = make([]AddedToken, n)
		for i := range v.Added {
			a := &v.Added[i]
			a.ID = r.i32()
			a.Content = r.str()
			a.Special, a.LStrip, a.RStrip = r.bool(), r.bool(), r.bool()
			a.Normalized, a.SingleWord = r.bool(), r.bool()
		}
	}
	for _, p := range []*int32{&v.BOS, &v.EOS, &v.Unk, &v.Pad, &v.Sep, &v.Mask} {
		*p = r.i32()
	}
	for _, p := range []*bool{&v.AddBOS, &v.AddEOS, &v.AddSpacePrefix, &v.ByteFallback, &v.IgnoreMerges} {
		*p = r.bool()
	}
	if n := r.count(12); n > 0 {
		v.Pre = make([]PreOp, n)
		for i := range v.Pre {
			op := &v.Pre[i]
			op.Kind = PreOpKind(r.u8())
			op.Contractions, op.CaseFold, op.LetterMarks = r.bool(), r.bool(), r.bool()
			op.DigitGroup = r.u8()
			op.UseRegex, op.AddPrefixSpace, op.Individual = r.bool(), r.bool(), r.bool()
			op.Behavior = r.str()
			op.CaseRuns, op.SuffixContract, op.PunctSlash = r.bool(), r.bool(), r.bool()
			op.HanRuns = r.bool()
		}
	}
	v.PreName = r.str()
	if n := r.count(8); n > 0 {
		v.Templates = make([]ChatTemplate, n)
		for i := range v.Templates {
			v.Templates[i].Name = r.str()
			v.Templates[i].Body = r.str()
		}
	}
	if r.err == nil && len(r.b) > 0 {
		if n := r.count(1); n != len(v.Pre) {
			if r.err == nil {
				return nil, fmt.Errorf("jlm: vocab tail has %d op flags for %d ops", n, len(v.Pre))
			}
		} else {
			for i := range v.Pre {
				v.Pre[i].PunctNoNewline = r.bool()
			}
		}
	}
	if r.err == nil && len(r.b) > 0 {
		if n := r.count(4); n > 0 {
			v.Stop = make([]int32, n)
			for i := range v.Stop {
				v.Stop[i] = r.i32()
			}
		}
	}
	if r.err == nil && len(r.b) > 0 {
		if s := r.str(); r.err == nil && s != "" {
			if err := json.Unmarshal([]byte(s), &v.Tools); err != nil {
				return nil, fmt.Errorf("jlm: the vocabulary's tool form: %w", err)
			}
			if err := v.Tools.Valid(); err != nil {
				return nil, err
			}
		}
	}
	if r.err == nil && len(r.b) > 0 {
		if n := r.count(5); n != len(v.Pre) {
			if r.err == nil {
				return nil, fmt.Errorf("jlm: vocab tail has %d patterns for %d ops", n, len(v.Pre))
			}
		} else {
			for i := range v.Pre {
				v.Pre[i].Pattern = r.str()
				v.Pre[i].Invert = r.bool()
			}
		}
	}
	for _, op := range v.Pre {
		if op.Kind == PrePattern && op.Pattern == "" && r.err == nil {
			return nil, fmt.Errorf("jlm: a pattern stage with no pattern")
		}
	}
	if r.err != nil {
		return nil, r.err
	}
	for _, id := range v.Stop {
		if id < 0 || int(id) >= len(v.Tokens) {
			return nil, fmt.Errorf("jlm: stop id %d is outside a %d-token vocabulary", id, len(v.Tokens))
		}
	}
	// The parallel arrays must be parallel, checked here rather than at the
	// first out-of-range index deep into a prompt.
	if len(v.Kinds) != 0 && len(v.Kinds) != len(v.Tokens) {
		return nil, fmt.Errorf("jlm: vocab has %d tokens and %d kinds", len(v.Tokens), len(v.Kinds))
	}
	if len(v.Scores) != 0 && len(v.Scores) != len(v.Tokens) {
		return nil, fmt.Errorf("jlm: vocab has %d tokens and %d scores", len(v.Tokens), len(v.Scores))
	}
	return v, nil
}

// ngramValid refuses an n-gram description a reader would index out of: the
// hash's constants one per gram position and one range per head, each range
// non-empty, and a row width a whole number of the table's blocks is checked
// against the table where the reader opens it.
func ngramValid(c *Config) error {
	if c.NGramBlock == 0 {
		if c.NGram != 0 || len(c.NGramMul) != 0 || len(c.NGramOff) != 0 || len(c.NGramVoc) != 0 {
			return fmt.Errorf("jlm: n-gram constants with no n-gram block")
		}
		return nil
	}
	heads := uint64(c.NGram-1) * uint64(c.NGramHeadsPer)
	switch {
	case c.NGramBlock > c.NLayer:
		return fmt.Errorf("jlm: n-gram block %d of %d", c.NGramBlock, c.NLayer)
	case c.NGram < 2 || c.NGramHeadsPer == 0 || c.NGramRowDim == 0 || c.NGramConv == 0:
		return fmt.Errorf("jlm: n-gram %d-grams, %d heads each, rows of %d, %d taps",
			c.NGram, c.NGramHeadsPer, c.NGramRowDim, c.NGramConv)
	case uint64(len(c.NGramMul)) != uint64(c.NGram):
		return fmt.Errorf("jlm: %d n-gram multipliers for %d-grams", len(c.NGramMul), c.NGram)
	case uint64(len(c.NGramOff)) != heads || uint64(len(c.NGramVoc)) != heads:
		return fmt.Errorf("jlm: %d offsets and %d vocabularies for %d n-gram heads",
			len(c.NGramOff), len(c.NGramVoc), heads)
	case c.HCMult < 2:
		return fmt.Errorf("jlm: an n-gram block with %d residual streams", c.HCMult)
	}
	for h, v := range c.NGramVoc {
		if v == 0 || v > 1<<31 || c.NGramOff[h] > 1<<32-v {
			return fmt.Errorf("jlm: n-gram head %d range [%d, +%d)", h, c.NGramOff[h], v)
		}
	}
	return nil
}

func encodeStrs(w *wbuf, ss []string) {
	w.u32(uint32(len(ss)))
	for _, x := range ss {
		w.str(x)
	}
}

func decodeStrs(r *rbuf) []string {
	var out []string
	for range r.count(4) {
		out = append(out, r.str())
	}
	return out
}

func encodeDecisionLabels(w *wbuf, l *DecisionLabels) {
	encodeStrs(w, l.Codes)
	encodeStrs(w, l.WideCodes)
	encodeStrs(w, l.Pool)
	w.u32(l.MaxOptions)
	encodeStrs(w, l.NoulTrue)
	encodeStrs(w, l.NoulFalse)
	w.u32(l.NoulRatings)
	for _, b := range []bool{l.KeyCodes, l.Spaced, l.ShowCodes, l.NoulTrueFirst, l.ScoreByKey, l.Reversed, l.SortKeys,
		l.IDInstructions, l.EntropyConfidence, l.SortedLegend} {
		w.bool(b)
	}
}

func decodeDecisionLabels(r *rbuf) *DecisionLabels {
	l := &DecisionLabels{Codes: decodeStrs(r), WideCodes: decodeStrs(r), Pool: decodeStrs(r), MaxOptions: r.u32()}
	l.NoulTrue, l.NoulFalse, l.NoulRatings = decodeStrs(r), decodeStrs(r), r.u32()
	for _, b := range []*bool{&l.KeyCodes, &l.Spaced, &l.ShowCodes, &l.NoulTrueFirst, &l.ScoreByKey, &l.Reversed,
		&l.SortKeys, &l.IDInstructions, &l.EntropyConfidence, &l.SortedLegend} {
		*b = r.bool()
	}
	return l
}
