package convert

import (
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"

	"github.com/jitllm/jitllm/convert/meta"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/tok/jinja"
	"github.com/jitllm/jitllm/tok/pretok"
)

// mjStates is what the container states for one GGUF architecture a file
// names, as expressions over the GGUF's keys (src, as a recipe reads them:
// src['attention.layer_norm_epsilon']). A GGUF and a config.json the file
// maps onto those keys (config.keys) reach it alike, through configOfFile.
type mjStates struct {
	// Flags are graph features by name (mjFlags), each true or false.
	Flags map[string]string `json:"flags"`
	// Activation is the feed-forward's activation by its transformers name
	// (mjActivations).
	Activation string `json:"activation"`
	// NormEps is the blocks' norm epsilon and EmbdScale the factor the input
	// rows are scaled by, each a number.
	NormEps   string `json:"norm_eps"`
	EmbdScale string `json:"embd_scale"`
	// Window is the sliding window, and AttnSoftcap and FinalSoftcap the
	// caps on the scores and on the logits, each a number (0 for none).
	Window       *mjStatesWindow `json:"window"`
	AttnSoftcap  string          `json:"attn_softcap"`
	FinalSoftcap string          `json:"final_softcap"`
	// LogitDiv divides the logits and ClampKQV bounds q, k and v (0 for
	// none).
	LogitDiv string `json:"logit_div"`
	ClampKQV string `json:"clamp_kqv"`
	// RopeBase is the rotary base of the layers no window states its own for.
	RopeBase string `json:"rope_base"`
	// Latent is latent attention's two ranks, and Indexer the indexer that
	// selects the positions attention reads.
	Latent  *mjStatesLatent  `json:"latent"`
	Indexer *mjStatesIndexer `json:"indexer"`
	// Recurrent is the recurrent layers' geometry (jlm.SSMConfig), each a
	// count.
	Recurrent *mjStatesRecurrent `json:"recurrent"`
	// RopeSections is the M-RoPE split of a head's rotary pairs between a
	// position's axes, a list of counts (empty for none).
	RopeSections string `json:"rope_sections"`
	// Layers is each layer's kind, read off the tensors it carries
	// (stateLayers).
	Layers []mjStatesLayer `json:"layers"`
	// ResidualScale is the factor each block's attention and FFN output is
	// scaled by (0 for none), and MoEStep the mixture blocks' interleave
	// (jlm.Config.MoEStep, none for none), each a number.
	ResidualScale string `json:"residual_scale"`
	MoEStep       string `json:"moe_step"`
	// AttnTemp scales the queries by position (jlm.Config.AttnTempScale).
	AttnTemp *mjStatesTemp `json:"attn_temp"`
	// NoRopeEvery is n where every n-th layer, (il+1) % n == 0, skips the
	// rotary, a count (0 for none).
	NoRopeEvery string `json:"no_rope_every"`
	// LearnedPositions states that the input rows add a learned position
	// table, and FFNUngated that the FFN has no gate, each true or false;
	// a file's tensors are held to them (statedTensorsAgree).
	LearnedPositions string `json:"learned_positions"`
	FFNUngated       string `json:"ffn_ungated"`
	// Retarget is the roles whose name in the source means what another
	// role does (retargets).
	Retarget []mjRetarget `json:"retarget"`
	// Stop is the pieces the family's generation_config.json lists as its
	// eos_token_id besides the one a GGUF states, which has no key for the
	// list: each one a vocabulary holds ends a generation (VocabOf).
	Stop []string `json:"stop"`
	// Generation is the family's reference draw, generation_config.json's
	// fields, where a GGUF states no key for one (ggufGeneration); its
	// do_sample whether the file's keys are drawn with.
	Generation *generationFields `json:"generation"`
	// DeltaGate is the delta rule's output gate, by name (mjDeltaGates;
	// StateDelta's where unstated).
	DeltaGate string `json:"delta_gate"`
	// QSARatios is each block's compress ratio for query-sparse attention,
	// a list of counts (stateQSA; none for none), and NGram the n-gram
	// embedding (ngramConfig).
	QSARatios string         `json:"qsa_ratios"`
	NGram     *mjStatesNGram `json:"ngram"`
	// Sparsity is each layer's activation sparsity as the standard normal's
	// quantile at its target, -inf on a layer with none, a list of numbers
	// (sparsityOf; none for none).
	Sparsity string `json:"sparsity"`
	// AttnScale is the score multiplier in place of 1/sqrt(head_dim), KVShared
	// how many last layers read an earlier layer's history, PLEWidth the
	// per-layer input's width (at least one where stated), each a number;
	// ValueKeyWidth, true, holds the value as wide as the key.
	AttnScale string `json:"attn_scale"`
	// Pooling is the readout where the file states no pooling_type, as that
	// key's number: 0 none, 1 mean, 2 the first position, 3 the last.
	Pooling       string `json:"pooling"`
	KVShared      string `json:"kv_shared"`
	PLEWidth      string `json:"ple_width"`
	ValueKeyWidth bool   `json:"value_key_width"`
	// Sliding is the sliding layers' own geometry (stateKindGeoms), and
	// RopeFreqs, true, states that the rotary's frequencies are a tensor
	// (rope_freqs.weight, the global layers' proportional rotary).
	Sliding   *mjStatesSliding `json:"sliding"`
	RopeFreqs bool             `json:"rope_freqs"`
	// AltUp is AltUp's parallel residual streams.
	AltUp *mjStatesAltUp `json:"altup"`
	// LayersByKVHeads, true, reads each layer's kind off the per-layer kv
	// head counts, zero on a linear layer (kindsByKVHeads); DeltaDecayBound is the
	// delta rule's decay bound, lb*sigmoid(...) in place of softplus's, a
	// negative number (none for none).
	LayersByKVHeads bool   `json:"layers_by_kv_heads"`
	DeltaDecayBound string `json:"delta_decay_bound"`
	// Readouts is the decision readouts, by name, the backbone carries where
	// a readout asks for its own (clefOf).
	Readouts []string `json:"readouts"`
	// Tensors is what the GGUF's tensors become past the vocabulary, as a
	// class's tensor table states it over the GGUF's names: Model the
	// model-level ones, Block a block's past its blk.N. prefix and BlockLinear
	// a linear-attention block's, each a role or targets cut by the primitives
	// (mjTargets) laid out in its place, and Fuse the roles several are
	// joined into by rows (statedTensors). The rest of a class's table is
	// refused here.
	Tensors *mjTensors `json:"tensors"`
	// Compression reads each block's compression off its ratios and the
	// tensors it carries (compressionKinds).
	Compression *mjStatesCompression `json:"compression"`
	// MergeMixers, true, merges a source of one-mixer layers into blocks
	// (mergeMixers).
	MergeMixers bool `json:"merge_mixers"`
	// HeadBlocks is how many trailing blocks are a decision head, a count
	// (stateHeadBlocks; 0 for none).
	HeadBlocks string `json:"head_blocks"`
	// YarnMagnitude is where a YaRN's magnitude reaches, by name
	// (mjYarnMagnitudes; cos and sin and the softmax both where unstated).
	YarnMagnitude string `json:"yarn_magnitude"`
	// WholeRotary states that the class turns every dimension of a head.
	WholeRotary bool `json:"whole_rotary"`
	// Router is what the class's router does whatever a file's keys say.
	Router *mjRouter `json:"router"`
	// Streams is the residual streams a block mixes, OutputGroups the
	// attention output's grouped low-rank projection, and HashLayers how many
	// lead blocks route by token id.
	Streams      *mjStatesStreams      `json:"streams"`
	OutputGroups *mjStatesOutputGroups `json:"output_groups"`
	HashLayers   string                `json:"hash_layers"`
	// AttnResBlock is how many blocks a residual-attention block spans,
	// ExpertLatent the width a mixture's routed experts run at (the model's
	// width states none), and Situ the situ activation's bounds.
	AttnResBlock string        `json:"attn_res_block"`
	ExpertLatent string        `json:"expert_latent"`
	Situ         *mjStatesSitu `json:"situ"`
	// Revision is what StateRevision states once the blocks' geometry is
	// read.
	Revision *mjStatesRevision `json:"revision"`
	// PreTokenizer is the pre-tokenizer, by name, of a file that names none
	// of its own ("default"), and RopeLayout how rotary sections lie over a
	// head (mjRopeLayouts; one section after another where unstated).
	PreTokenizer string `json:"pre_tokenizer"`
	RopeLayout   string `json:"rope_layout"`
	// Require holds a file's keys to what the graph this statement states
	// computes, as config.require holds a class's config.json: a key whose
	// value the graph does not express is refused rather than read into a
	// container that runs and answers wrongly (mjRequire).
	Require []mjRequire `json:"require"`
	exprs   map[string]*jinja.Expr
	tensors bool
}

// mjStatesLatent is latent attention's ranks: KV the key-value latent's, Q
// the query latent's (0 where the query is projected in one step), each a
// count; a file whose keys and values are not a latent states Q alone.
type mjStatesLatent struct {
	KV string `json:"kv"`
	Q  string `json:"q"`
	// NormEps is the latent norms' epsilon, a number (the model's where
	// unstated).
	NormEps string `json:"norm_eps"`
}

// mjStatesIndexer is an indexer of Heads query heads scoring one cached key
// of KeyWidth per position, the TopK best read, each a count; all three 0
// state none.
type mjStatesIndexer struct {
	Heads    string `json:"heads"`
	KeyWidth string `json:"key_width"`
	TopK     string `json:"top_k"`
	// Block is the positions an indexer selecting blocks scores as one, and
	// Local the blocks a query's own forces in, each a count (blockIndexerFits).
	Block string `json:"block"`
	Local string `json:"local"`
	// Tensor is the tensor, past its blk.N. prefix, a block carrying the
	// indexer stores.
	Tensor string `json:"tensor"`
}

// mjStatesRecurrent is a recurrent geometry: the convolution's taps, the key
// heads (groups), the inner width, the state's size and the value heads. A
// field left out is zero; one stated is at least one.
type mjStatesRecurrent struct {
	ConvKernel string `json:"conv_kernel"`
	Groups     string `json:"groups"`
	Inner      string `json:"inner"`
	StateSize  string `json:"state_size"`
	HeadsV     string `json:"heads_v"`
}

// mjStatesLayer is a layer kind (mjLayerKinds) for a layer carrying every
// one of Tensors, named past its "blk.N." prefix.
type mjStatesLayer struct {
	Tensors []string `json:"tensors"`
	Kind    string   `json:"kind"`
}

// mjLayerKinds is each layer kind a file may state by name.
func mjLayerKinds() map[string]jlm.LayerKind {
	return map[string]jlm.LayerKind{
		"attention":        jlm.LayerFullAttn,
		"linear_attention": jlm.LayerLinearAttn,
		"ssd":              jlm.LayerSSD,
		"ssd_attention":    jlm.LayerSSDAttn,
		"short_conv":       jlm.LayerShortConv,
		"scan":             jlm.LayerScan,
	}
}

// mjRetarget reads a source's From role as To, Why being the reason; where
// When names a tensor, only in a source storing it.
type mjRetarget struct {
	From string `json:"from"`
	To   string `json:"to"`
	When string `json:"when"`
	Why  string `json:"why"`
}

// mjStatesTemp is the queries' temperature by position, 1 +
// Scale*ln(1 + floor((pos+Offset)/Floor)): each a number, Offset 0 where
// unstated, and a Scale of 0 states none.
type mjStatesTemp struct {
	Scale  string `json:"scale"`
	Floor  string `json:"floor"`
	Offset string `json:"offset"`
}

// mjRouter is a mixture's router as its class computes it: Gate the
// function its scores go through (mjGates; sparsemixer ranks the raw logits
// and weighs each pick by sparsemixer at Jitter, its jitter_eps, RouterScore
// and RouterWeight), Renormalise "always" or
// "never" for the chosen weights, Unscaled for no routed scale, Selects the
// number of experts it picks (0 for the file's).
type mjRouter struct {
	Gate        string  `json:"gate"`
	Renormalise string  `json:"renormalise"`
	Unscaled    bool    `json:"unscaled"`
	Selects     uint32  `json:"selects"`
	Shared      uint32  `json:"shared"`
	Ungrouped   bool    `json:"ungrouped"`
	Jitter      float32 `json:"jitter"`
}

// mjGates is each gate a router states by name, with the expert_gating_func
// value that names it (-1 for none: the class reads no gating key).
func mjGates() map[string]int64 {
	return map[string]int64{"softmax": 1, "sigmoid": 2, "sqrt_softplus": 4, "sparsemixer": -1}
}

// mjStatesStreams is Count residual streams, each block's mix normalised by
// Iterations Sinkhorn rounds at Eps where both are stated, or gated through
// LowRank where that is.
type mjStatesStreams struct {
	Count      string `json:"count"`
	Iterations string `json:"sinkhorn_iterations"`
	Eps        string `json:"eps"`
	LowRank    string `json:"low_rank"`
}

// mjStatesSliding is the sliding layers' head width, their value width (the
// head's, held to it) and their rotary width (even, at most the head), each a
// count.
type mjStatesSliding struct {
	HeadDim  string `json:"head_dim"`
	ValueDim string `json:"value_dim"`
	Rotary   string `json:"rotary"`
}

// mjStatesAltUp is Streams parallel residual streams, at least two, and the
// one the blocks read, Active (the first in every published checkpoint;
// another would only relabel the streams, and is refused rather than
// relabelled), each a count.
type mjStatesAltUp struct {
	Streams string `json:"streams"`
	Active  string `json:"active"`
}

// mjDeltaGates is each delta rule output gate a file may state by name.
func mjDeltaGates() map[string]func() *jlm.Program {
	return map[string]func() *jlm.Program{"sigmoid": jlm.DeltaGateSigmoid, "silu": jlm.DeltaGateSiLU}
}

// mjStatesOutputGroups is the attention output projected through Groups
// groups of heads, each to a Rank-row latent, each a count.
type mjStatesOutputGroups struct {
	Groups string `json:"groups"`
	Rank   string `json:"rank"`
}

// mjStatesSitu is the situ activation's bounds, Beta the gate's and
// LinearBeta the up projection's, each b in b*tanh(x/b).
type mjStatesSitu struct {
	Beta       string `json:"beta"`
	LinearBeta string `json:"linear_beta"`
}

// mjStatesRevision is what StateRevision states, each read off the keys
// where the statement applies: ActQuant how every projection's input is
// quantized (mjActQuants), RopeScaleSWA the sliding layers' rotary
// magnitude (a number, 0 for the model's), SWAGlobalFirst that a windowed
// model's period starts at its global layer, and PictureBidirSliding that a
// windowed model's sliding layers are the ones a picture's rows see each
// other on (each true or false).
type mjStatesRevision struct {
	ActQuant            string `json:"act_quant"`
	RopeScaleSWA        string `json:"rope_scale_swa"`
	SWAGlobalFirst      string `json:"swa_global_first"`
	PictureBidirSliding string `json:"picture_bidir_sliding"`
}

// mjNamedActivations is each activation a container statement may name that
// no flag carries, which the activations are stated by (Activation): GELU
// with erf.
func mjNamedActivations() []string { return []string{"gelu"} }

// mjYarnMagnitudes is each place a YaRN's magnitude may be stated to reach
// (ropeScalingOf): the softmax alone, or cos and sin by mscale(s, 1) over
// mscale(s, m) and the softmax not at all.
func mjYarnMagnitudes() []string { return []string{"softmax", "mscale_ratio"} }

// mjRopeLayouts is each rotary layout a file may state by name
// (stateRopeTable): interleaved pair by pair, or over the elements.
func mjRopeLayouts() []string { return []string{"interleaved", "xd"} }

// mjActQuants is each activation quantization a file may state by name.
func mjActQuants() map[string]jlm.ActQuant {
	return map[string]jlm.ActQuant{"row_int8": jlm.ActQuantRowInt8}
}

// Statement is what the library states for the stages after the config's:
// StateRevision's, read off the keys, the activation by its name and the
// router's gate by its.
type Statement struct {
	sparsity                            []float32
	qsaRatios                           []uint64
	qsa                                 bool
	indexerTensor                       string
	actQuant                            jlm.ActQuant
	ropeScaleSWA                        float32
	swaGlobalFirst, pictureBidirSliding bool
	pooling                             uint32
	activation, ropeLayout              string
	yarnMagnitude                       string
	routerGate                          string
	routerJitter                        float32
	learnedPositions, ffnUngated        bool
	mergeMixers, routerUngrouped        bool
	compRatios                          []uint64
	compressor                          string
	ropeFreqs                           bool
	sliding                             *jlm.Geom
	readouts                            []string
	modelTensors, blockTensors          map[string][]statedCut
	drops                               []statedDrop
	sizes                               map[string]*exprNode
	ternaryRoles                        map[jlm.Role]bool
	ternaryScale, wholeRotary           string
	gathers                             []hfGatherStep
	keys                                []string
	// sources are the names a tower's gathers read: past v.blk.N. for a
	// block's, whole for the model's (gatherReads).
	sources       map[string]bool
	linearTensors map[string][]statedCut
	fuse          map[jlm.Role][]string
	joined        map[jlm.Role]mjPipe
}

// mjStatesCompression is the blocks' compressed history: Ratios each block's
// compress ratio, a list of counts over the keys, and Compressor the tensor,
// past its blk.N. prefix, a compressing block's compressor stores.
type mjStatesCompression struct {
	Ratios     string `json:"ratios"`
	Compressor string `json:"compressor"`
}

// mjStatesNGram is a linear block's n-gram embedding, each an expression
// over the keys: Blocks the blocks that carry it, a list of counts (none or
// empty for none); Size the n of its n-grams, Heads the hash's heads per
// gram, Conv the taps of its convolution and Width a row's width, each a
// count; EOS the token id the hash resets on and Image the one a picture's
// rows hash as; Multipliers, Offsets and Vocabularies the hash's constants,
// lists of counts read to the grams' and the heads' length. Table names the
// tensor of hashed rows.
type mjStatesNGram struct {
	Blocks       string `json:"blocks"`
	Size         string `json:"size"`
	Heads        string `json:"heads"`
	Conv         string `json:"conv"`
	Width        string `json:"width"`
	EOS          string `json:"eos"`
	Image        string `json:"image"`
	Multipliers  string `json:"multipliers"`
	Offsets      string `json:"offsets"`
	Vocabularies string `json:"vocabularies"`
	Table        string `json:"table"`
}

func (n *mjStatesNGram) srcs() []string {
	return []string{n.Blocks, n.Size, n.Heads, n.Conv, n.Width, n.EOS, n.Image, n.Multipliers, n.Offsets, n.Vocabularies}
}

// mjStatesWindow is a sliding window: Size positions (0 for none, and then
// nothing else of it applies, but a Period over none is a malformed file); every Period'th layer attends globally, or
// Pattern's where the file's attention.sliding_window_pattern does not say
// (swaPatternOf), or every layer from From on slides; RopeBase the windowed
// layers' rotary base.
type mjStatesWindow struct {
	Size     string `json:"size"`
	Period   string `json:"period"`
	Pattern  string `json:"pattern"`
	From     string `json:"from"`
	RopeBase string `json:"rope_base"`
}

// checkStates refuses a name no reader states and an expression reading
// anything but the keys; which containers a file states is the library's
// (libraryContainers).
func (mj *modelJSON) checkStates() error {
	for _, arch := range slices.Sorted(maps.Keys(mj.Container)) {
		st := mj.Container[arch]
		if t := st.Tensors; t != nil {
			for _, table := range []map[string]mjTargets{t.Model, t.Block, t.BlockLinear} {
				for n, ts := range table {
					if slices.ContainsFunc(ts, func(t mjTensor) bool { return t.When != "" }) {
						return fmt.Errorf("convert: %s: %s: %s states a when, which only a class's block table's targets take", mj.name, arch, n)
					}
				}
			}
		}
		srcs := []string{st.NormEps, st.EmbdScale, st.AttnSoftcap, st.FinalSoftcap, st.LogitDiv,
			st.RopeBase, st.ResidualScale, st.MoEStep, st.RopeSections, st.ClampKQV, st.NoRopeEvery,
			st.LearnedPositions, st.FFNUngated}
		if tp := st.AttnTemp; tp != nil {
			if tp.Scale == "" || tp.Floor == "" {
				return fmt.Errorf("convert: %s: %s: a temperature states its scale and its floor", mj.name, arch)
			}
			srcs = append(srcs, tp.Scale, tp.Floor, tp.Offset)
		}
		if r := st.Router; r != nil {
			if _, ok := mjGates()[r.Gate]; r.Gate != "" && !ok {
				return fmt.Errorf("convert: %s: %s: router gate %q is not one the container states", mj.name, arch, r.Gate)
			}
			if r.Renormalise != "" && r.Renormalise != "always" && r.Renormalise != "never" {
				return fmt.Errorf("convert: %s: %s: router renormalise %q, not always or never", mj.name, arch, r.Renormalise)
			}
			if (r.Gate == "sparsemixer") != (r.Jitter > 0) {
				return fmt.Errorf("convert: %s: %s: a sparsemixer router states its jitter, and no other router has one", mj.name, arch)
			}
		}
		if w := st.Window; w != nil {
			if n := min(len(w.Period), 1) + min(len(w.Pattern), 1) + min(len(w.From), 1); w.Size == "" || n > 1 {
				return fmt.Errorf("convert: %s: %s: a window states its size, and one of a period, a pattern or a first layer (not both of any two)", mj.name, arch)
			}
			srcs = append(srcs, w.Size, w.Period, w.Pattern, w.From, w.RopeBase)
		}
		if l := st.Latent; l != nil {
			if l.Q == "" {
				return fmt.Errorf("convert: %s: %s: a latent states its query rank, q", mj.name, arch)
			}
			srcs = append(srcs, l.KV, l.Q, l.NormEps)
		}
		if x := st.Indexer; x != nil {
			if x.Heads == "" || x.KeyWidth == "" || x.TopK == "" {
				return fmt.Errorf("convert: %s: %s: an indexer states its heads, key_width and top_k", mj.name, arch)
			}
			srcs = append(srcs, x.Heads, x.KeyWidth, x.TopK, x.Block, x.Local)
		}
		if r := st.Recurrent; r != nil {
			if r.ConvKernel == "" {
				return fmt.Errorf("convert: %s: %s: a recurrent geometry states its convolution's taps", mj.name, arch)
			}
			srcs = append(srcs, r.ConvKernel, r.Groups, r.Inner, r.StateSize, r.HeadsV)
		}
		for _, l := range st.Layers {
			if _, ok := mjLayerKinds()[l.Kind]; !ok || len(l.Tensors) == 0 {
				return fmt.Errorf("convert: %s: %s: layer kind %q over tensors %v", mj.name, arch, l.Kind, l.Tensors)
			}
		}
		if x := st.Streams; x != nil {
			if x.Count == "" || (x.Iterations == "") != (x.Eps == "") {
				return fmt.Errorf("convert: %s: %s: streams state their count, and sinkhorn_iterations with eps", mj.name, arch)
			}
			srcs = append(srcs, x.Count, x.Iterations, x.Eps, x.LowRank)
		}
		if x := st.OutputGroups; x != nil {
			if x.Groups == "" || x.Rank == "" {
				return fmt.Errorf("convert: %s: %s: output groups state their groups and rank", mj.name, arch)
			}
			srcs = append(srcs, x.Groups, x.Rank)
		}
		if x := st.Situ; x != nil {
			if x.Beta == "" || x.LinearBeta == "" {
				return fmt.Errorf("convert: %s: %s: situ states its beta and linear_beta", mj.name, arch)
			}
			srcs = append(srcs, x.Beta, x.LinearBeta)
		}
		srcs = append(srcs, st.HashLayers, st.AttnResBlock, st.ExpertLatent, st.Pooling)
		if r := st.Revision; r != nil {
			if _, ok := mjActQuants()[r.ActQuant]; r.ActQuant != "" && !ok {
				return fmt.Errorf("convert: %s: %s: activation quantization %q is not one the container states", mj.name, arch, r.ActQuant)
			}
			srcs = append(srcs, r.RopeScaleSWA, r.SWAGlobalFirst, r.PictureBidirSliding)
		}
		if _, ok := pretok.PreOps(st.PreTokenizer); st.PreTokenizer != "" && !ok {
			return fmt.Errorf("convert: %s: %s: pre-tokenizer %q is not one the tokenizer has", mj.name, arch, st.PreTokenizer)
		}
		if t := st.Tensors; t != nil {
			if t.BlockPrefix != "" || t.Ignore != nil || t.IgnorePrefix != nil || t.Experts != nil || t.Present != nil {
				return fmt.Errorf("convert: %s: %s: tensors: a GGUF's table states its model, block and recurrent "+
					"block tensors and its joins: %w", mj.name, arch, ErrNotImplemented)
			}
			if x := t.Ternary; x != nil {
				if len(x.Roles) == 0 || x.Scale == "" || x.Latent != "" || x.Reciprocal != "" {
					return fmt.Errorf("convert: %s: %s: tensors: a GGUF's ternary states its roles and the suffix its "+
						"scales are named by", mj.name, arch)
				}
				for _, n := range x.Roles {
					if _, ok := mj.names.roleOf(n); !ok {
						return fmt.Errorf("convert: %s: %s: tensors: ternary role %q is not a tensor name the container "+
							"knows", mj.name, arch, n)
					}
				}
			}
			for r, srcs := range t.Fuse {
				if _, ok := mj.names.roleOf(r); !ok || len(srcs) < 2 {
					return fmt.Errorf("convert: %s: %s: tensors: %s is joined from %d sources, and is no role the "+
						"container knows or fewer than two", mj.name, arch, r, len(srcs))
				}
			}
			for r, p := range t.Joined {
				if _, ok := t.Fuse[r]; !ok {
					return fmt.Errorf("convert: %s: %s: tensors: joined %s is no role the table joins", mj.name, arch, r)
				}
				if err := p.check(); err != nil {
					return fmt.Errorf("convert: %s: %s: tensors: joined %s: %w", mj.name, arch, r, err)
				}
			}
			for _, table := range []map[string]mjTargets{t.Model, t.Block, t.BlockLinear} {
				for _, n := range slices.Sorted(maps.Keys(table)) {
					if _, err := statedCuts(mj.names, n, table[n]); err != nil {
						return fmt.Errorf("convert: %s: %s: tensors: %w", mj.name, arch, err)
					}
				}
			}
			if _, err := statedSizes(t.Sizes); err != nil {
				return fmt.Errorf("convert: %s: %s: tensors: %w", mj.name, arch, err)
			}
		}
		for _, m := range st.Retarget {
			named := mj.names.roles
			if _, ok := named[m.From]; !ok || m.Why == "" {
				return fmt.Errorf("convert: %s: %s: retarget %+v: not a container role read with a reason", mj.name, arch, m)
			}
			if _, ok := named[m.To]; !ok {
				return fmt.Errorf("convert: %s: %s: retarget %+v: %q is not a container role", mj.name, arch, m, m.To)
			}
		}
		if _, ok := mjDeltaGates()[st.DeltaGate]; st.DeltaGate != "" && !ok {
			return fmt.Errorf("convert: %s: %s: delta gate %q is not one the container states", mj.name, arch, st.DeltaGate)
		}
		if x := st.Compression; x != nil {
			if x.Ratios == "" || x.Compressor == "" || st.Indexer == nil || st.Indexer.Tensor == "" {
				return fmt.Errorf("convert: %s: %s: compression states its ratios and compressor, and the indexer its tensor",
					mj.name, arch)
			}
			srcs = append(srcs, x.Ratios)
		}
		srcs = append(srcs, st.QSARatios, st.HeadBlocks, st.DeltaDecayBound, st.AttnScale, st.KVShared, st.PLEWidth, st.Sparsity)
		if n := st.NGram; n != nil {
			if slices.Contains(n.srcs(), "") || n.Table == "" {
				return fmt.Errorf("convert: %s: %s: ngram states its blocks, size, heads, conv, width, eos, image, "+
					"multipliers, offsets, vocabularies and table", mj.name, arch)
			}
			srcs = append(srcs, n.srcs()...)
		}
		if x := st.Sliding; x != nil {
			if x.HeadDim == "" || x.ValueDim == "" || x.Rotary == "" {
				return fmt.Errorf("convert: %s: %s: sliding states its head_dim, value_dim and rotary", mj.name, arch)
			}
			srcs = append(srcs, x.HeadDim, x.ValueDim, x.Rotary)
		}
		if x := st.AltUp; x != nil {
			if x.Streams == "" {
				return fmt.Errorf("convert: %s: %s: altup states its streams", mj.name, arch)
			}
			srcs = append(srcs, x.Streams, x.Active)
		}
		if st.YarnMagnitude != "" && !slices.Contains(mjYarnMagnitudes(), st.YarnMagnitude) {
			return fmt.Errorf("convert: %s: %s: yarn magnitude %q is not one the container states", mj.name, arch, st.YarnMagnitude)
		}
		if st.RopeLayout != "" && !slices.Contains(mjRopeLayouts(), st.RopeLayout) {
			return fmt.Errorf("convert: %s: %s: rotary layout %q is not one the container states", mj.name, arch, st.RopeLayout)
		}
		for i, r := range st.Require {
			if r.Else == "" {
				return fmt.Errorf("convert: %s: %s: require %d states no refusal", mj.name, arch, i)
			}
			srcs = append(srcs, r.That)
		}
		for _, k := range slices.Sorted(maps.Keys(st.Flags)) {
			_, ok := mjFlags()[k]
			_, ok2 := mjFlags2()[k]
			if _, no := mjFlagsNotImplemented()[k]; !ok && !ok2 && !no {
				return fmt.Errorf("convert: %s: %s: flag %q is no graph feature", mj.name, arch, k)
			}
			srcs = append(srcs, st.Flags[k])
		}
		if _, ok := mjActivations()[st.Activation]; st.Activation != "" && !ok && !slices.Contains(mjNamedActivations(), st.Activation) {
			return fmt.Errorf("convert: %s: %s: activation %q is not one the container states", mj.name, arch, st.Activation)
		}
		if _, carried := mjActivationParams()[st.Activation]; carried {
			return fmt.Errorf("convert: %s: %s: activation %q carries its parameters in the blocks: %w",
				mj.name, arch, st.Activation, ErrNotImplemented)
		}
		if err := st.compile(srcs); err != nil {
			return fmt.Errorf("convert: %s: %s: %w", mj.name, arch, err)
		}
	}
	return nil
}

// compile compiles each of srcs, refusing one that reads anything but the
// keys and the layers' tensors (layer_tensors: every name a layer's tensor
// takes past its "blk.N." prefix).
func (st *mjStates) compile(srcs []string) error {
	st.exprs = map[string]*jinja.Expr{}
	for _, src := range srcs {
		if src == "" || st.exprs[src] != nil {
			continue
		}
		x, err := jinja.CompileExpr(src)
		if err != nil {
			return err
		}
		for _, n := range x.Names() {
			switch n {
			case "src", "layer_tensors":
			case "tensors":
				st.tensors = true
			default:
				return fmt.Errorf("%q reads %q, which is not the keys (src), the layers' tensors (layer_tensors) or the tensors' names (tensors)", src, n)
			}
		}
		st.exprs[src] = x
	}
	return nil
}

// ggufStates is what the library states for the container of a GGUF of
// architecture arch, nil where no file states it.
func ggufStates(arch string) (*mjStates, string, error) {
	files, err := libraryFiles()
	if err != nil {
		return nil, "", err
	}
	for _, mj := range files {
		if st, ok := mj.Container[arch]; ok {
			return st, mj.name, nil
		}
	}
	return nil, "", nil
}

// stateContainer applies what the library states for the container of f's
// GGUF architecture to c, the head width a file leaves to its projections
// among it (headsOfProjections), and refuses any other rotary width than the
// head's where the class turns the whole head.
func stateContainer(f *meta.File, c *Config) error {
	st, by, err := ggufStates(f.Arch())
	c.Stated = &Statement{}
	if err != nil {
		return err
	}
	if st != nil {
		if err := st.apply(by, f, c); err != nil {
			return err
		}
	}
	if err := headsOfProjections(f, c); err != nil {
		return fmt.Errorf("convert: %s: %w", f.Arch(), err)
	}
	if by := c.Stated.wholeRotary; by != "" && c.NRot != c.HeadDim {
		return fmt.Errorf("convert: %s: a rotary over %d of a head's %d dimensions, where the reference turns "+
			"the whole head (%s): %w", f.Arch(), c.NRot, c.HeadDim, by, ErrNotImplemented)
	}
	return statedTensorsAgree(f, c)
}

// statedTensorsAgree refuses a file storing a router over no expert_count,
// a gate on an FFN the library states ungated, one storing no position
// table where the library states the input rows add one, and one whose
// hidden_activation names another activation than the stated one.
func statedTensorsAgree(f *meta.File, c *Config) error {
	if _, ok := f.Get("rope_freqs.weight"); !ok && c.Stated.ropeFreqs {
		return fmt.Errorf("convert: %s: no rope_freqs, which the library states carries the rotary's frequencies", f.Arch())
	}
	if _, ok := f.Get("per_layer_token_embd.weight"); !ok && c.PLEDim != 0 {
		return fmt.Errorf("convert: %s: per-layer inputs %d wide and no per_layer_token_embd", f.Arch(), c.PLEDim)
	}
	if kv, ok := f.Key("hidden_activation"); ok {
		if s, _ := kv.String(); s != c.Stated.activation {
			return fmt.Errorf("convert: %s: hidden_activation %q, and the library states %q: %w", f.Arch(), s,
				c.Stated.activation, ErrNotImplemented)
		}
	}
	if _, ok := f.Get("position_embd.weight"); !ok && c.Stated.learnedPositions {
		return fmt.Errorf("convert: %s: no position_embd.weight, which the graph adds to the input rows", f.Arch())
	}
	for i := range f.Tensors {
		if n := f.Tensors[i].Name; c.Stated.ffnUngated && strings.HasPrefix(n, "blk.") && strings.HasSuffix(n, ".ffn_gate.weight") {
			return fmt.Errorf("convert: %s: a block stores %s, and its FFN is ungated: %w", f.Arch(), n, ErrNotImplemented)
		}
	}
	if f.UintKey("expert_count", 0) != 0 {
		return nil
	}
	for i := range c.NLayer {
		if _, ok := f.Get("blk." + itoa(int(i)) + ".ffn_gate_inp.weight"); ok {
			return fmt.Errorf("convert: %s: block %d stores a router, and the file states no expert_count", f.Arch(), i)
		}
	}
	return nil
}

// apply sets what st states, read off f's keys, in c; by names the file.
func (st *mjStates) apply(by string, f *meta.File, c *Config) error {
	arch := f.Arch()
	var err error
	vars := map[string]jinja.Value{"src": ggufKeys(f), "layer_tensors": layerTensors(f)}
	if st.tensors {
		names := jinja.NewDict()
		for i := range f.Tensors {
			names.AsDict().Set(f.Tensors[i].Name, jinja.NewBool(true))
		}
		vars["tensors"] = names
	}
	value := func(what, src string) (jinja.Value, error) {
		v, err := st.exprs[src].Eval(vars, blockExprSteps)
		if err == nil && v.IsUndefined() {
			err = fmt.Errorf("%q is undefined: the file does not state it, and the publisher's config.json "+
				"does (jitllm convert -config, WithModelConfig)", src)
		}
		if err != nil {
			return jinja.Undefined(), fmt.Errorf("convert: %s: %s: %s: %w", by, arch, what, err)
		}
		return v, nil
	}
	number := func(what, src string) (float32, error) {
		v, err := value(what, src)
		switch {
		case err != nil:
			return 0, err
		case v.IsInt():
			return float32(v.AsInt()), nil
		case v.IsFloat():
			return float32(v.AsFloat()), nil
		}
		return 0, fmt.Errorf("convert: %s: %s: %s is %v, not a number", by, arch, what, v)
	}
	boolean := func(what, src string) (bool, error) {
		v, err := value(what, src)
		if err == nil && !v.IsBool() {
			err = fmt.Errorf("convert: %s: %s: %s is %v, not true or false", by, arch, what, v)
		}
		return err == nil && v.AsBool(), err
	}
	for i, r := range st.Require {
		what := "require " + itoa(i)
		on, err := boolean(what, r.That)
		if err != nil {
			return err
		}
		if !on {
			return fmt.Errorf("convert: %s: %s: %s: %w", by, arch, r.Else, ErrNotImplemented)
		}
	}
	c.Stated = &Statement{activation: st.Activation, ropeLayout: st.RopeLayout, yarnMagnitude: st.YarnMagnitude}
	if st.HeadBlocks != "" {
		x, err := number("head_blocks", st.HeadBlocks)
		if err != nil {
			return err
		}
		if x < 0 || x != float32(uint32(x)) {
			return fmt.Errorf("convert: %s: %s: head_blocks is %g, not a count", by, arch, x)
		}
		if x != 0 {
			if err := stateHeadBlocks(f, c, uint32(x)); err != nil {
				return fmt.Errorf("convert: %s: %w", arch, err)
			}
		}
	}
	for _, b := range []struct {
		what, src string
		to        *bool
	}{{"learned_positions", st.LearnedPositions, &c.Stated.learnedPositions}, {"ffn_ungated", st.FFNUngated, &c.Stated.ffnUngated}} {
		if b.src == "" {
			continue
		}
		if *b.to, err = boolean(b.what, b.src); err != nil {
			return err
		}
	}
	if r := st.Router; r != nil {
		c.Stated.routerGate, c.Stated.routerUngrouped, c.Stated.routerJitter = r.Gate, r.Ungrouped, r.Jitter
	}
	c.Stated.readouts = st.Readouts
	if t := st.Tensors; t != nil {
		names, err := readTensorNames()
		if err != nil {
			return err
		}
		for _, x := range []struct {
			table map[string]mjTargets
			to    *map[string][]statedCut
		}{{t.Model, &c.Stated.modelTensors}, {t.Block, &c.Stated.blockTensors}, {t.BlockLinear, &c.Stated.linearTensors}} {
			*x.to = map[string][]statedCut{}
			for n, ts := range x.table {
				if (*x.to)[n], err = statedCuts(names, n, ts); err != nil {
					return fmt.Errorf("convert: %s: %s: tensors: %w", by, arch, err)
				}
			}
		}
		for _, g := range t.Gather {
			r, ok := names.roleOf(g.Role)
			if !ok || g.Every == g.Model || g.Count != "" || g.Name != "" {
				return fmt.Errorf("convert: %s: %s: tensors: the gather of %s: a GGUF's gathers are every block's or "+
					"the model's, of a role the container knows", by, arch, g.Role)
			}
			step := hfGatherStep{role: r, from: g.From, do: g.Do, every: g.Every, model: g.Model}
			if step.f64, err = g.wide(); err != nil {
				return fmt.Errorf("convert: %s: %s: tensors: %w", by, arch, err)
			}
			if g.If != "" {
				if step.cond, err = parseExpr(g.If); err != nil {
					return fmt.Errorf("convert: %s: %s: tensors: the gather of %s: %w", by, arch, g.Role, err)
				}
			}
			c.Stated.gathers = append(c.Stated.gathers, step)
		}
		c.Stated.keys = t.Keys
		if x := t.Ternary; x != nil {
			c.Stated.ternaryRoles, c.Stated.ternaryScale = map[jlm.Role]bool{}, x.Scale
			for _, n := range x.Roles {
				r, _ := names.roleOf(n)
				c.Stated.ternaryRoles[r] = true
			}
		}
		if c.Stated.sizes, err = statedSizes(t.Sizes); err != nil {
			return fmt.Errorf("convert: %s: %s: tensors: %w", by, arch, err)
		}
		for _, d := range t.Drop {
			x, err := parseExpr(d.If)
			if err != nil || d.Tensor == "" {
				return fmt.Errorf("convert: %s: %s: tensors: drop %q where %q: %v", by, arch, d.Tensor, d.If, err)
			}
			c.Stated.drops = append(c.Stated.drops, statedDrop{name: d.Tensor, when: x})
		}
		for r, srcs := range t.Fuse {
			role, _ := names.roleOf(r)
			if c.Stated.fuse == nil {
				c.Stated.fuse = map[jlm.Role][]string{}
			}
			c.Stated.fuse[role] = srcs
			if p := t.Joined[r]; len(p) > 0 {
				if c.Stated.joined == nil {
					c.Stated.joined = map[jlm.Role]mjPipe{}
				}
				c.Stated.joined[role] = p
			}
		}
	}
	if st.MergeMixers {
		c.Stated.mergeMixers = true
		if err := mergeMixers(f, c); err != nil {
			return fmt.Errorf("convert: %s: %w", arch, err)
		}
	}
	if r := st.Revision; r != nil {
		c.Stated.actQuant = mjActQuants()[r.ActQuant]
		if r.RopeScaleSWA != "" {
			if c.Stated.ropeScaleSWA, err = number("revision.rope_scale_swa", r.RopeScaleSWA); err != nil {
				return err
			}
		}
		for _, b := range []struct {
			what, src string
			to        *bool
		}{{"revision.swa_global_first", r.SWAGlobalFirst, &c.Stated.swaGlobalFirst},
			{"revision.picture_bidir_sliding", r.PictureBidirSliding, &c.Stated.pictureBidirSliding}} {
			if b.src == "" {
				continue
			}
			if *b.to, err = boolean(b.what, b.src); err != nil {
				return err
			}
		}
	}
	for _, k := range slices.Sorted(maps.Keys(st.Flags)) {
		v, err := value("flag "+k, st.Flags[k])
		if err != nil {
			return err
		}
		if !v.IsBool() {
			return fmt.Errorf("convert: %s: %s: flag %s is %v, not true or false", by, arch, k, v)
		}
		switch why, no := mjFlagsNotImplemented()[k]; {
		case no && v.AsBool():
			return fmt.Errorf("convert: %s: %s (%s): %w", arch, k, why, ErrNotImplemented)
		case v.AsBool():
			c.Flags |= mjFlags()[k]
			c.Flags2 |= mjFlags2()[k]
		default:
			c.Flags &^= mjFlags()[k]
			c.Flags2 &^= mjFlags2()[k]
		}
	}
	if f, ok := mjActivations()[st.Activation]; ok {
		c.Flags = c.Flags&^mjActivationFlags | f
	}
	if st.NormEps != "" {
		if c.RMSEps, err = number("norm_eps", st.NormEps); err != nil {
			return err
		}
	}
	for _, s := range []struct {
		what, src string
		to        *float32
	}{{"embd_scale", st.EmbdScale, &c.EmbdScale}, {"attn_softcap", st.AttnSoftcap, &c.AttnSoftcap},
		{"final_softcap", st.FinalSoftcap, &c.FinalSoftcap}, {"logit_div", st.LogitDiv, &c.LogitScale},
		{"clamp_kqv", st.ClampKQV, &c.ClampKQV}} {
		if s.src == "" {
			continue
		}
		if *s.to, err = number(s.what, s.src); err != nil {
			return err
		}
		if x := float64(*s.to); x < 0 || math.IsInf(x, 0) || math.IsNaN(x) {
			return fmt.Errorf("convert: %s: %s: %s is %g", by, arch, s.what, x)
		}
	}
	for _, s := range []struct {
		what, src string
		to        *float32
	}{{"residual_scale", st.ResidualScale, &c.ResidualScale}} {
		if s.src == "" {
			continue
		}
		if *s.to, err = number(s.what, s.src); err != nil {
			return err
		}
		if x := float64(*s.to); x < 0 || math.IsInf(x, 0) || math.IsNaN(x) {
			return fmt.Errorf("convert: %s: %s: %s is %g", by, arch, s.what, x)
		}
	}
	if tp := st.AttnTemp; tp != nil {
		if err := stateAttnTemp(by, arch, tp, number, c); err != nil {
			return err
		}
	}
	if st.MoEStep != "" {
		v, err := value("moe_step", st.MoEStep)
		if err != nil {
			return err
		}
		x, err := number("moe_step", st.MoEStep)
		switch {
		case v.IsNone():
		case err != nil:
			return err
		case x < 1 || x != float32(uint32(x)):
			return fmt.Errorf("convert: %s: %s: moe_step is %g, not a step", by, arch, x)
		default:
			c.MoEStep = uint32(x)
		}
	}
	if err := st.Router.apply(f, c); err != nil {
		return fmt.Errorf("convert: %s: %w", arch, err)
	}
	if st.WholeRotary {
		c.Stated.wholeRotary = by
	}
	if st.RopeBase != "" {
		if c.RopeBase, err = number("rope_base", st.RopeBase); err != nil {
			return err
		}
		if x := float64(c.RopeBase); !(x > 0) || math.IsInf(x, 0) {
			return fmt.Errorf("convert: %s: %s: rope_base is %g", by, arch, x)
		}
	}
	whole := func(what, src string) (uint32, error) {
		x, err := number(what, src)
		if err == nil && (x < 0 || x != float32(uint32(x))) {
			err = fmt.Errorf("convert: %s: %s: %s is %g, not a count", by, arch, what, x)
		}
		return uint32(x), err
	}
	counts := func(set map[string]*uint32, srcs map[string]string) error {
		for _, what := range slices.Sorted(maps.Keys(set)) {
			if *set[what], err = whole(what, srcs[what]); err != nil {
				return err
			}
		}
		return nil
	}
	if l := st.Latent; l != nil {
		if c.QLoraRank, err = whole("latent.q", l.Q); err != nil {
			return err
		}
		if l.KV != "" {
			if c.KVLoraRank, err = whole("latent.kv", l.KV); err != nil {
				return err
			}
			if c.KVLoraRank == 0 {
				return fmt.Errorf("convert: %s: %s: latent attention with no key-value rank", by, arch)
			}
		}
		if l.NormEps != "" {
			if c.LatentNormEps, err = number("latent.norm_eps", l.NormEps); err != nil {
				return err
			}
			if !(c.LatentNormEps > 0) {
				return fmt.Errorf("convert: %s: %s: latent.norm_eps is %g", by, arch, c.LatentNormEps)
			}
		}
	}
	if x := st.Indexer; x != nil {
		if err := counts(map[string]*uint32{"indexer.heads": &c.IdxHeads, "indexer.key_width": &c.IdxHeadDim,
			"indexer.top_k": &c.IdxTopK}, map[string]string{"indexer.heads": x.Heads,
			"indexer.key_width": x.KeyWidth, "indexer.top_k": x.TopK}); err != nil {
			return err
		}
		for _, b := range []struct {
			what, src string
			to        *uint32
		}{{"indexer.block", x.Block, &c.IdxBlock}, {"indexer.local", x.Local, &c.IdxLocal}} {
			if b.src == "" {
				continue
			}
			if *b.to, err = whole(b.what, b.src); err != nil {
				return err
			}
		}
		if x.Block != "" && c.IdxBlock == 0 {
			return fmt.Errorf("convert: %s: %s: an indexer selecting blocks of 0 positions", by, arch)
		}
		if err := indexerFits(c); err != nil {
			return fmt.Errorf("convert: %s: %s: %w", by, arch, err)
		}
		if err := blockIndexerFits(c); err != nil {
			return fmt.Errorf("convert: %s: %w", arch, err)
		}
	}
	if st.RopeSections != "" {
		v, err := value("rope_sections", st.RopeSections)
		if err != nil {
			return err
		}
		if !v.IsList() {
			return fmt.Errorf("convert: %s: %s: rope_sections is %v, not a list", by, arch, v)
		}
		secs := make([]int32, v.AsList().Len())
		for i := range secs {
			x := v.AsList().Get(i)
			if !x.IsInt() || x.AsInt() < 0 || x.AsInt() > math.MaxInt32 {
				return fmt.Errorf("convert: %s: %s: rope section %d is %v, not a count", by, arch, i, x)
			}
			secs[i] = int32(x.AsInt())
		}
		if len(secs) > 0 {
			if err := ropeSectionsFit(arch, secs, c); err != nil {
				return err
			}
		}
	}
	if r := st.Recurrent; r != nil {
		c.SSM = jlm.SSMConfig{}
		for _, s := range []struct {
			what, src string
			to        *uint32
		}{{"conv_kernel", r.ConvKernel, &c.SSM.ConvKernel}, {"groups", r.Groups, &c.SSM.Groups},
			{"inner", r.Inner, &c.SSM.Inner}, {"state_size", r.StateSize, &c.SSM.StateSize},
			{"heads_v", r.HeadsV, &c.SSM.NHeadV}} {
			if s.src == "" {
				continue
			}
			if *s.to, err = whole("recurrent."+s.what, s.src); err != nil {
				return err
			}
			if *s.to == 0 {
				return fmt.Errorf("convert: %s: incomplete recurrent geometry: %s is zero", arch, s.what)
			}
		}
		if err := recurrentFits(c.SSM); err != nil {
			return fmt.Errorf("convert: %s: %w", arch, err)
		}
	}
	if x := st.Streams; x != nil {
		if c.HCMult, err = whole("streams.count", x.Count); err != nil {
			return err
		}
		if c.HCMult < 2 {
			return fmt.Errorf("convert: %s: %s: %d residual streams", by, arch, c.HCMult)
		}
		if x.Iterations != "" {
			if c.HCIters, err = whole("streams.sinkhorn_iterations", x.Iterations); err != nil {
				return err
			}
			if c.HCEps, err = number("streams.eps", x.Eps); err != nil {
				return err
			}
			if c.HCIters == 0 || !(c.HCEps > 0) {
				return fmt.Errorf("convert: %s: %s: %d streams, %d Sinkhorn rounds at %g", by, arch, c.HCMult,
					c.HCIters, c.HCEps)
			}
		}
		if x.LowRank != "" {
			if c.HCLowRank, err = whole("streams.low_rank", x.LowRank); err != nil {
				return err
			}
			if c.HCLowRank == 0 {
				return fmt.Errorf("convert: %s: %s: %d streams gated at rank 0", by, arch, c.HCMult)
			}
		}
	}
	if x := st.OutputGroups; x != nil {
		if err := counts(map[string]*uint32{"output_groups.groups": &c.OGroups, "output_groups.rank": &c.OLoraRank},
			map[string]string{"output_groups.groups": x.Groups, "output_groups.rank": x.Rank}); err != nil {
			return err
		}
		if c.OGroups == 0 || c.OLoraRank == 0 || c.NHead%c.OGroups != 0 {
			return fmt.Errorf("convert: %s: %s: %d output groups of rank %d over %d heads", by, arch, c.OGroups,
				c.OLoraRank, c.NHead)
		}
	}
	if st.AttnResBlock != "" {
		if c.AttnResBlock, err = whole("attn_res_block", st.AttnResBlock); err != nil {
			return err
		}
	}
	if st.ExpertLatent != "" {
		if c.ExpertLatent, err = whole("expert_latent", st.ExpertLatent); err != nil {
			return err
		}
		if c.ExpertLatent == c.NEmbd {
			c.ExpertLatent = 0
		}
	}
	if x := st.Situ; x != nil {
		if c.SituBeta, err = number("situ.beta", x.Beta); err != nil {
			return err
		}
		if c.SituLinearBeta, err = number("situ.linear_beta", x.LinearBeta); err != nil {
			return err
		}
		for _, b := range []float64{float64(c.SituBeta), float64(c.SituLinearBeta)} {
			if !(b > 0) || math.IsInf(b, 0) {
				return fmt.Errorf("convert: %s: %s: situ bounds %g and %g: each bounds b*tanh(x/b), so it is "+
					"positive and finite", by, arch, c.SituBeta, c.SituLinearBeta)
			}
		}
	}
	if st.HashLayers != "" {
		if c.NHashLayers, err = whole("hash_layers", st.HashLayers); err != nil {
			return err
		}
		if c.NHashLayers > c.NLayer {
			return fmt.Errorf("convert: %s: %s: %d hash-routed blocks of %d", by, arch, c.NHashLayers, c.NLayer)
		}
	}
	if st.DeltaGate != "" {
		c.DeltaGate = mjDeltaGates()[st.DeltaGate]()
	}
	if st.AttnScale != "" {
		if c.AttnScale, err = number("attn_scale", st.AttnScale); err != nil {
			return err
		}
		if x := float64(c.AttnScale); !(x >= 0) || math.IsInf(x, 0) {
			return fmt.Errorf("convert: %s: %s: attn_scale is %g", by, arch, x)
		}
	}
	if st.Pooling != "" {
		if c.Stated.pooling, err = whole("pooling", st.Pooling); err != nil {
			return err
		}
	}
	if st.KVShared != "" {
		if c.NKVShared, err = whole("kv_shared", st.KVShared); err != nil {
			return err
		}
		if c.NKVShared != 0 && c.NKVShared >= c.NLayer {
			return fmt.Errorf("convert: %s: %d KV-sharing layers of %d", arch, c.NKVShared, c.NLayer)
		}
	}
	if st.PLEWidth != "" {
		if c.PLEDim, err = whole("ple_width", st.PLEWidth); err != nil {
			return err
		}
	}
	c.Stated.ropeFreqs = st.RopeFreqs
	if x := st.Sliding; x != nil {
		var g jlm.Geom
		var v uint32
		for _, b := range []struct {
			what, src string
			to        *uint32
		}{{"sliding.head_dim", x.HeadDim, &g.HeadDim}, {"sliding.value_dim", x.ValueDim, &v}, {"sliding.rotary", x.Rotary, &g.NRot}} {
			if *b.to, err = whole(b.what, b.src); err != nil {
				return err
			}
		}
		if v != g.HeadDim {
			return fmt.Errorf("convert: %s: sliding key width %d and value width %d", arch, g.HeadDim, v)
		}
		if g.HeadDim == 0 || g.NRot == 0 || g.NRot%2 != 0 || g.NRot > g.HeadDim {
			return fmt.Errorf("convert: %s: sliding head %d with rotary %d", arch, g.HeadDim, g.NRot)
		}
		c.Stated.sliding = &g
	}
	if st.ValueKeyWidth && c.HeadDimV != 0 {
		return fmt.Errorf("convert: %s: value width %d on a %d-wide key, and the value is as wide as the key", arch,
			c.HeadDimV, c.HeadDim)
	}
	if x := st.AltUp; x != nil {
		if c.PredStreams, err = whole("altup.streams", x.Streams); err != nil {
			return err
		}
		if c.PredStreams < 2 {
			return fmt.Errorf("convert: %s: %d AltUp streams: AltUp runs two or more", arch, c.PredStreams)
		}
		if x.Active != "" {
			a, err := whole("altup.active", x.Active)
			if err != nil {
				return err
			}
			if a != 0 {
				return fmt.Errorf("convert: %s: AltUp's active stream %d: %w", arch, a, ErrNotImplemented)
			}
		}
	}
	if st.LayersByKVHeads {
		if c.LayerKinds, err = kindsByKVHeads(f, c.NLayer); err != nil {
			return fmt.Errorf("convert: %s: %w", arch, err)
		}
	}
	if st.DeltaDecayBound != "" {
		v, err := value("delta_decay_bound", st.DeltaDecayBound)
		if err != nil {
			return err
		}
		if !v.IsNone() {
			lb, err := number("delta_decay_bound", st.DeltaDecayBound)
			if err != nil {
				return err
			}
			if x := float64(lb); !(x < 0) || math.IsInf(x, 0) {
				return fmt.Errorf("convert: %s: %s: delta_decay_bound %g: a bound is negative and finite", by, arch, lb)
			}
			c.DeltaDecay = jlm.DeltaDecayBounded(lb)
		}
	}
	count := func(what, src string) (uint64, error) {
		v, err := value(what, src)
		if err == nil && (!v.IsInt() || v.AsInt() < 0) {
			err = fmt.Errorf("convert: %s: %s: %s is %v, not a count", by, arch, what, v)
		}
		return uint64(v.AsInt()), err
	}
	uints := func(what, src string) ([]uint64, error) {
		v, err := value(what, src)
		if err != nil || v.IsNone() {
			return nil, err
		}
		if !v.IsList() {
			return nil, fmt.Errorf("convert: %s: %s: %s is %v, not a list", by, arch, what, v)
		}
		out := make([]uint64, v.AsList().Len())
		for i := range out {
			x := v.AsList().Get(i)
			if !x.IsInt() || x.AsInt() < 0 {
				return nil, fmt.Errorf("convert: %s: %s: %s[%d] is %v, not a count", by, arch, what, i, x)
			}
			out[i] = uint64(x.AsInt())
		}
		return out, nil
	}
	if st.QSARatios != "" {
		if c.Stated.qsaRatios, err = uints("qsa_ratios", st.QSARatios); err != nil {
			return err
		}
		c.Stated.qsa = true
	}
	if x := st.Indexer; x != nil {
		c.Stated.indexerTensor = x.Tensor
	}
	if x := st.Compression; x != nil {
		if c.Stated.compRatios, err = uints("compression.ratios", x.Ratios); err != nil {
			return err
		}
		c.Stated.compressor = x.Compressor
	}
	if n := st.NGram; n != nil {
		bs, err := uints("ngram.blocks", n.Blocks)
		if err != nil {
			return err
		}
		if len(bs) > 0 {
			g := ngramStated{blocks: bs, table: n.Table}
			for _, x := range []struct {
				what, src string
				to        *uint64
			}{{"ngram.size", n.Size, &g.size}, {"ngram.heads", n.Heads, &g.heads}, {"ngram.conv", n.Conv, &g.conv},
				{"ngram.width", n.Width, &g.width}, {"ngram.eos", n.EOS, &g.eos}, {"ngram.image", n.Image, &g.image}} {
				if *x.to, err = count(x.what, x.src); err != nil {
					return err
				}
			}
			for _, x := range []struct {
				what, src string
				to        *[]uint64
			}{{"ngram.multipliers", n.Multipliers, &g.mul}, {"ngram.offsets", n.Offsets, &g.off},
				{"ngram.vocabularies", n.Vocabularies, &g.voc}} {
				if *x.to, err = uints(x.what, x.src); err != nil {
					return err
				}
			}
			if err := ngramConfig(f, c, g); err != nil {
				return fmt.Errorf("convert: %s: %w", arch, err)
			}
		}
	}
	if st.Sparsity != "" {
		v, err := value("sparsity", st.Sparsity)
		if err != nil {
			return err
		}
		if !v.IsNone() {
			if !v.IsList() {
				return fmt.Errorf("convert: %s: %s: sparsity is %v, not a list", by, arch, v)
			}
			c.Stated.sparsity = make([]float32, v.AsList().Len())
			for i := range c.Stated.sparsity {
				x := v.AsList().Get(i)
				switch {
				case x.IsFloat():
					c.Stated.sparsity[i] = float32(x.AsFloat())
				case x.IsInt():
					c.Stated.sparsity[i] = float32(x.AsInt())
				default:
					return fmt.Errorf("convert: %s: %s: sparsity[%d] is %v, not a number", by, arch, i, x)
				}
			}
		}
	}
	if w := st.Window; w != nil {
		if err := stateWindow(by, f, w, number, whole, c); err != nil {
			return err
		}
	}
	if st.NoRopeEvery == "" {
		return nil
	}
	n, err := whole("no_rope_every", st.NoRopeEvery)
	switch {
	case err != nil:
		return err
	case n == 0:
		return nil
	case n == 1:
		return fmt.Errorf("convert: %s: every layer skips the rotary: %w", arch, ErrNotImplemented)
	case c.SWAWindow != 0:
		return fmt.Errorf("convert: %s: layers skipping the rotary beside a sliding window of %d: %w",
			arch, c.SWAWindow, ErrNotImplemented)
	}
	c.SWAPeriod = n
	c.Flags |= jlm.FlagNoPEGlobal
	return nil
}

// stateAttnTemp states the queries' temperature tp in c.
func stateAttnTemp(by, arch string, tp *mjStatesTemp, number func(what, src string) (float32, error), c *Config) error {
	s, err := number("attn_temp.scale", tp.Scale)
	if err != nil || s == 0 {
		return err
	}
	floor, err := number("attn_temp.floor", tp.Floor)
	if err != nil {
		return err
	}
	if floor < 1 || floor != float32(uint32(floor)) {
		return fmt.Errorf("convert: %s: %s: a temperature of %g with attn_temp.floor %g, no count to floor positions by",
			by, arch, s, floor)
	}
	off := float32(0)
	if tp.Offset != "" {
		if off, err = number("attn_temp.offset", tp.Offset); err != nil {
			return err
		}
	}
	if off < 0 || off != float32(uint32(off)) {
		return fmt.Errorf("convert: %s: %s: attn_temp.offset %g is not a whole count of positions: %w", by, arch, off, ErrNotImplemented)
	}
	c.AttnTempScale, c.AttnTempFloor, c.AttnTempOffset = s, uint32(floor), off
	return nil
}

// stateWindow states the sliding window w of f in c.
func stateWindow(by string, f *meta.File, w *mjStatesWindow, number func(what, src string) (float32, error),
	whole func(what, src string) (uint32, error), c *Config) error {
	arch := f.Arch()
	size, err := whole("window.size", w.Size)
	if err != nil {
		return err
	}
	if size == 0 && c.Flags.Has(jlm.FlagSWAChunked) {
		return fmt.Errorf("convert: %s: chunked attention over no chunk, every layer attending globally: %w", arch, ErrNotImplemented)
	}
	if size == 0 {
		if w.Period == "" {
			return nil
		}
		p, err := whole("window.period", w.Period)
		if err == nil && p != 0 {
			err = fmt.Errorf("convert: %s: %s: a window period over a window of 0", by, arch)
		}
		return err
	}
	if w.From != "" {
		from, err := whole("window.from", w.From)
		switch {
		case err != nil:
			return err
		case from >= c.NLayer:
			return nil
		case from > 0:
			return fmt.Errorf("convert: %s: the layers from %d on slide, which follows no period the container states: %w",
				arch, from, ErrNotImplemented)
		}
	}
	c.SWAWindow = size
	switch {
	case w.Period != "":
		if c.SWAPeriod, err = whole("window.period", w.Period); err != nil {
			return err
		}
	case w.Pattern != "":
		def, err := whole("window.pattern", w.Pattern)
		if err != nil {
			return err
		}
		if err := swaPatternOf(f, c, def); err != nil {
			return fmt.Errorf("convert: %s: %w", arch, err)
		}
		// A pattern of 0 is one the file must state, with a global layer in it.
		if def == 0 && (c.SWAPeriod == 0 || c.SWAPeriod > c.NLayer) {
			return fmt.Errorf("convert: %s: no sliding pattern with a global layer in it (period %d of %d layers)",
				arch, c.SWAPeriod, c.NLayer)
		}
	}
	if w.RopeBase != "" {
		if c.RopeBaseSWA, err = number("window.rope_base", w.RopeBase); err != nil {
			return err
		}
	}
	return nil
}

// indexerFits refuses an indexer missing a count, a key that is not whole
// groups of eight or does not hold the rotary, and one over latent attention
// with no query latent to project its query from; no counts state none.
func indexerFits(c *Config) error {
	switch {
	case c.IdxHeads|c.IdxHeadDim|c.IdxTopK == 0:
		return nil
	case c.IdxHeads == 0 || c.IdxHeadDim == 0 || c.IdxTopK == 0:
		return fmt.Errorf("an indexer of %d heads of %d, top %d", c.IdxHeads, c.IdxHeadDim, c.IdxTopK)
	case c.KVLoraRank != 0 && c.QLoraRank == 0:
		return fmt.Errorf("an indexer with no query latent (q_lora_rank %d, kv_lora_rank %d)",
			c.QLoraRank, c.KVLoraRank)
	case c.IdxHeadDim%8 != 0:
		return fmt.Errorf("indexer keys of %d, not whole groups of eight", c.IdxHeadDim)
	case c.NRot > c.IdxHeadDim:
		return fmt.Errorf("indexer heads of %d with a %d-wide rotary", c.IdxHeadDim, c.NRot)
	}
	return nil
}

// apply refuses a file whose keys contradict what r states its class's
// router does, and states the gate and the renormalisation in c.
func (r *mjRouter) apply(f *meta.File, c *Config) error {
	if r == nil {
		return nil
	}
	if r.Gate != "" {
		if kv, ok := f.Key("expert_gating_func"); ok {
			// The file's reading takes a gating key of 0 as softmax too.
			if v, _ := kv.Uint(); int64(v) != mjGates()[r.Gate] && !(r.Gate == "softmax" && v == 0) {
				return fmt.Errorf("expert_gating_func %d, and the class's router is %s: %w", v, r.Gate, ErrNotImplemented)
			}
		}
		switch r.Gate {
		case "sigmoid":
			c.Flags |= jlm.FlagExpertSigmoid
		case "sqrt_softplus":
			c.Flags2 |= jlm.Flag2ExpertSqrtSoftplus
		}
	}
	if kv, ok := f.Key("expert_weights_norm"); ok && r.Renormalise != "" {
		if v, _ := kv.Uint(); (v != 0) != (r.Renormalise == "always") {
			does := map[string]string{"always": "always renormalises", "never": "does not renormalise"}[r.Renormalise]
			return fmt.Errorf("expert_weights_norm %v, and the class's router %s: %w", v != 0, does, ErrNotImplemented)
		}
	}
	if r.Renormalise == "never" {
		c.Flags |= jlm.FlagNoExpertNorm
	}
	if kv, ok := f.Key("expert_weights_scale"); ok && r.Unscaled {
		if v, _ := kv.Float(); v != 0 && v != 1 {
			return fmt.Errorf("expert_weights_scale %g, and the class's router scales nothing: %w", v, ErrNotImplemented)
		}
	}
	if n, sh := f.UintKey("expert_count", 0), f.UintKey("expert_shared_count", 0); r.Shared != 0 && (n == 0 || sh != uint64(r.Shared)) {
		return fmt.Errorf("expert_count %d with %d shared experts, and the class's router is a mixture beside %d: %w",
			n, sh, r.Shared, ErrNotImplemented)
	}
	if kv, ok := f.Key("expert_used_count"); ok && r.Selects != 0 {
		if v, _ := kv.Uint(); v != uint64(r.Selects) {
			return fmt.Errorf("expert_used_count %d, and the class's router selects %d: %w", v, r.Selects, ErrNotImplemented)
		}
	}
	return nil
}

// kindsByKVHeads is each layer's kind off head_count_kv, which a GGUF
// writes per layer with zero on a KDA layer: the layers_by_kv_heads statement. A file with no
// such layer, or only such layers, is no hybrid and refused.
func kindsByKVHeads(f *meta.File, n uint32) ([]jlm.LayerKind, error) {
	kv, ok := f.Key("attention.head_count_kv")
	if !ok {
		return nil, fmt.Errorf("no attention.head_count_kv: the layer kinds are read off it")
	}
	vs, err := kv.Int32s()
	if err != nil {
		return nil, fmt.Errorf("attention.head_count_kv: %w (one count per layer, zero on a KDA layer)", err)
	}
	if uint32(len(vs)) != n {
		return nil, fmt.Errorf("attention.head_count_kv has %d entries for %d layers", len(vs), n)
	}
	kinds := make([]jlm.LayerKind, n)
	linear := 0
	for i, v := range vs {
		kinds[i] = jlm.LayerFullAttn
		if v == 0 {
			kinds[i], linear = jlm.LayerLinearAttn, linear+1
		}
	}
	if linear == 0 || linear == len(vs) {
		return nil, fmt.Errorf("%d of %d layers are linear: the statement states a hybrid", linear, len(vs))
	}
	return kinds, nil
}
