package jlm

import "fmt"

// The container's model description: typed fields, not a key-value bag. The
// source format's keys are namespaced by architecture, so reading one needs
// the architecture and another project's vocabulary, and a key nobody wrote
// looks like a key nobody read. Here the fields are fixed and their zero
// values documented. The architecture is a code selecting a graph this engine
// implements, so an unimplemented one is refused at conversion.

// LayerKind says what one repeating unit is. The container stores one per
// layer rather than a rule: the source carries no per-layer key, and engines
// hardcode "every fourth layer is full attention" against the architecture
// name. The converter writes down which layers carry a recurrent block.
type LayerKind uint8

const (
	LayerNone LayerKind = 0
	// LayerFullAttn is softmax attention over a KV cache.
	LayerFullAttn LayerKind = 1
	// LayerLinearAttn is a causal convolution and a gated delta rule over a
	// recurrent state whose size does not depend on the context.
	LayerLinearAttn LayerKind = 2
	// LayerSSD is a Mamba-2 mixer: the same causal convolution (with a bias)
	// over the same per-head state, stepped by the selective update -- the
	// delta rule with no key dot, dt in the gate's place and a D skip -- and
	// a gated RMSNorm of y*silu(z) grouped by SSM.Groups. Its code is apart
	// from the low ones so a concurrent addition of a kind does not collide.
	LayerSSD LayerKind = 8
	// LayerSSDAttn is Falcon-H1's block: softmax attention AND a Mamba-2
	// mixer side by side over the same normed input, their outputs summed
	// into one residual add before the FFN. It keeps a KV cache and a
	// recurrent state both.
	LayerSSDAttn LayerKind = 9
	// LayerShortConv is LFM2's gated short convolution: in_proj to B, C and
	// x, B*x through a depthwise causal convolution of SSM.ConvKernel taps
	// over NEmbd channels, C times that, out_proj. Its only state is the
	// convolution's window.
	LayerShortConv LayerKind = 10
	// LayerScan is Mamba-1's selective scan (Mamba, FalconMamba, Jamba): in
	// the delta rule's terms every one of SSM.Inner channels is a value head
	// of one row, with B and C shared by all of them and a decay that is a
	// vector over the state (exp(dt*A), A one row of StateSize per channel).
	// dt comes off a low-rank bottleneck of x (RoleSSMXDt, RoleSSMDtProj), B
	// and C off x too, each optionally RMS-normed (Jamba, FalconMamba).
	LayerScan LayerKind = 11
)

// Recurrent reports whether a layer keeps a recurrent state in place of a KV
// cache: a convolution window and a per-head state, both constant in the
// context. Every consumer of that state -- its allocation, migration, the
// prefix cache's restore point, a session's reset -- asks this, not one kind.
func (k LayerKind) Recurrent() bool {
	return k == LayerLinearAttn || k == LayerSSD || k == LayerSSDAttn || k == LayerShortConv ||
		k == LayerScan
}

// Attends reports whether a layer runs softmax attention over a KV cache.
func (k LayerKind) Attends() bool { return k == LayerFullAttn || k == LayerSSDAttn }

// QKNormOn is the one derivation of whether a block RMSNorms q and k: the
// model's flag, on every block that has attention. The converter's check, the
// reader's check, the host and the device all read it, so a container whose flag
// and tensors disagree is refused rather than run one way on one tier and
// another way on the other.
func QKNormOn(flag bool, kind LayerKind) bool {
	return flag && kind.Attends()
}

// QKNormAt is QKNormOn for text block b of this model. A block past
// LayerKinds (a prediction block) is attention.
func (c *Config) QKNormAt(b int) bool {
	return QKNormOn(c.Flags.Has(FlagQKNorm), c.layerKind(b))
}

func (c *Config) layerKind(b int) LayerKind {
	if b >= 0 && b < len(c.LayerKinds) {
		return c.LayerKinds[b]
	}
	return LayerFullAttn
}

func (k LayerKind) String() string {
	switch k {
	case LayerFullAttn:
		return "full"
	case LayerLinearAttn:
		return "linear"
	case LayerSSD:
		return "ssd"
	case LayerSSDAttn:
		return "ssd+attn"
	case LayerShortConv:
		return "shortconv"
	case LayerScan:
		return "mamba1"
	}
	return "layer(" + itoa(uint64(k)) + ")"
}

// Config is the model description. Every field is written by the converter and
// read by the engine; nothing is derived at load from a string.
type Config struct {
	// legacy is the architecture code a record written before v31 named: an
	// opaque number the migrations carry from one old version to the next
	// and hand the converter's check (Stating). From v31 a record names none.
	legacy uint16

	NLayer  uint32
	NEmbd   uint32
	NHead   uint32
	NKVHead uint32
	HeadDim uint32
	NRot    uint32 // rotary dimensions; equals HeadDim unless the model says otherwise
	NFFN    uint32
	NVocab  uint32
	NCtx    uint32

	RMSEps   float32
	RopeBase float32
	// AttnFactor scales cos and sin (phi3 LongRoPE). Zero means one.
	AttnFactor float32
	// EmbdScale multiplies the looked-up embedding. Zero means one.
	EmbdScale float32

	// Mixture of experts. NExpert 0 is a dense feed-forward.
	NExpert     uint32
	NExpertUsed uint32
	NFFNExp     uint32 // the PER-EXPERT width, which is not NFFN

	// LayerKinds is one entry per layer, or empty for a model whose every layer
	// is ordinary attention. A reader that finds it empty treats every layer as
	// LayerFullAttn, which is what every non-hybrid architecture is.
	LayerKinds []LayerKind

	// SSM is the linear-attention geometry, present only when some layer is
	// LayerLinearAttn.
	SSM SSMConfig

	// NFFNShExp is the shared expert's feed-forward width. A shared expert runs
	// for every token beside the routed ones and has its own gate; zero means
	// the model has none.
	NFFNShExp uint32

	// RopeSections splits a head's rotary pairs (not dimensions) between the
	// components of a multimodal position (t, h, w); the fourth entry is unused.
	// It is empty for every architecture whose position is a plain index, and
	// the sections must sum to NRot/2 (Qwen2-VL-2B: [16, 24, 24, 0], head_dim
	// 128). Read as dimensions they rotate a quarter of each head, fluently.
	RopeSections [4]uint32
	// RopeTable is the text rotary's table where its pairs turn by several
	// position axes: each entry's axis and frequency, in the order a row's
	// table holds them (RopePairs). PictureRope is how a picture's rows lie
	// on those axes. Together the twenty-ninth optional tail.
	RopeTable   []RopePair
	PictureRope PictureRope
	// Generation is how the model generates when a caller asks nothing,
	// stated at conversion: the thirtieth optional tail. Nil in a container
	// written before it, which generates as ReferenceGeneration says.
	Generation *Generation

	// Sliding-window attention. Zero for either means every layer sees the
	// whole history.
	SWAWindow   uint32
	SWAPeriod   uint32
	RopeBaseSWA float32

	// Logit softcapping: x = c*tanh(x/c), with c the cap. Zero means none.
	// gemma2 caps the attention scores at 50 and the output logits at 30, so
	// they are two fields.
	AttnSoftcap  float32
	FinalSoftcap float32

	// YaRN rotary scaling. YarnFactor 0 means none. The rotary's angles turn
	// by the factors the container states per pair (RoleRopeFreqs, and
	// RoleRopeFactorsLong past YarnOrigCtx), where the converter states
	// YaRN's divisors (convert.StateRotary); YarnFactor stays for the score's
	// magnitude (YarnLogMul), which is not a frequency. YarnOrigCtx is the
	// context the rotary was trained to, past which LongRoPE turns its long
	// factors. The cos and sin magnitude is AttnFactor's.
	//
	// YarnBetaFast, YarnBetaSlow and RopeLinear are a scaling stated by its
	// method, which an older writer kept: the correction range and a linear
	// factor dividing every angle. A container carrying either is refused
	// (UpgradeError) and converted again, since the rotary's per-pair
	// factors it carries do not include them.
	YarnFactor   float32
	YarnOrigCtx  uint32
	YarnBetaFast float32
	YarnBetaSlow float32
	RopeLinear   float32

	// HeadDimV is the value head's width when it differs from HeadDim. Zero
	// means they are equal, which is every architecture but MLA: its absorbed
	// form attends over a KVLoraRank+NRot key and returns a KVLoraRank value.
	HeadDimV uint32

	// NDenseLead is how many leading blocks have an ordinary dense
	// feed-forward before the mixture begins. Zero means every block is
	// whatever NExpert says. A count, because every model that has one ships a
	// prefix (source key "leading_dense_block_count").
	NDenseLead uint32

	// Multi-head Latent Attention. KVLoraRank 0 means the model has none and
	// every field in this block is unread.
	//
	// The block's attention is MQA over a compressed latent:
	//
	//	kv_a(x)          -> KVLoraRank + NRot            (RoleAttnKVA)
	//	                    RMSNormed over the first KVLoraRank (RoleAttnKVANorm)
	//	q                -> NHead * HeadDim              (RoleAttnQB, or
	//	                    RoleAttnQ directly when QLoraRank is 0)
	//	                    split HeadDim into
	//	                      HeadDim-NRot  "nope", not rotated
	//	                      NRot          "pe",   rotated
	//
	// The nope half of q is multiplied by RoleAttnKB into KVLoraRank and
	// concatenated with the rotated pe half, so the query is KVLoraRank + NRot
	// wide and matches the cached row. RoleAttnVB takes the attention's
	// KVLoraRank-wide result back out to HeadDimV per head before RoleAttnOut.
	//
	// NRot is the rotary half and there is no second field for it: the source
	// writes qk_rope_head_dim into rope.dimension_count, so a separate field
	// could only disagree.
	//
	// HeadDim is the natural width (qk_nope+qk_rope, 192 on DeepSeek), not the
	// absorbed KVLoraRank+NRot (576); the converter reads key_length_mla and
	// derives the absorbed width. The softmax is scaled by sqrt(HeadDim).
	//
	// The cache holds one row per position for the whole layer, not one per
	// head, which is the point of the mechanism.
	QLoraRank  uint32 // 0 means q projects from the residual in one step
	KVLoraRank uint32

	// YarnLogMul is the multiplier on YaRN's magnitude correction, ln(factor).
	// Zero means the standard 0.1.
	//
	// It is 0.1*mscale_all_dim, the value a GGUF's
	// rope.scaling.yarn_log_multiplier holds (mscale_all_dim is it over 0.1). It reaches
	// two places: AttnFactor scales cos and sin, and the attention softmax is
	// scaled by the square of the same correction.
	YarnLogMul float32

	// ExpertScale multiplies the routed mixture weights after any
	// renormalisation -- DeepSeek's routed_scaling_factor. Zero means one.
	ExpertScale float32

	// Grouped expert selection. NExpertGroup 0 or 1 means the top-k is taken
	// over every expert at once, which is every mixture here before DeepSeek.
	//
	// Otherwise the experts divide into NExpertGroup contiguous groups, each
	// group scores as the sum of its top two biased weights, the best
	// NExpertGroupUsed groups survive, and the top-k runs over those alone.
	// Kimi-K2 sets both to 1, so the grouped path must reduce exactly to the
	// ungrouped one.
	NExpertGroup     uint32
	NExpertGroupUsed uint32

	// legacyPredict is the count of prediction blocks a record written before
	// v33 carried, which the migration to v33 holds to the blocks the graph
	// statement states past the trunk (PredictionBlocks). A v33 record
	// carries no count.
	legacyPredict uint32

	// MoEStep interleaves dense and mixture blocks: block il has a mixture
	// feed-forward when (il+1) % MoEStep == 0. Zero or one means every block
	// past NDenseLead is whatever NExpert says. Maverick is 2 (odd blocks are
	// mixtures), Scout 1. It is a period, where NDenseLead is a prefix; a block
	// is a mixture only when both allow it.
	MoEStep uint32

	// Attention temperature: the query is scaled by
	//
	//	1 + AttnTempScale * ln(1 + floor((pos + AttnTempOffset) / AttnTempFloor))
	//
	// before the scores, on the NoPE layers when FlagNoPEGlobal is set
	// (Llama 4) and on every layer otherwise (mistral3's form). AttnTempScale 0
	// means none. Llama 4's constants are 0.1, 8192 and 1. The factor is 1
	// below AttnTempFloor - AttnTempOffset, so a gate needs a small floor.
	AttnTempScale  float32
	AttnTempFloor  uint32
	AttnTempOffset float32

	// AttnScale is the attention score multiplier when the model states one:
	// Granite's attention.scale, and gemma2/gemma3 27B's 1/sqrt(NEmbd/NHead)
	// (query_pre_attn_scalar, not the head width). Zero means 1/sqrt(HeadDim).
	// YaRN's magnitude correction still multiplies whatever this is.
	//
	// ResidualScale multiplies each block's attention and FFN output before
	// its residual add; zero means one. LogitScale divides the logits; zero
	// means one. The three are a second optional tail; see encodeConfig.
	AttnScale     float32
	ResidualScale float32
	LogitScale    float32

	// ClampKQV clamps q, k and v to [-ClampKQV, ClampKQV] after their
	// projections (and biases) and before any norm or rotary: DBRX's
	// clip_qkv. Zero means none. A third optional tail, written only for
	// ArchDBRX; see encodeConfig.
	ClampKQV float32

	// DeltaDecay and DeltaGate are the delta rule's decay over its logits (one
	// input, a row of decays in (0, 1)) and its output gate over the gate's
	// projection and the normed output (two inputs), as the converter states
	// them (DeltaDecaySoftplus and friends); nil on a model with no delta
	// rule. A tail of their own; see encodeConfig.
	DeltaDecay, DeltaGate *Program
	// Geoms is each text block's own geometry where the blocks do not all
	// attend and feed forward at the model's (NKVHead, HeadDim, NRot and NFFN
	// above): one per block, or none. A tail of its own; see encodeConfig.
	Geoms []Geom
	// Flags2 are the quirks past the 32 bits of Flags, carried in the same
	// tail. See Flag2VNorm.
	Flags2 Flags2
	// Gemma 4's E2B/E4B, in the same tail. NKVShared is how many of the last
	// layers compute no k and v and attend to the history of the last earlier
	// layer of their own kind (KVSource). PLEDim is the width of each layer's
	// slice of the per-layer embeddings (RolePLETokEmbd and friends), zero
	// for none.
	NKVShared, PLEDim uint32

	// DeepSeek V3.2's lightning indexer (ArchDeepseek32): IdxHeads heads of
	// IdxHeadDim score every cached position for each query, and attention
	// reads the IdxTopK best. Zero heads means none. A fifth optional tail,
	// written only for ArchDeepseek32; see encodeConfig.
	IdxHeads, IdxHeadDim, IdxTopK uint32

	// PredStreams residual streams each block predicts from all of them and
	// corrects by its active stream's change (Gemma 3n's AltUp; zero for one,
	// the ordinary residual), and a gaussian top-k on the gate of the first
	// NSparse blocks' FFNs, which keeps what lies SparseStd standard
	// deviations above the gate row's mean. A sixth optional tail, written
	// only for ArchGemma3n; see encodeConfig.
	PredStreams, NSparse uint32
	SparseStd            float32

	// MiniMax Sparse Attention (ArchMiniMaxM3): the indexer scores BLOCKS of
	// IdxBlock positions, each block by its best position, one selection per
	// kv group (IdxHeads == NKVHead), and attention reads the IdxTopK best
	// blocks with the IdxLocal blocks ending at the query's own forced in.
	// Zero is DeepSeek V3.2's per-position selection. A seventh optional
	// tail, written only for ArchMiniMaxM3; see encodeConfig.
	IdxBlock, IdxLocal uint32

	// DeepSeek V4 (ArchDeepseek4): HCMult residual streams mixed by
	// hyper-connections whose stream mixer is HCIters Sinkhorn rounds at
	// HCEps; the attention output projected through OGroups groups of
	// OLoraRank; CompKinds says per block whether it compresses (CompCSA every
	// CompRateCSA positions, with the indexer; CompHCA every CompRateHCA,
	// attending to every entry; CompNone a sliding window alone); the first
	// NHashLayers blocks route by token id. An eighth optional tail, written
	// only for ArchDeepseek4; see encodeConfig.
	HCMult, HCIters          uint32
	HCEps                    float32
	OGroups, OLoraRank       uint32
	CompRateCSA, CompRateHCA uint32
	NHashLayers              uint32
	CompKinds                []CompKind

	// Kimi-K3 (ArchKimiK3): a residual checkpoint every AttnResBlock blocks
	// (zero for none), the routed experts at ExpertLatent (zero for n_embd),
	// the situ activation's two bounds (SituBeta on the gate, SituLinearBeta
	// on up; zero SituBeta is no situ), KDA's decay bound (zero for the
	// softplus decay; a set bound is negative) and the MLA latent norms'
	// epsilon (zero for RMSEps). A ninth optional tail; see encodeConfig.
	AttnResBlock, ExpertLatent uint32
	SituBeta, SituLinearBeta   float32
	KDALowerBound              float32
	LatentNormEps              float32

	// Qwen3.8-Flash-Next (ArchQwen4Exp), an eleventh optional tail; see
	// encodeConfig. HCMult (above) streams mixed through a HCLowRank gate.
	// QSARatio is the QSA block size (zero: the attention blocks attend every
	// position), with IdxHeads/IdxHeadDim/IdxTopK the indexer's heads, width
	// and token budget. NGramBlock is the one-based block that adds the
	// n-gram embedding (zero for none): NGram-grams for n = 2..NGram,
	// NGramHeadsPer heads each, so (NGram-1)*NGramHeadsPer heads of
	// NGramRowDim; head h of a token reads table row
	//
	//	(t0*NGramMul[0] ^ ... ^ t(n-1)*NGramMul[n-1]) mod NGramVocab[h] + NGramOff[h]
	//
	// over the token and its predecessors, unsigned 64-bit, where a
	// predecessor at or before an NGramEOS (or before the sequence) reads as
	// NGramEOS. NGramImage stands in for a picture's rows. NGramConv is the
	// convolution's taps, at a dilation of NGram.
	HCLowRank                    uint32
	QSARatio                     uint32
	NGramBlock, NGram            uint32
	NGramHeadsPer, NGramRowDim   uint32
	NGramConv                    uint32
	NGramEOS, NGramImage         uint32
	NGramMul, NGramOff, NGramVoc []uint64

	// A decision model (decision.go): the head blocks that end the stack and
	// the token budget of the question and options, and its fitted
	// temperatures. A tenth optional tail; see encodeConfig.
	DecisionBlocks     uint32
	DecisionHeadTokens uint32
	DecisionTemps      []DecisionTemp
	// DecisionHeads is the head blocks' attention head count, which Laya's
	// reference sets as max(1, n_embd/64) whatever the encoder's is.
	DecisionHeads uint32
	// DecisionRouting is Clef's routing blocks, before its DecisionBlocks
	// joint ones, and DecisionEps the head's LayerNorm epsilon (torch's
	// default, which the reference never sets). An eleventh optional tail;
	// see encodeConfig.
	DecisionRouting uint32
	DecisionEps     float32
	// DecisionLabels is a label readout's statement, nil for a readout of
	// another mechanism. The twenty-fifth optional tail; see encodeConfig.
	DecisionLabels *DecisionLabels
	// MarkerPrompt is a marker head's prompt (Flag2HeadBlocks), nil for a
	// readout of another mechanism. The twenty-sixth optional tail.
	MarkerPrompt *MarkerPrompt
	// JointHead is a joint head's statement (Clef's JointSchemaHead), nil
	// for a readout of another mechanism. The twenty-seventh optional tail.
	JointHead *JointHead
	// Blocks are the blocks' graphs where the converter states them.
	Blocks BlockGraphs
	// Front are the graphs of the parts outside the blocks where the
	// converter states them (FrontGraphs). The thirty-first optional tail.
	Front FrontGraphs
	// WeightsOf is, per block of the text's block space (the trunk, the
	// head blocks and the prediction blocks), the page of the text page
	// array holding the weights it reads, where some block reads another's:
	// the passes of an unrolled loop past the first run the first pass's
	// weights, each with its own history and state. Nil is every block its
	// own page. A block's entries are its page's (Entry.Block is the page),
	// read once and resident once on a device. The thirty-second optional
	// tail.
	WeightsOf []uint32
	// Windows is, per text block, the window of positions it attends over,
	// zero for every position, where the sliding blocks follow no period
	// (SWAPeriod is zero then, and SWAWindow the widest window). Nil is
	// SWAPeriod's statement. The thirty-third optional tail.
	Windows []uint32
	// TokenLabels names a token classifier's labels by their id, the
	// readout's rows in order: a model that reads one label a token out of
	// its last rows (the stated tag readout). Nil for none. The
	// thirty-fourth optional tail.
	TokenLabels []string
	// PoolFrom is the rows before a mean pool's: a pool over the rows past
	// an instruction the prompt carries before its text. The thirty-fifth
	// optional tail.
	PoolFrom uint32
	// EmbedWrap is the instruction an embedding model's text is wrapped
	// in before it is tokenized: the text, its surrounding white space
	// removed, between EmbedWrap[0] and EmbedWrap[1]. The thirty-sixth
	// optional tail.
	EmbedWrap [2]string

	// Acts are the FFN activations the blocks apply, each stated in the op
	// language (Expr), and ActLayers each layer's index into them (none:
	// Acts[0] for every layer). The converter states them; the engine reads
	// no activation's formula. A thirteenth optional tail; see encodeConfig.
	Acts      []Expr
	ActLayers []uint8
	// RouterScore is a mixture's score of each expert from its router's
	// logits (operand 0, the row of every expert's logit), stated in the op
	// language: what the selection ranks and the routed weights are taken
	// from. Empty where the model has no mixture, or routes by weights that
	// are not the selected scores. The converter states it; the engine reads
	// no gating function's name. A fourteenth optional tail; see
	// encodeConfig.
	RouterScore Expr
	// RouterWeight is a mixture's routed weight where it is not the
	// selected score, stated in the op language over operand 0, the
	// router's logits with the experts picked before this pick removed
	// (-inf), and operand 1, this pick's logit: a row of every expert's, the
	// pick's element its weight. Empty where the weights are the selected
	// scores. A fifteenth optional tail; see encodeConfig.
	RouterWeight Expr
	// Streams is a residual of several streams, where the converter states
	// them: their count, what each block's sublayers read and write, and
	// the head's read (streams.go). The sixteenth optional tail; see
	// encodeConfig.
	Streams Streams
	// Revision is the converter's statement revision the container was
	// written at (StatementRevision), 0 for one written before it. With
	// RopeScaleSWA and BidirLayers, the seventeenth optional tail.
	Revision uint8
	// RopeScaleSWA is the sliding layers' rotary magnitude (YaRN's attention
	// factor) where it is not the full layers' (AttnFactor); 0 is theirs.
	RopeScaleSWA float32
	// BidirLayers is, per layer, whether a picture's rows see each other in
	// its attention; nil is every layer.
	BidirLayers []bool
	// ActQuant is how every projection's input is quantized before the
	// product, ActQuantNone for not at all. The eighteenth optional tail.
	ActQuant ActQuant
	// Selection is how the blocks' attention selects the history it reads,
	// nil where it reads every position. The twentieth optional tail.
	Selection *Selection

	Flags Flags
}

// CompKind is a DeepSeek V4 block's attention: a sliding window alone, or the
// window and a compressed history.
type CompKind uint8

const (
	// CompNone is a sliding-window block with no compressor.
	CompNone CompKind = iota
	// CompCSA compresses overlapping windows of 2*CompRateCSA positions every
	// CompRateCSA and keeps the lightning indexer's IdxTopK entries per query.
	CompCSA
	// CompHCA compresses every CompRateHCA positions and attends to every
	// entry.
	CompHCA
)

// Flags2 are boolean quirks past Flags' 32 bits, in the fourth optional tail.
type Flags2 uint32

const (
	// Flag2VNorm RMSNorms each head of v with no weight before it is cached
	// (Gemma 4's v_norm, with_scale=False).
	Flag2VNorm Flags2 = 1 << 0
	// Flag2DenseMoE is Gemma 4's mixture block (26B-A4B): every mixture block
	// also runs a dense MLP, in parallel, and each branch has its own norms.
	// The dense MLP reads RoleFFNNorm's output and is post-normed by
	// RolePostFFNNorm1; the mixture's experts read RoleFFNNorm2's and are
	// post-normed by RolePostFFNNorm2; its router reads an RMSNorm of the
	// residual weighted by RoleRouterNorm; the two branches' sum is post-normed
	// by RolePostFFNNorm before the residual add. The dense MLP is carried as
	// the shared expert's roles (RoleShExpGate/Up/Down), ungated. The bit is
	// the converter's: a reader takes the block from the roles it holds.
	Flag2DenseMoE Flags2 = 1 << 1
	// Flag2DoubleFFN is an older writer's statement that the feed-forward of
	// every KV-sharing layer is twice NFFN wide; a reader takes it into Geoms
	// (olderGeoms), and nothing writes it.
	Flag2DoubleFFN Flags2 = 1 << 2
	// Flag2SwiGLUClamp makes the gated activation DeepSeek V4's clamped
	// SwiGLU: silu(min(gate, 10)) * clamp(up, -10, 10), in the experts and
	// the shared expert. The limit is the architecture's literal (every
	// reference's default and the published config's).
	Flag2SwiGLUClamp Flags2 = 1 << 3
	// Flag2ExpertSqrtSoftplus makes the router's gate sqrt(softplus(logit))
	// over each expert (DeepSeek V4's scoring_func), in place of the softmax
	// or FlagExpertSigmoid's sigmoid.
	Flag2ExpertSqrtSoftplus Flags2 = 1 << 4
	// Flag2DeltaSigmoidGate gates the delta rule's output norm by sigmoid(z)
	// where qwen3next's gate is silu(z) (Qwen3.8-Flash-Next's
	// output_gate_type).
	Flag2DeltaSigmoidGate Flags2 = 1 << 5
	// Flag2CentredConv is an older writer's statement that a short
	// convolution reads the rows on both sides of its own, which a
	// non-causal model's does (FlagNonCausal); nothing reads or writes it.
	Flag2CentredConv Flags2 = 1 << 6
	// Flag2RopeTail is a rotary that turns each head's last NRot elements,
	// the head's first HeadDim-NRot left as they are.
	Flag2RopeTail Flags2 = 1 << 7
	// Flag2KeyValue is an attention that reads its key as its value: the
	// block stores no v projection, and the value is the key after its norm
	// and rotary.
	Flag2KeyValue Flags2 = 1 << 8
	// Flag2QUnitNorm is q's heads RMS-normed with no weight before the
	// rotary.
	Flag2QUnitNorm Flags2 = 1 << 9
	// Flag2OutUnrotated is an attention output turned back by the rotary at
	// the query's position before the output projection (a value that is
	// its rotated key carries the rotation).
	Flag2OutUnrotated Flags2 = 1 << 10
	// Flag2HeadBlocks is a marker head whose DecisionBlocks blocks after the
	// trunk are the model's blocks: pre-norm, LayerNorms at DecisionEps,
	// DecisionHeads heads attending both ways with no position encoding and
	// no window, the first adding the question type's row of its
	// RoleTokenTypes to its input; the trunk's last block closes on the
	// trunk's final norm (RoleLayerOutNorm), and the model's head scores the
	// marker rows.
	Flag2HeadBlocks Flags2 = 1 << 11
	// Flag2MarkerPointer is a pointer readout over the final rows: the output
	// norm and RoleScorerOut's projection of the prompt's last row and of
	// each option's marker row, an option's score the last row's first half
	// dotted with its marker's second half over the root of their width.
	// Its prompt is MarkerPrompt.
	Flag2MarkerPointer Flags2 = 1 << 13
	// Flag2MediaPrefix means a media prefix's rows -- a request's pictures
	// before its text -- attend and convolve within the prefix alone, the
	// text's rows over every row (d1-omni's encoder: its media queries mask
	// the text keys, and its convolution's right tap stops at the prefix).
	Flag2MediaPrefix Flags2 = 1 << 14
	// Flag2MediaUncalibrated means a decision readout asked about media
	// reads its logits at temperature 1, its stated temperatures the text
	// alone's (d1-omni's calibrate).
	Flag2MediaUncalibrated Flags2 = 1 << 15
	// Flag2SWAGlobalFirst makes the first layer of each SWAPeriod the one
	// attending to everything, the rest windowed (ModernBERT's), where the
	// period's last is otherwise.
	Flag2SWAGlobalFirst Flags2 = 1 << 12
)

// Has reports whether every bit of f2 is set.
func (f Flags2) Has(f2 Flags2) bool { return f&f2 == f2 }

// Geom is one block's shape: its kv heads, their width, the rotary width it
// turns and its feed-forward width.
type Geom struct {
	NKVHead, HeadDim, NRot, NFFN uint32
}

// QKVAct is the element-wise function q, k and v pass through straight
// after their projections (and biases), before any norm or rotary: the clamp
// to [-ClampKQV, ClampKQV] where the container states a bound, nil where it
// states none.
func (c *Config) QKVAct() *Expr {
	if c.ClampKQV == 0 {
		return nil
	}
	b := c.ClampKQV
	return &Expr{Terms: []Term{
		{Fn: FnMax, Args: [3]Arg{{Kind: ArgIn}, {Kind: ArgConst, Value: -b}}},
		{Fn: FnMin, Args: [3]Arg{{Kind: ArgTerm, Index: 0}, {Kind: ArgConst, Value: b}}},
	}}
}

// GeomAt is text block b's geometry: its own where Geoms states one, the
// model's otherwise.
func (c *Config) GeomAt(b int) Geom {
	if b >= 0 && b < len(c.Geoms) {
		return c.Geoms[b]
	}
	return Geom{NKVHead: c.NKVHead, HeadDim: c.HeadDim, NRot: c.NRot, NFFN: c.NFFN}
}

// HeadDimAt, NKVHeadAt and NRotAt are text block b's attention geometry
// (GeomAt).
func (c *Config) HeadDimAt(b int) uint32 { return c.GeomAt(b).HeadDim }

func (c *Config) NKVHeadAt(b int) uint32 { return c.GeomAt(b).NKVHead }

func (c *Config) NRotAt(b int) uint32 { return c.GeomAt(b).NRot }

// KVShared reports that text block b computes no k and v of its own and
// attends to KVSource(b)'s history: an attending block of the trunk's last
// NKVShared.
func (c *Config) KVShared(b int) bool {
	return c.NKVShared != 0 && uint32(b) >= c.NLayer-c.NKVShared && uint32(b) < c.NLayer && c.layerKind(b).Attends()
}

// KVSource is the block whose history block b attends to: b itself, or for a
// KV-sharing block the last attending block before the shared run of b's own
// kind (sliding or global), as transformers' store_full_length_kv picks it. -1
// when no such block exists, which a reader refuses.
func (c *Config) KVSource(b int) int {
	if !c.KVShared(b) {
		return b
	}
	for j := int(c.NLayer-c.NKVShared) - 1; j >= 0; j-- {
		if c.Sliding(j) == c.Sliding(b) && c.layerKind(j).Attends() {
			return j
		}
	}
	return -1
}

// NFFNAt is text block b's feed-forward width (GeomAt).
func (c *Config) NFFNAt(b int) uint32 { return c.GeomAt(b).NFFN }

// HeadBlocks is how many blocks after the trunk are the model's blocks
// (Flag2HeadBlocks's DecisionBlocks), before any prediction block.
func (c *Config) HeadBlocks() uint32 {
	if c.Flags2.Has(Flag2HeadBlocks) {
		return c.DecisionBlocks
	}
	return 0
}

func (c *Config) swaOr(b int, swa, global uint32) uint32 {
	if swa != 0 && c.Sliding(b) {
		return swa
	}
	return global
}

// Flags are the architecture's boolean quirks. Named bits, so a reader that
// does not know a flag skips a bit rather than mis-parsing a record.
type Flags uint32

const (
	// FlagGELU makes the feed-forward GELU-tanh instead of SiLU.
	FlagGELU Flags = 1 << 0
	// FlagTiedEmbd means there is no RoleOutput: the head IS RoleTokenEmbd.
	FlagTiedEmbd Flags = 1 << 1
	// FlagQKNorm RMSNorms q and k before the rotary.
	FlagQKNorm Flags = 1 << 2
	// FlagQKNormWide makes that one norm over the whole projection rather than
	// one per head. Same tensors, same position, different arithmetic.
	FlagQKNormWide Flags = 1 << 3
	// FlagNoExpertNorm skips dividing the top-k mixture weights by their sum.
	// Stated as a skip so the zero value is what most architectures want.
	FlagNoExpertNorm Flags = 1 << 4
	// FlagFusedQKV is retired and must not be set: convert.unfuse splits a
	// fused attn_qkv into RoleAttnQ/K/V (a packed row range has no byte range
	// the device tier can read). The bit stays reserved rather than reused,
	// since a value that changes meaning between versions is what the version
	// number exists to prevent.
	FlagFusedQKV Flags = 1 << 5
	// FlagFusedGateUp is retired for the same reason; see FlagFusedQKV.
	FlagFusedGateUp Flags = 1 << 6
	// FlagRopeNeox pairs (i, i+NRot/2) instead of (2i, 2i+1).
	FlagRopeNeox Flags = 1 << 7
	// FlagAttnOutGate means the q projection is double width and its second
	// half is a gate: out = attn_out * sigmoid(gate). The gate is not a
	// separate tensor on a full-attention layer, hence a flag, not a role.
	FlagAttnOutGate Flags = 1 << 8
	// FlagQuickGELU makes the activation x*sigma(1.702x) (CLIP's) rather than
	// GELU-tanh or SiLU; the three activations are three kernels. Setting both
	// this and FlagGELU is refused at conversion.
	FlagQuickGELU Flags = 1 << 9

	// FlagVisionRope says the tower carries no learned position table and
	// rotates q and k by the patch's (row, column) instead (Qwen2-VL's ViT). It
	// is a flag rather than inferred from a missing table, so a truncated CLIP
	// file is not silently accepted as a position-free tower.
	FlagVisionRope Flags = 1 << 10

	// FlagSwiGLUOAI makes the gated activation gpt-oss's: with g the gate and u
	// the up projection, x = min(g, 7), y = clamp(u, -7, 7), and the output is
	// x*sigma(1.702x)*(y+1). Both constants are the architecture's. Setting
	// both this and FlagGELU is refused at load.
	FlagSwiGLUOAI Flags = 1 << 11

	// FlagYarnExact takes YaRN's correction range as computed rather than
	// floored and ceiled, as gpt-oss's own configuration says ("truncate":
	// false), matching OpenAI's reference implementation. It is the
	// converter's: StateRotary states the range's divisors per pair and
	// clears it.
	FlagYarnExact Flags = 1 << 12

	// FlagExpertSigmoid makes the router's gate sigmoid over each expert's
	// logit instead of a softmax over all of them. A sigmoid's top-k weights
	// sum to nothing in particular, so whether to renormalise
	// (FlagNoExpertNorm) and what to scale by (ExpertScale) are separate,
	// orthogonal choices; DeepSeek uses all three.
	FlagExpertSigmoid Flags = 1 << 13

	// FlagNoPosEnc says the attention blocks apply no positional encoding at
	// all. Position still orders the causal mask; it never reaches q or k.
	//
	// It is not NRot == 0: Kimi-Linear's MLA keeps qk_rope_head_dim channels
	// that it concatenates unrotated, and NRot sizes the absorbed key and the
	// cache row. A rotation by position 0 is the identity, so wrongly roping a
	// NoPE model is exact on the first token and wrong after.
	FlagNoPosEnc Flags = 1 << 14

	// FlagNonCausal says every position attends to every position of its
	// input: an encoder's attention (BERT, EmbeddingGemma). With a sliding
	// window it is symmetric, |i - j| <= SWAWindow/2, as the model's
	// transformers class computes.
	FlagNonCausal Flags = 1 << 15

	// The pooling bits say how an embedding is read out of the last residual,
	// and their presence makes a container an embedding model. At most one is
	// set: the mean over every position, the first position (a BERT [CLS]), or
	// the last (qwen3-embedding, whose tokenizer appends the EOS it pools). The
	// pooled vector is then L2-normalised. Bits rather than a field, so the
	// config record's layout does not change.
	FlagPoolMean Flags = 1 << 16
	FlagPoolCLS  Flags = 1 << 17
	FlagPoolLast Flags = 1 << 18

	// FlagSWAChunked makes the sliding-window layers attend within a chunk
	// rather than a window: position p sees keys floor(p/SWAWindow)*SWAWindow
	// through p (Llama 4's iRoPE). The two masks agree only inside the first
	// chunk, so a wrong one is exact on every short prompt.
	FlagSWAChunked Flags = 1 << 19

	// FlagNoPEGlobal says the global layers (those Config.SWA leaves
	// unwindowed) carry no positional encoding, and only the windowed ones
	// rotate: Llama 4's NoPE layers, and cohere2's "rope only on the sliding
	// layers". Per layer, unlike FlagNoPosEnc.
	FlagNoPEGlobal Flags = 1 << 20

	// FlagQKL2Norm RMSNorms each head of q and k with no weight, after the
	// rotary, on the layers that rotate (Llama 4's Llama4TextL2Norm, eps
	// RMSEps). FlagQKNorm instead carries a learned weight and runs before the
	// rotary.
	FlagQKL2Norm Flags = 1 << 21

	// FlagExpertWeightIn applies the routed weight to the expert's input rather
	// than its output (Llama 4): silu(w*g)*(w*u) is not w*silu(g)*u. Since gate
	// and up are linear, the engine scales their outputs by w and sums the down
	// projections at weight one.
	FlagExpertWeightIn Flags = 1 << 22
	// FlagDeltaKeyTiled pairs value head vh of a gated delta rule with key head
	// vh % n_k_heads (tiled) instead of vh / (n_v_heads/n_k_heads) (grouped).
	// It records how the file orders its value heads: a qwen35 GGUF
	// holds them reordered to tiled and a qwen3next GGUF does not. Undoing the reorder would split
	// Q4_K super-blocks of ssm_out, so the container states the pairing. With
	// one value head per key head the pairings coincide and the flag is unset.
	FlagDeltaKeyTiled Flags = 1 << 23
	// FlagLayerNorm makes every norm of the text graph a LayerNorm,
	// (x-mean)/sqrt(var+eps)*w + b, where earlier architectures use RMSNorm.
	// The bias is a tensor (RoleAttnNormBias and siblings) and may be absent:
	// a bias-free LayerNorm (command-r) still centres every row, so the flag is
	// independent of the bias.
	FlagLayerNorm Flags = 1 << 24
	// FlagParallel is the parallel residual: attention and the FFN both read
	// the block's input, and both outputs add into it,
	//
	//	x += attn(norm_a(x)) + ffn(norm_f(x))
	//
	// where norm_f is the FFN norm when the block carries one and the same
	// normed row as attention when it does not (phi-2, command-r, falcon-7b).
	// Running it sequentially is fluent.
	FlagParallel Flags = 1 << 25
	// FlagReLU2 makes the feed-forward's activation max(x, 0)^2 (Nemotron's
	// relu2), a fourth kernel beside SiLU, FlagGELU and FlagSwiGLUOAI. Setting
	// it with either other flag is refused at load.
	FlagReLU2 Flags = 1 << 26
	// FlagQKNormPostRope moves the q/k norm after the rotary (Hunyuan). A
	// weighted norm does not commute with a rotation, but the unweighted part
	// does -- a rotation keeps each head's RMS -- so the converter folds the k
	// weight into q's: the k norm is stored as ones and applied before the
	// rotary as FlagQKNorm's is, and q's norm, weighted by w_q*w_k, runs after
	// it. The scores are the model's (q.k is a sum over dimensions, and both
	// weights are per dimension, shared by every head), and the KV cache holds
	// the unweighted normed key on every tier. See convert.foldPostRopeQKNorm.
	FlagQKNormPostRope Flags = 1 << 27
	// FlagVisionBicubic says a tower's pictures are resampled bicubic where
	// its family's processor class defaults to bilinear: LFM2-VL's
	// image_resize_algo, which d1's file states and LFM2-VL's older files do
	// not. A vision-section flag; no text model sets it.
	FlagVisionBicubic Flags = 1 << 28
)

// Pooling is the embedding readout the flags describe, or PoolNone for a model
// that is not an embedding model.
type Pooling uint8

const (
	PoolNone Pooling = iota
	PoolMean
	PoolCLS
	PoolLast
)

func (p Pooling) String() string {
	switch p {
	case PoolMean:
		return "mean"
	case PoolCLS:
		return "cls"
	case PoolLast:
		return "last"
	}
	return "none"
}

// Pooling decodes the pooling bits. More than one is refused by the reader.
func (f Flags) Pooling() Pooling {
	switch {
	case f.Has(FlagPoolMean):
		return PoolMean
	case f.Has(FlagPoolCLS):
		return PoolCLS
	case f.Has(FlagPoolLast):
		return PoolLast
	}
	return PoolNone
}

func (f Flags) Has(b Flags) bool { return f&b != 0 }

// SSMConfig is the recurrent block's geometry.
//
// The names are the container's, not the source's "ssm": what this drives is
// a gated delta rule, and the fields say what each number does.
type SSMConfig struct {
	ConvKernel uint32 // causal convolution width, in positions
	Groups     uint32 // key/query head groups
	Inner      uint32 // the convolved channel count: q + k + v
	StateSize  uint32 // the recurrent state's width per head
	NHeadV     uint32 // value heads, which is also how many decay rates there are
}

// Vision is the tower's description. Present only in a tower's source.
type Vision struct {
	NLayer    uint32
	NEmbd     uint32
	NHead     uint32
	NFFN      uint32
	ImageSize uint32
	PatchSize uint32
	ProjDim   uint32
	Scale     uint32 // pixel-shuffle factor: Scale*Scale patches become one token
	Eps       float32
	Projector Projector
	Mean, Std [3]float32
	Flags     Flags // FlagGELU applies here too
	// MinTiles and MaxTiles bound a tiling preprocessor's crop count: InternVL
	// cuts an image into between MinTiles and MaxTiles ImageSize squares on
	// the grid closest to its aspect ratio, plus a thumbnail. Zero for a tower
	// that takes one square.
	MinTiles, MaxTiles uint32

	// MinPixels and MaxPixels bound a picture a tower reads at its own size
	// when the file states the bounds (Phi-4-reasoning-vision:
	// clip.vision.image_min_pixels and image_max_pixels). Zero otherwise. An
	// optional tail after the windows', written only when set.
	MinPixels, MaxPixels uint32

	// WinPattern and WinSize are Qwen2.5-VL's window attention: every block
	// attends inside windows of WinSize x WinSize pixels except each
	// WinPattern'th, which attends to the whole image (a GGUF's clip.vision.n_wa_pattern;
	// transformers' fullatt_block_indexes are its multiples, less one). Zero
	// for a tower whose every block sees every patch. An optional tail of the
	// record, written only when set, so every other tower's section is the
	// bytes it was.
	WinPattern, WinSize uint32

	// TileSize and Tolerance are LFM2-VL's tiling (Lfm2VlImageProcessor's
	// tile_size and max_pixels_tolerance): a picture whose rounded size holds
	// more than Tolerance times MaxPixels is cut into TileSize squares. Zero
	// for every other tower; an optional tail after the pixel bounds, written
	// only when set.
	TileSize  uint32
	Tolerance float32

	// Audio is the container's audio tower, nil for none: its blocks follow
	// the vision blocks in the tower's page array (see Audio). An optional
	// tail of the record; a stated tower after it with no audio writes it
	// as zeros, which reads back as none.
	Audio *Audio

	// Motion is the container's motion denoiser, nil for none: its blocks
	// follow the audio blocks in the tower's page array (see Motion).
	Motion *Motion

	// Tower is the tower as the converter states it (Tower), nil for a
	// container converted before towers were stated, which must be
	// converted again. The last optional tail of the record.
	Tower *Tower
}

// Projector is how tower embeddings become language-model tokens.
type Projector uint16

const (
	ProjNone     Projector = 0
	ProjIdefics3 Projector = 1
	// ProjMLP is llava's: one linear, a GELU, one linear, and no pixel
	// shuffle. idefics3 groups Scale x Scale patches and runs one matrix;
	// this runs two over each patch on its own.
	ProjMLP Projector = 2
	// ProjQwen2VL is the "qwen2vl_merger": the pixel shuffle and the
	// two-matrix MLP. Scale x Scale neighbouring patches are concatenated into
	// one row of NEmbd*Scale^2, then linear, GELU, linear.
	//
	// The reference's processor orders the patches so each 2x2 group lands
	// in consecutive rows; this keeps raster order and groups spatially at the
	// merger. Attention is permutation-equivariant and the rotary takes each
	// patch's own (row, column), so the embeddings are the same with no
	// permutation kernels. The group's internal order must still match:
	// row-major, dy outer and dx inner, as Qwen2VLImageProcessor's transpose
	// (grid_h/2, grid_w/2, dy, dx) spells out.
	ProjQwen2VL Projector = 3
	// ProjGemma3 is Gemma 3's: the SigLIP grid average-pooled Scale x Scale
	// (64x64 patches to 16x16 tokens), an RMSNorm, and one matrix with no
	// bias. Pooling AVERAGES a group where the shuffles above CONCATENATE it,
	// so its matrix reads NEmbd and not NEmbd*Scale^2.
	ProjGemma3 Projector = 4
	// ProjInternVL is InternVL's: the shuffle (the same spatial grouping as
	// qwen2vl_merger, dy outer and dx inner), a LayerNorm with a bias over the
	// grouped row, then linear, GELU, linear.
	ProjInternVL Projector = 5
	// ProjQwen25VL is the "qwen2.5vl_merger": Qwen2-VL's merger behind a
	// different tower -- RMSNorm for LayerNorm, a gated SiLU MLP with biases,
	// and window attention (Vision.WinPattern) -- with the merger's norm an
	// RMSNorm too. The tower runs its patches in window order, each 2x2 merge
	// group in four consecutive rows (transformers' window_index), so the merge
	// groups CONSECUTIVE rows where qwen2vl_merger groups spatial ones, and the
	// merged rows are put back into raster order at the end.
	ProjQwen25VL Projector = 6
	// ProjResampler is MiniCPM-V's (a GGUF's projector type "resampler"): a fixed set of
	// learned queries cross-attends over the tower's patches, keys carrying a
	// 2-D sin/cos position, so every image or slice becomes the same number of
	// tokens whatever its grid. The tower's own positions are a learned table
	// of PosBuckets x PosBuckets rows indexed by bucketing each patch's
	// fractional (row, column), so a grid of any shape reads it. 32 and not 4:
	// three families were added at once and a projector code is the
	// container's, forever.
	ProjResampler Projector = 32
	// ProjJanus is Janus-Pro's aligner: llava's linear, GELU, linear, with no
	// pixel shuffle -- the same graph as ProjMLP under its own code, because
	// the file names its second matrix mm.1 where llava's is mm.2, its
	// picture is letterboxed rather than squashed, and its markers differ.
	ProjJanus Projector = 33
)

func (p Projector) String() string {
	switch p {
	case ProjIdefics3:
		return "idefics3"
	case ProjMLP:
		return "mlp"
	case ProjQwen2VL:
		return "qwen2vl_merger"
	case ProjGemma3:
		return "gemma3"
	case ProjInternVL:
		return "internvl"
	case ProjQwen25VL:
		return "qwen2.5vl_merger"
	case ProjResampler:
		return "resampler"
	case ProjJanus:
		return "janus_pro"
	}
	if n, ok := visionFamProjName(p); ok {
		return n
	}
	if n, ok := visionProjName(p); ok {
		return n
	}
	return "projector(" + itoa(uint64(p)) + ")"
}

// GLU is the bounded gated unit an FFN's activation is, as the container
// states it, in numbers: act(gate) * up, where the gate is clamped above at
// GateMax and up to [UpMin, UpMax] (where Clamp), up then shifted by UpShift;
// the gate's linear factor, and then up, are each bounded b*tanh(x/b) by
// GateTanh and UpTanh (where set); and the activation is the gate's linear
// factor over 1 + exp(-SigScale * gate), SigScale zero being one. The zero
// value is SwiGLU. The numbers are the flags' and fields' definitions:
// FlagSwiGLUOAI is swiglu-oai's limit 7, alpha 1.702 and up + 1;
// Flag2SwiGLUClamp a swiglu_limit of 10; SituBeta and SituLinearBeta situ's
// two bounds.
type GLU struct {
	Clamp                          bool
	GateMax, UpMin, UpMax, UpShift float32
	SigScale                       float32
	GateTanh, UpTanh               float32
}

// Bounded reports whether g is other than SwiGLU.
func (g GLU) Bounded() bool { return g != GLU{} }

// GLU is the gated unit c's activation states.
func (c *Config) GLU() GLU {
	switch {
	case c.Flags.Has(FlagSwiGLUOAI):
		return GLU{Clamp: true, GateMax: 7, UpMin: -7, UpMax: 7, UpShift: 1, SigScale: 1.702}
	case c.Flags2.Has(Flag2SwiGLUClamp):
		return GLU{Clamp: true, GateMax: 10, UpMin: -10, UpMax: 10}
	case c.SituBeta != 0:
		return GLU{GateTanh: c.SituBeta, UpTanh: c.SituLinearBeta}
	}
	return GLU{}
}

// StatementRevision is the revision of what this converter states: a
// container written at an older one is upgraded (jitllm upgrade) where the
// later statements matter to it. Revision 4 states a marker head's block
// activations after the trunk's, revision 5 a period whose global layer is
// its first, revision 6 a marker head's blocks' graphs (HeadGraphsRevision).
const StatementRevision = HeadGraphsRevision

// SourceRevision is the latest revision that states what only a source's
// architecture says: an upgrade cannot state it from the container.
const SourceRevision = 5

// HeadGraphsRevision is the first revision whose stated graphs include a
// marker head's blocks (Config.HeadBlocks); one written before it states
// the other blocks' alone.
const HeadGraphsRevision = 6

// ActQuant is a model's activation quantization.
type ActQuant uint8

const (
	// ActQuantNone leaves a projection's input as it is.
	ActQuantNone ActQuant = iota
	// ActQuantRowInt8 quantizes a projection's input to int8 per row by its
	// absolute maximum (BitNet b1.58's BitLinear): the product is over the
	// row's codes, scaled by the row's scale.
	ActQuantRowInt8
)

// Sliding reports that layer li attends over a sliding window: its own
// (Windows), or all but the last of each SWAPeriod layers, or with
// Flag2SWAGlobalFirst all but the first.
func (c *Config) Sliding(li int) bool { return c.WindowAt(li) != 0 }

// WindowAt is the window layer li attends over, zero for every position.
func (c *Config) WindowAt(li int) uint32 {
	if len(c.Windows) != 0 {
		if li >= 0 && li < len(c.Windows) {
			return c.Windows[li]
		}
		return 0
	}
	if c.slidesByPeriod(li) {
		return c.SWAWindow
	}
	return 0
}

func (c *Config) slidesByPeriod(li int) bool {
	w, p := c.SWAWindow, int(c.SWAPeriod)
	if c.Flags2.Has(Flag2SWAGlobalFirst) {
		return w > 0 && p > 1 && li%p != 0
	}
	return w > 0 && p > 0 && li%p < p-1
}

// RopePair is one pair of a rotary table: the position axis that turns it and
// the frequency index it turns at (Base^(-2*Freq/NRot)).
type RopePair struct{ Axis, Freq int }

// RopePairs is the text rotary's table as the container states it
// (RopeTable), none for a rotary of one position. A container with rotary
// sections that states no table was written before the converter stated
// it: refused, for the upgrade that states it (convert.StateStored).
func (c *Config) RopePairs() ([]RopePair, error) {
	if c.RopeSections == [4]uint32{} || len(c.RopeTable) != 0 {
		return c.RopeTable, nil
	}
	return nil, &UpgradeError{What: "its rotary table"}
}

// PictureRope is how a picture's grid rows place themselves on the text
// rotary's axes (graph's rotary marks): row j of the grid, raster order,
// turns on axis a at Axes[a].Base, plus the row's own position where
// Axes[a].Pos, plus Mul times j/Div modulo Mod (a Mod of PicZero is none).
// The text after the picture resumes at its start plus its grid's longer
// side where Side, after its rows otherwise; the row after a prompt at one
// past the highest position it holds.
type PictureRope struct {
	Axes [4]PictureAxis
	Side bool
}

// PictureAxis is one axis of a PictureRope.
type PictureAxis struct {
	Base, Mul, Div, Mod PicTerm
	Pos                 bool
}

// PicTerm is a number a picture's layout reads off its grid.
type PicTerm uint8

const (
	PicZero PicTerm = iota
	PicOne
	// PicStart is the rotary position the picture's span starts at.
	PicStart
	// PicOrdinal is how many pictures the sequence holds before it.
	PicOrdinal
	// PicStride is the positions a video's frames step apart.
	PicStride
	// PicCols is a grid row's cells, its extra columns included; PicRows a
	// frame's grid rows; PicCells a frame's cells.
	PicCols
	PicRows
	PicCells
)

func (c *Config) ropeTableValid() error {
	if len(c.RopeTable) > int(c.NRot) {
		return fmt.Errorf("jlm: a rotary table of %d entries over a rotary of %d", len(c.RopeTable), c.NRot)
	}
	for i, p := range c.RopeTable {
		if p.Axis < 0 || p.Axis > 3 || p.Freq < 0 || p.Freq >= int(c.NRot)/2 {
			return fmt.Errorf("jlm: rotary table entry %d turns by axis %d at frequency %d of %d", i, p.Axis, p.Freq, c.NRot/2)
		}
	}
	for a, x := range c.PictureRope.Axes {
		for _, t := range [...]PicTerm{x.Base, x.Mul, x.Div, x.Mod} {
			if t > PicCells {
				return fmt.Errorf("jlm: a picture's rotary axis %d reads term %d, which this format does not define", a, t)
			}
		}
	}
	return nil
}
