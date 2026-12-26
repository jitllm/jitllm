package jlm

// Statement roles numbered from the top of the code space down, while others
// count up from below: a role number is the container's forever, and the two
// sets cannot meet by accident.
const (
	// RoleVMerge is a learned patch merger: one matrix, NEmbd*Scale^2 ->
	// NEmbd, no bias, over the Scale x Scale patches the shuffle groups. The
	// source reads them channel-major (torch's unfold); the converter permutes
	// its columns into the shuffle's order, patch-major, dy outer and dx inner.
	RoleVMerge Role = 65535
	// RoleVImgBreak is the [IMG_BREAK] token's embedding, one text-width row
	// the head writes after every merged grid row but the last. A GGUF's
	// mmproj carries a copy of the text model's row, unquantized, which
	// is the row the reference looks up.
	RoleVImgBreak Role = 65534
	// RoleVProj3 is a projector's third matrix, after RoleVProj and
	// RoleVProj2: a projector after an adapter's two matrices.
	RoleVProj3 Role = 65533
	// A sandwich-normed tower block: the norms after the attention and
	// after the MLP, and the per-head q and k norms, one HeadDim vector each.
	RoleVPostAttnNorm Role = 65532
	RoleVPostFFNNorm  Role = 65531
	RoleVAttnQNorm    Role = 65530
	RoleVAttnKNorm    Role = 65529
	// RoleVClamp is a block's clipped linears' bounds, 28 floats: for q, k,
	// v, the attention output, the MLP's gate, up and down in that order,
	// the input's minimum and maximum and the output's. A bound the file
	// does not state is infinite.
	RoleVClamp Role = 65528
	// RoleVStdBias and RoleVStdScale standardise the pooled rows,
	// (x - bias) * scale.
	RoleVStdBias  Role = 65527
	RoleVStdScale Role = 65526

	// A convolutional tower's blocks (Statement.Chain). Each convolution's
	// weight is tap-major: a full or pointwise one a matrix whose k is (ky,
	// kx, c), a depthwise filter K*K rows of channels. Every norm is an
	// RMSNorm over a position's channels; a block's layer scale is folded
	// into the norm or matrix it follows.
	RoleVConvStem     Role = 65525 // the stem's 3x3 stride-2 convolution
	RoleVConvStemBias Role = 65524
	RoleVConvStemNorm Role = 65523
	// An edge residual: a full convolution, a norm and GELU, a pointwise
	// one, a norm.
	RoleVEdgeExp   Role = 65522
	RoleVEdgeNorm1 Role = 65521
	RoleVEdgePwl   Role = 65520
	RoleVEdgeNorm2 Role = 65519
	// A universal inverted residual: an optional depthwise start and its
	// norm, a pointwise expansion, a norm and GELU, an optional depthwise
	// middle with its norm and GELU, a pointwise projection and its norm.
	RoleVInvDwStart     Role = 65518
	RoleVInvDwStartNorm Role = 65517
	RoleVInvPwExp       Role = 65516
	RoleVInvPwExpNorm   Role = 65515
	RoleVInvDwMid       Role = 65514
	RoleVInvDwMidNorm   Role = 65513
	RoleVInvPwProj      Role = 65512
	RoleVInvPwProjNorm  Role = 65511
	// Multi-query attention's key and value downsample, a depthwise filter
	// and a norm each; its projections are RoleVAttnQ/K/V/Out and its block
	// norm RoleVAttnNorm.
	RoleVKDown     Role = 65510
	RoleVKDownNorm Role = 65509
	RoleVVDown     Role = 65508
	RoleVVDownNorm Role = 65507
	// RoleVStagePlace is a block's place, {stage, index in the stage}: the
	// first block of a stage downsamples, and the fusion adapter reads the
	// last blocks of the last two stages.
	RoleVStagePlace Role = 65506
	// The fusion adapter's FFN and its closing norm. The embedder's norm
	// before its matrix is RoleVProjNorm, then RoleVProj.
	RoleVFusionExp      Role = 65505
	RoleVFusionExpNorm  Role = 65504
	RoleVFusionProj     Role = 65503
	RoleVFusionProjNorm Role = 65502
	RoleVFusionNorm     Role = 65501
	// RoleVMarkerEmbd is the text embedding of a tower's marker tokens (an
	// end-of-image marker and the image placeholder), [128][text width]:
	// the embedder's own table through its norm, its matrix and its
	// unweighted norm, which transformers puts in place of the text table's
	// rows for every id from RoleVMarkerOffset on. The converter computes it
	// once; the reader takes those ids' rows from it, unscaled.
	RoleVMarkerEmbd   Role = 65499
	RoleVMarkerOffset Role = 65498
	// RoleVTileMarks is a tiled picture's marker rows, [rows][text width]:
	// the text table's rows of the tokens that stand before each tile and
	// before its thumbnail (a marker gather), copied at conversion.
	RoleVTileMarks Role = 65495
	// RoleVRsPosAxes is the resampler's key positions as two tables of the
	// same length, [2*length][D]: row x of the first the column's sin and
	// cos over the first half, row y of the second the row's over the
	// second (two axis gathers added), written at conversion (resampler.py's
	// get_2d_sincos_pos_embed, for any grid a picture's piece reaches).
	RoleVRsPosAxes Role = 65494
	// RoleVPatchEmbd2 is a two-frame patch embedding's second plane, in
	// RoleVPatchEmbd's layout, which holds the planes' sum: a video's pair of
	// frames x0, x1 runs as x0*(W0+W1) + (x1-x0)*W1 (Video.Entry).
	RoleVPatchEmbd2 Role = 65493
)

func visionFamRoleName(r Role) (string, bool) {
	switch r {
	case RoleVMerge:
		return "mm.patch_merger", true
	case RoleVImgBreak:
		return "v.token_embd.img_break", true
	case RoleVTileMarks:
		return "v.token_embd.tile_marks", true
	case RoleVRsPosAxes:
		return "resampler.pos_axes", true
	case RoleVPatchEmbd2:
		return "v.patch_embd.weight.1", true
	case RoleVProj3:
		return "mm.model.fc", true
	case RoleVPostAttnNorm:
		return "v.attn_post_norm", true
	case RoleVPostFFNNorm:
		return "v.ffn_post_norm", true
	case RoleVAttnQNorm:
		return "v.attn_q_norm", true
	case RoleVAttnKNorm:
		return "v.attn_k_norm", true
	case RoleVClamp:
		return "v.clamp", true
	case RoleVStdBias:
		return "v.std_bias", true
	case RoleVStdScale:
		return "v.std_scale", true
	case RoleVConvStem:
		return "v.conv_stem.conv", true
	case RoleVConvStemBias:
		return "v.conv_stem.conv.bias", true
	case RoleVConvStemNorm:
		return "v.conv_stem.bn", true
	case RoleVEdgeExp:
		return "v.conv_exp", true
	case RoleVEdgeNorm1:
		return "v.bn1", true
	case RoleVEdgePwl:
		return "v.conv_pwl", true
	case RoleVEdgeNorm2:
		return "v.bn2", true
	case RoleVInvDwStart:
		return "v.dw_start.conv", true
	case RoleVInvDwStartNorm:
		return "v.dw_start.bn", true
	case RoleVInvPwExp:
		return "v.pw_exp.conv", true
	case RoleVInvPwExpNorm:
		return "v.pw_exp.bn", true
	case RoleVInvDwMid:
		return "v.dw_mid.conv", true
	case RoleVInvDwMidNorm:
		return "v.dw_mid.bn", true
	case RoleVInvPwProj:
		return "v.pw_proj.conv", true
	case RoleVInvPwProjNorm:
		return "v.pw_proj.bn", true
	case RoleVKDown:
		return "v.attn.key.down_conv", true
	case RoleVKDownNorm:
		return "v.attn.key.norm", true
	case RoleVVDown:
		return "v.attn.value.down_conv", true
	case RoleVVDownNorm:
		return "v.attn.value.norm", true
	case RoleVStagePlace:
		return "v.mn_geom", true
	case RoleVFusionExp:
		return "v.msfa.ffn.pw_exp.conv", true
	case RoleVFusionExpNorm:
		return "v.msfa.ffn.pw_exp.bn", true
	case RoleVFusionProj:
		return "v.msfa.ffn.pw_proj.conv", true
	case RoleVFusionProjNorm:
		return "v.msfa.ffn.pw_proj.bn", true
	case RoleVFusionNorm:
		return "v.msfa.norm", true
	case RoleVMarkerEmbd:
		return "mm.hard_embd", true
	case RoleVMarkerOffset:
		return "mm.hard_offset", true
	}
	return "", false
}

// visionFamRole reports whether r is one of the roles above, every one a
// tower tensor (Role.Vision).
func visionFamRole(r Role) bool {
	_, ok := visionFamRoleName(r)
	return ok
}

// visionFamExpanded is Role.Expanded for the roles above: the vectors a
// reader copies out at load.
func visionFamExpanded(r Role) bool {
	switch r {
	case RoleVImgBreak, RoleVPostAttnNorm, RoleVPostFFNNorm, RoleVAttnQNorm, RoleVAttnKNorm,
		RoleVClamp, RoleVStdBias, RoleVStdScale,
		RoleVConvStemBias, RoleVConvStemNorm, RoleVEdgeNorm1, RoleVEdgeNorm2, RoleVInvDwStart, RoleVInvDwStartNorm,
		RoleVInvPwExpNorm, RoleVInvDwMid, RoleVInvDwMidNorm, RoleVInvPwProjNorm, RoleVKDown,
		RoleVKDownNorm, RoleVVDown, RoleVVDownNorm, RoleVStagePlace, RoleVFusionExpNorm,
		RoleVFusionProjNorm, RoleVFusionNorm, RoleVMarkerEmbd, RoleVMarkerOffset:
		return true
	}
	return false
}
