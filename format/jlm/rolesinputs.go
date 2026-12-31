package jlm

// Statement roles numbered from the top of the code space down, while others
// count up from below: a role number is the container's forever, and the two
// sets cannot meet by accident.
const (
	// RolePatchMerger is a learned patch merger: one matrix, NEmbd*Scale^2 ->
	// NEmbd, no bias, over the Scale x Scale patches the shuffle groups. The
	// source reads them channel-major (torch's unfold); the converter permutes
	// its columns into the shuffle's order, patch-major, dy outer and dx inner.
	RolePatchMerger Role = 65535
	// RoleImgBreak is the [IMG_BREAK] token's embedding, one text-width row
	// the head writes after every merged grid row but the last. A GGUF's
	// mmproj carries a copy of the text model's row, unquantized, which
	// is the row the reference looks up.
	RoleImgBreak Role = 65534
	// RoleProj3 is a projector's third matrix, after RoleProj and
	// RoleProj2: a projector after an adapter's two matrices.
	RoleProj3 Role = 65533
	// A sandwich-normed block over an input's rows: the norms after the attention and
	// after the MLP, and the per-head q and k norms, one HeadDim vector each.
	// RoleClamp is a block's clipped linears' bounds, 28 floats: for q, k,
	// v, the attention output, the MLP's gate, up and down in that order,
	// the input's minimum and maximum and the output's. A bound the file
	// does not state is infinite.
	RoleClamp Role = 65528
	// RoleStdBias and RoleStdScale standardise the pooled rows,
	// (x - bias) * scale.
	RoleStdBias  Role = 65527
	RoleStdScale Role = 65526

	// Convolutional blocks over a grid of their own (Geom.Rows). Each convolution's
	// weight is tap-major: a full or pointwise one a matrix whose k is (ky,
	// kx, c), a depthwise filter K*K rows of channels. Every norm is an
	// RMSNorm over a position's channels; a block's layer scale is folded
	// into the norm or matrix it follows.
	RoleConvStem     Role = 65525 // the stem's 3x3 stride-2 convolution
	RoleConvStemBias Role = 65524
	RoleConvStemNorm Role = 65523
	// An edge residual: a full convolution, a norm and GELU, a pointwise
	// one, a norm.
	RoleEdgeExp   Role = 65522
	RoleEdgeNorm1 Role = 65521
	RoleEdgePwl   Role = 65520
	RoleEdgeNorm2 Role = 65519
	// A universal inverted residual: an optional depthwise start and its
	// norm, a pointwise expansion, a norm and GELU, an optional depthwise
	// middle with its norm and GELU, a pointwise projection and its norm.
	RoleInvDwStart     Role = 65518
	RoleInvDwStartNorm Role = 65517
	RoleInvPwExp       Role = 65516
	RoleInvPwExpNorm   Role = 65515
	RoleInvDwMid       Role = 65514
	RoleInvDwMidNorm   Role = 65513
	RoleInvPwProj      Role = 65512
	RoleInvPwProjNorm  Role = 65511
	// Multi-query attention's key and value downsample, a depthwise filter
	// and a norm each; its projections are RoleAttnQ/K/V/Out and its block
	// norm RoleAttnNorm.
	RoleKeyDown       Role = 65510
	RoleKeyDownNorm   Role = 65509
	RoleValueDown     Role = 65508
	RoleValueDownNorm Role = 65507
	// RoleStagePlace is a block's place, {stage, index in the stage}: the
	// first block of a stage downsamples, and the fusion adapter reads the
	// last blocks of the last two stages.
	RoleStagePlace Role = 65506
	// The fusion adapter's FFN and its closing norm. The embedder's norm
	// before its matrix is RoleProjNorm, then RoleProj.
	RoleFusionExp      Role = 65505
	RoleFusionExpNorm  Role = 65504
	RoleFusionProj     Role = 65503
	RoleFusionProjNorm Role = 65502
	RoleFusionNorm     Role = 65501
	// RoleMarkerEmbd is the text embedding of an input's marker tokens (an
	// end-of-image marker and the image placeholder), [128][text width]:
	// the embedder's own table through its norm, its matrix and its
	// unweighted norm, which transformers puts in place of the text table's
	// rows for every id from RoleMarkerOffset on. The converter computes it
	// once; the reader takes those ids' rows from it, unscaled.
	RoleMarkerEmbd   Role = 65499
	RoleMarkerOffset Role = 65498
	// RoleTileMarks is a tiled picture's marker rows, [rows][text width]:
	// the text table's rows of the tokens that stand before each tile and
	// before its thumbnail (a marker gather), copied at conversion.
	RoleTileMarks Role = 65495
	// RoleResamplerPosAxes is the resampler's key positions as two tables of the
	// same length, [2*length][D]: row x of the first the column's sin and
	// cos over the first half, row y of the second the row's over the
	// second (two axis gathers added), written at conversion (resampler.py's
	// get_2d_sincos_pos_embed, for any grid a picture's piece reaches).
	RoleResamplerPosAxes Role = 65494
	// RolePatchEmbd2 is a two-frame patch embedding's second plane, in
	// RolePatchEmbd's layout, which holds the planes' sum: a video's pair of
	// frames x0, x1 runs as x0*(W0+W1) + (x1-x0)*W1 (Video.Entry).
	RolePatchEmbd2 Role = 65493
)

func visionFamRoleName(r Role) (string, bool) {
	switch r {
	case RolePatchMerger:
		return "mm.patch_merger", true
	case RoleImgBreak:
		return "v.token_embd.img_break", true
	case RoleTileMarks:
		return "v.token_embd.tile_marks", true
	case RoleResamplerPosAxes:
		return "resampler.pos_axes", true
	case RolePatchEmbd2:
		return "v.patch_embd.weight.1", true
	case RoleProj3:
		return "mm.model.fc", true
	case RoleClamp:
		return "v.clamp", true
	case RoleStdBias:
		return "v.std_bias", true
	case RoleStdScale:
		return "v.std_scale", true
	case RoleConvStem:
		return "v.conv_stem.conv", true
	case RoleConvStemBias:
		return "v.conv_stem.conv.bias", true
	case RoleConvStemNorm:
		return "v.conv_stem.bn", true
	case RoleEdgeExp:
		return "v.conv_exp", true
	case RoleEdgeNorm1:
		return "v.bn1", true
	case RoleEdgePwl:
		return "v.conv_pwl", true
	case RoleEdgeNorm2:
		return "v.bn2", true
	case RoleInvDwStart:
		return "v.dw_start.conv", true
	case RoleInvDwStartNorm:
		return "v.dw_start.bn", true
	case RoleInvPwExp:
		return "v.pw_exp.conv", true
	case RoleInvPwExpNorm:
		return "v.pw_exp.bn", true
	case RoleInvDwMid:
		return "v.dw_mid.conv", true
	case RoleInvDwMidNorm:
		return "v.dw_mid.bn", true
	case RoleInvPwProj:
		return "v.pw_proj.conv", true
	case RoleInvPwProjNorm:
		return "v.pw_proj.bn", true
	case RoleKeyDown:
		return "v.attn.key.down_conv", true
	case RoleKeyDownNorm:
		return "v.attn.key.norm", true
	case RoleValueDown:
		return "v.attn.value.down_conv", true
	case RoleValueDownNorm:
		return "v.attn.value.norm", true
	case RoleStagePlace:
		return "v.mn_geom", true
	case RoleFusionExp:
		return "v.msfa.ffn.pw_exp.conv", true
	case RoleFusionExpNorm:
		return "v.msfa.ffn.pw_exp.bn", true
	case RoleFusionProj:
		return "v.msfa.ffn.pw_proj.conv", true
	case RoleFusionProjNorm:
		return "v.msfa.ffn.pw_proj.bn", true
	case RoleFusionNorm:
		return "v.msfa.norm", true
	case RoleMarkerEmbd:
		return "mm.hard_embd", true
	case RoleMarkerOffset:
		return "mm.hard_offset", true
	}
	return "", false
}

// visionFamRole reports whether r is one of the roles above, every one a
// input tensor (Role.Vision).
func visionFamRole(r Role) bool {
	_, ok := visionFamRoleName(r)
	return ok
}

// visionFamExpanded is Role.Expanded for the roles above: the vectors a
// reader copies out at load.
func visionFamExpanded(r Role) bool {
	switch r {
	case RoleImgBreak, RoleClamp, RoleStdBias, RoleStdScale,
		RoleConvStemBias, RoleConvStemNorm, RoleEdgeNorm1, RoleEdgeNorm2, RoleInvDwStart, RoleInvDwStartNorm,
		RoleInvPwExpNorm, RoleInvDwMid, RoleInvDwMidNorm, RoleInvPwProjNorm, RoleKeyDown,
		RoleKeyDownNorm, RoleValueDown, RoleValueDownNorm, RoleStagePlace, RoleFusionExpNorm,
		RoleFusionProjNorm, RoleFusionNorm, RoleMarkerEmbd, RoleMarkerOffset:
		return true
	}
	return false
}
