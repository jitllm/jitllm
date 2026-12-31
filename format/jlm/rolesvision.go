package jlm

// The merger group's roles. A deepstack merger is DenseBlock with Index the
// block over an input's rows it taps: the block page would be the right home for it, but at
// a static page size it would set every vision page's size (a 2x2 merger can
// be three times a block over an input's rows), so it lives with the main merger.
const (
	RoleDownsampleNorm     Role = 700 // [4*NEmbd], over the shuffled row
	RoleDownsampleNormBias Role = 701
	RoleDownsampleUp       Role = 702 // [k=4*NEmbd, rows=4*NEmbd]
	RoleDownsampleUpBias   Role = 703
	RoleDownsampleDown     Role = 704 // [k=4*NEmbd, rows=ProjDim]
	RoleDownsampleDownBias Role = 705

	// A merging convolution's input. RolePatchEmbdNorm is the RMSNorm after the
	// patch embedding (v.norm_embd); RoleMergeConv the 2x2 merging convolution as a
	// matrix [k=Scale^2*NEmbd over (dy, dx, channel), rows=ProjDim];
	// RoleProjGate/Up/Down the projector's gated MLP, ProjDim to its
	// context width and back.
	RolePatchEmbdNorm Role = 706
	RoleMergeConv     Role = 707
	RoleMergeConvBias Role = 708
	RoleProjGate      Role = 709
	RoleProjGateBias  Role = 710
	RoleProjUp        Role = 711
	RoleProjUpBias    Role = 712
	RoleProjDown      Role = 713
	RoleProjDownBias  Role = 714

	// A projector LayerNorm over each patch's NEmbd before the shuffle
	// (RoleProjNorm is over the shuffled row).
	RoleProjInNorm     Role = 715
	RoleProjInNormBias Role = 716

	// A merger's own rows: the newline after each merged row (the 1x1
	// convolution's width), and the begin and end rows around the picture
	// (the text model's width).
	RoleImgNewline Role = 717
	RoleImgBegin   Role = 718
	RoleImgEnd     Role = 719
)

func visionRoleName(r Role) (string, bool) {
	switch r {
	case RoleDownsampleNorm:
		return "v_ds_norm", true
	case RoleDownsampleNormBias:
		return "v_ds_norm.bias", true
	case RoleDownsampleUp:
		return "v_ds_fc1", true
	case RoleDownsampleUpBias:
		return "v_ds_fc1.bias", true
	case RoleDownsampleDown:
		return "v_ds_fc2", true
	case RoleDownsampleDownBias:
		return "v_ds_fc2.bias", true
	case RolePatchEmbdNorm:
		return "v_embd_norm", true
	case RoleMergeConv:
		return "v_merge_conv", true
	case RoleMergeConvBias:
		return "v_merge_conv.bias", true
	case RoleProjGate:
		return "v_proj_gate", true
	case RoleProjGateBias:
		return "v_proj_gate.bias", true
	case RoleProjUp:
		return "v_proj_up", true
	case RoleProjUpBias:
		return "v_proj_up.bias", true
	case RoleProjDown:
		return "v_proj_down", true
	case RoleProjDownBias:
		return "v_proj_down.bias", true
	case RoleProjInNorm:
		return "v_proj_in_norm", true
	case RoleProjInNormBias:
		return "v_proj_in_norm.bias", true
	case RoleImgNewline:
		return "v_img_newline", true
	case RoleImgBegin:
		return "v_img_begin", true
	case RoleImgEnd:
		return "v_img_end", true
	}
	return "", false
}

// visionFamilyExpanded is Role.Expanded for the group's roles: the vectors a
// reader copies out at load.
func visionFamilyExpanded(r Role) bool {
	switch r {
	case RoleDownsampleNorm, RoleDownsampleNormBias, RoleDownsampleUpBias, RoleDownsampleDownBias,
		RolePatchEmbdNorm, RoleMergeConvBias, RoleProjGateBias, RoleProjUpBias, RoleProjDownBias,
		RoleProjInNorm, RoleProjInNormBias, RoleImgNewline, RoleImgBegin, RoleImgEnd:
		return true
	}
	return false
}
