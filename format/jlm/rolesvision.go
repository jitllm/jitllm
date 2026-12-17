package jlm

// The merger group's roles. A deepstack merger is DenseBlock with Index the
// segment block it taps: the block page would be the right home for it, but at
// a static page size it would set every vision page's size (a 2x2 merger can
// be three times a segment block), so it lives with the main merger.
const (
	RoleVDsNorm     Role = 700 // [4*NEmbd], over the shuffled row
	RoleVDsNormBias Role = 701
	RoleVDsFC1      Role = 702 // [k=4*NEmbd, rows=4*NEmbd]
	RoleVDsFC1Bias  Role = 703
	RoleVDsFC2      Role = 704 // [k=4*NEmbd, rows=ProjDim]
	RoleVDsFC2Bias  Role = 705

	// A merging convolution's segment. RoleVEmbdNorm is the RMSNorm after the
	// patch embedding (v.norm_embd); RoleVMergeConv the 2x2 merging convolution as a
	// matrix [k=Scale^2*NEmbd over (dy, dx, channel), rows=ProjDim];
	// RoleVProjGate/Up/Down the projector's gated MLP, ProjDim to its
	// context width and back.
	RoleVEmbdNorm      Role = 706
	RoleVMergeConv     Role = 707
	RoleVMergeConvBias Role = 708
	RoleVProjGate      Role = 709
	RoleVProjGateBias  Role = 710
	RoleVProjUp        Role = 711
	RoleVProjUpBias    Role = 712
	RoleVProjDown      Role = 713
	RoleVProjDownBias  Role = 714

	// A projector LayerNorm over each patch's NEmbd before the shuffle
	// (RoleVProjNorm is over the shuffled row).
	RoleVProjInNorm     Role = 715
	RoleVProjInNormBias Role = 716

	// A merger's own rows: the newline after each merged row (the 1x1
	// convolution's width), and the begin and end rows around the picture
	// (the text model's width).
	RoleVImgNewline Role = 717
	RoleVImgBegin   Role = 718
	RoleVImgEnd     Role = 719
)

func visionRoleName(r Role) (string, bool) {
	switch r {
	case RoleVDsNorm:
		return "v_ds_norm", true
	case RoleVDsNormBias:
		return "v_ds_norm.bias", true
	case RoleVDsFC1:
		return "v_ds_fc1", true
	case RoleVDsFC1Bias:
		return "v_ds_fc1.bias", true
	case RoleVDsFC2:
		return "v_ds_fc2", true
	case RoleVDsFC2Bias:
		return "v_ds_fc2.bias", true
	case RoleVEmbdNorm:
		return "v_embd_norm", true
	case RoleVMergeConv:
		return "v_merge_conv", true
	case RoleVMergeConvBias:
		return "v_merge_conv.bias", true
	case RoleVProjGate:
		return "v_proj_gate", true
	case RoleVProjGateBias:
		return "v_proj_gate.bias", true
	case RoleVProjUp:
		return "v_proj_up", true
	case RoleVProjUpBias:
		return "v_proj_up.bias", true
	case RoleVProjDown:
		return "v_proj_down", true
	case RoleVProjDownBias:
		return "v_proj_down.bias", true
	case RoleVProjInNorm:
		return "v_proj_in_norm", true
	case RoleVProjInNormBias:
		return "v_proj_in_norm.bias", true
	case RoleVImgNewline:
		return "v_img_newline", true
	case RoleVImgBegin:
		return "v_img_begin", true
	case RoleVImgEnd:
		return "v_img_end", true
	}
	return "", false
}

// visionFamilyRole is Role.Vision for the group's roles: every one is a
// segment's.
func visionFamilyRole(r Role) bool { return r >= RoleVDsNorm && r <= RoleVImgEnd }

// visionFamilyExpanded is Role.Expanded for the group's roles: the vectors a
// reader copies out at load.
func visionFamilyExpanded(r Role) bool {
	switch r {
	case RoleVDsNorm, RoleVDsNormBias, RoleVDsFC1Bias, RoleVDsFC2Bias,
		RoleVEmbdNorm, RoleVMergeConvBias, RoleVProjGateBias, RoleVProjUpBias, RoleVProjDownBias,
		RoleVProjInNorm, RoleVProjInNormBias, RoleVImgNewline, RoleVImgBegin, RoleVImgEnd:
		return true
	}
	return false
}
