package jlm

// The roles an audio front's tensors take. Its blocks are a run of the
// second page array like any other (BlockRun.First names where they begin),
// and the tables its entry reads sit in the dense region.
const (
	RoleSubsampleOut     Role = 1002 // the linear after the subsampling
	RoleSubsampleOutBias Role = 1003

	// The front end's tables, F32: the DFT bases with the window folded in
	// (NFFT/2+1 rows of NFFT) and the Slaney filterbank (MelBins rows of
	// NFFT/2+1).
	RoleDFTCos  Role = 1004
	RoleDFTSin  Role = 1005
	RoleMelBank Role = 1006

	// A conformer block.
	RoleFFN1Norm     Role = 1010
	RoleFFN1NormBias Role = 1011
	RoleFFN1Up       Role = 1012
	RoleFFN1UpBias   Role = 1013
	RoleFFN1Down     Role = 1014
	RoleFFN1DownBias Role = 1015
	// RoleRelPosTable is linear_pos times the sinusoids of every position the
	// block's rows reach, F32: graph.OpRowsAttend's table, row k the
	// position (rows+1)/2-1-k.
	RoleRelPosTable  Role = 1026
	RoleRelPosBiasU  Role = 1027 // pos_bias_u, NHead x head width
	RoleRelPosBiasV  Role = 1028
	RoleConvNorm     Role = 1029 // the LayerNorm before the convolution module
	RoleConvNormBias Role = 1030
	RoleGLUValue     Role = 1031 // pointwise_conv1's first half, the GLU's value
	RoleGLUValueBias Role = 1032
	RoleGLUGate      Role = 1033 // its second half, the GLU's gate
	RoleGLUGateBias  Role = 1034
	RoleConvDW       Role = 1035 // the depthwise convolution, channel-major [chan][tap] (graph.OpRowConv's)
	// RoleConvDWBias is the depthwise convolution's bias as the converter reads
	// it: folded into RoleConvBNShift since version 30 and written by no
	// converter since; a version 29 container carries it, which migrate29
	// folds.
	RoleConvDWBias  Role = 1036
	RoleConvBNScale Role = 1037 // BatchNorm folded: x*scale + shift
	// RoleConvBNShift is the BatchNorm's shift with the depthwise bias folded
	// in at conversion, dwB*scale + shift, so the module is one affine.
	RoleConvBNShift  Role = 1038
	RoleConvPW2      Role = 1039
	RoleConvPW2Bias  Role = 1040
	RoleFFN2Norm     Role = 1041
	RoleFFN2NormBias Role = 1042
	RoleFFN2Up       Role = 1043
	RoleFFN2UpBias   Role = 1044
	RoleFFN2Down     Role = 1045
	RoleFFN2DownBias Role = 1046

	// The subsampling, F32: the first convolution a matrix of its 9 taps (one
	// input channel), the depthwise ones tap-major (ky, kx) rows of the
	// channels, the pointwise ones out x in; a bias each.
	RoleSubsampleConv0     Role = 1049
	RoleSubsampleConv0Bias Role = 1050
	RoleSubsampleDW1       Role = 1051
	RoleSubsampleDW1Bias   Role = 1052
	RoleSubsamplePW1       Role = 1053
	RoleSubsamplePW1Bias   Role = 1054
	RoleSubsampleDW2       Role = 1055
	RoleSubsampleDW2Bias   Role = 1056
	RoleSubsamplePW2       Role = 1057
	RoleSubsamplePW2Bias   Role = 1058

	// The adapter and the residual correction (dense).
	RoleAdapterNorm      Role = 1060
	RoleAdapterNormBias  Role = 1061
	RoleAdapter1         Role = 1062
	RoleAdapter1Bias     Role = 1063
	RoleAdapter2         Role = 1064
	RoleAdapter2Bias     Role = 1065
	RoleResidualNorm     Role = 1066
	RoleResidualNormBias Role = 1067
	RoleResidualDown     Role = 1068
	RoleResidualDownBias Role = 1069
	RoleResidualUp       Role = 1070
	RoleResidualUpBias   Role = 1071
)

func audioRoleName(r Role) (string, bool) {
	switch r {
	case RoleDFTCos:
		return "a.dft.cos", true
	case RoleDFTSin:
		return "a.dft.sin", true
	case RoleMelBank:
		return "a.mel", true
	case RoleSubsampleConv0:
		return "a.conv1d.0", true
	case RoleSubsampleConv0Bias:
		return "a.conv1d.0.bias", true
	case RoleSubsampleDW1:
		return "a.conv1d.2", true
	case RoleSubsampleDW1Bias:
		return "a.conv1d.2.bias", true
	case RoleSubsamplePW1:
		return "a.conv1d.3", true
	case RoleSubsamplePW1Bias:
		return "a.conv1d.3.bias", true
	case RoleSubsampleDW2:
		return "a.conv1d.5", true
	case RoleSubsampleDW2Bias:
		return "a.conv1d.5.bias", true
	case RoleSubsamplePW2:
		return "a.conv1d.6", true
	case RoleSubsamplePW2Bias:
		return "a.conv1d.6.bias", true
	case RoleSubsampleOut:
		return "a.pre_encode.out", true
	case RoleSubsampleOutBias:
		return "a.pre_encode.out.bias", true
	case RoleFFN1Norm:
		return "a.ffn_norm", true
	case RoleFFN1NormBias:
		return "a.ffn_norm.bias", true
	case RoleFFN1Up:
		return "a.ffn_up", true
	case RoleFFN1UpBias:
		return "a.ffn_up.bias", true
	case RoleFFN1Down:
		return "a.ffn_down", true
	case RoleFFN1DownBias:
		return "a.ffn_down.bias", true
	case RoleRelPosTable:
		return "a.linear_pos.table", true
	case RoleRelPosBiasU:
		return "a.pos_bias_u", true
	case RoleRelPosBiasV:
		return "a.pos_bias_v", true
	case RoleConvNorm:
		return "a.norm_conv", true
	case RoleConvNormBias:
		return "a.norm_conv.bias", true
	case RoleGLUValue:
		return "a.conv_pw1.value", true
	case RoleGLUValueBias:
		return "a.conv_pw1.value.bias", true
	case RoleGLUGate:
		return "a.conv_pw1.gate", true
	case RoleGLUGateBias:
		return "a.conv_pw1.gate.bias", true
	case RoleConvDW:
		return "a.conv_dw", true
	case RoleConvDWBias:
		return "a.conv_dw.bias", true
	case RoleConvBNScale:
		return "a.conv_norm", true
	case RoleConvBNShift:
		return "a.conv_norm.bias+conv_dw.bias", true
	case RoleConvPW2:
		return "a.conv_pw2", true
	case RoleConvPW2Bias:
		return "a.conv_pw2.bias", true
	case RoleFFN2Norm:
		return "a.ffn_norm_1", true
	case RoleFFN2NormBias:
		return "a.ffn_norm_1.bias", true
	case RoleFFN2Up:
		return "a.ffn_up_1", true
	case RoleFFN2UpBias:
		return "a.ffn_up_1.bias", true
	case RoleFFN2Down:
		return "a.ffn_down_1", true
	case RoleFFN2DownBias:
		return "a.ffn_down_1.bias", true
	case RoleAdapterNorm:
		return "mm.a.mlp.0", true
	case RoleAdapterNormBias:
		return "mm.a.mlp.0.bias", true
	case RoleAdapter1:
		return "mm.a.mlp.1", true
	case RoleAdapter1Bias:
		return "mm.a.mlp.1.bias", true
	case RoleAdapter2:
		return "mm.a.mlp.3", true
	case RoleAdapter2Bias:
		return "mm.a.mlp.3.bias", true
	case RoleResidualNorm:
		return "mm.a.mlp.4", true
	case RoleResidualNormBias:
		return "mm.a.mlp.4.bias", true
	case RoleResidualDown:
		return "mm.a.mlp.5", true
	case RoleResidualDownBias:
		return "mm.a.mlp.5.bias", true
	case RoleResidualUp:
		return "mm.a.mlp.6", true
	case RoleResidualUpBias:
		return "mm.a.mlp.6.bias", true
	}
	return "", false
}

// audioMatrix is the audio roles a tower multiplies by; every other is a
// vector read once at load (Role.Expanded) or a convolution's taps.
func audioMatrix(r Role) bool {
	switch r {
	case RoleSubsampleOut, RoleFFN1Up, RoleFFN1Down, RoleGLUValue, RoleGLUGate, RoleConvPW2, RoleFFN2Up, RoleFFN2Down, RoleAdapter1, RoleAdapter2, RoleResidualDown, RoleResidualUp:
		return true
	}
	return false
}

// AudioMatrix reports whether r is an audio tower matrix (the converter's
// quantized set, a reader's bound one).
func AudioMatrix(r Role) bool { return audioMatrix(r) }

// audioTable is the audio roles a tower multiplies by at F32, never
// quantized: the front end's tables, the subsampling's convolutions and the
// blocks' position tables, whose error every later block carries.
func audioTable(r Role) bool {
	switch r {
	case RoleDFTCos, RoleDFTSin, RoleMelBank, RoleRelPosTable, RoleSubsampleConv0, RoleSubsamplePW1, RoleSubsamplePW2:
		return true
	}
	return false
}

// audioRole reports whether r is one of the audio tower's roles.
func audioRole(r Role) bool {
	_, ok := audioRoleName(r)
	return ok
}

// audioExpanded is Role.Expanded for the audio roles: every vector, and the
// convolutions' taps, which a reader copies out at load.
func audioExpanded(r Role) bool { return audioRole(r) && !audioMatrix(r) && !audioTable(r) }
