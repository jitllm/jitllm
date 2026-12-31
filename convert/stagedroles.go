package convert

import "github.com/jitllm/jitllm/format/jlm"

// The roles a source's picture, clip and denoiser files name their blocks'
// tensors by, while the conversion is staging them. A container states none
// of these codes: every block binds the block roles, and stated() maps each
// of these onto the role it is (blockRole) as it writes the one block
// space.

const (
	roleVAttnNorm     jlm.Role = 71
	roleVAttnNormBias jlm.Role = 72
	roleVAttnQ        jlm.Role = 73
	roleVAttnK        jlm.Role = 74
	roleVAttnV        jlm.Role = 75
	roleVAttnOut      jlm.Role = 76
	roleVAttnQBias    jlm.Role = 77
	roleVAttnKBias    jlm.Role = 78
	roleVAttnVBias    jlm.Role = 79
	roleVAttnOutBias  jlm.Role = 80
	roleVFFNNorm      jlm.Role = 81
	roleVFFNNormBias  jlm.Role = 82
	roleVFC1          jlm.Role = 83
	roleVFC1Bias      jlm.Role = 84
	roleVFC2          jlm.Role = 85
	roleVFC2Bias      jlm.Role = 86
	roleVFFNGate      jlm.Role = 200
	roleAAttnNorm     jlm.Role = 1016
	roleAAttnNormB    jlm.Role = 1017
	roleAQ            jlm.Role = 1018
	roleAQB           jlm.Role = 1019
	roleAK            jlm.Role = 1020
	roleAKB           jlm.Role = 1021
	roleAV            jlm.Role = 1022
	roleAVB           jlm.Role = 1023
	roleAOut          jlm.Role = 1024
	roleAOutB         jlm.Role = 1025
	roleAOutNorm      jlm.Role = 1047
	roleAOutNormB     jlm.Role = 1048
	roleMQ            jlm.Role = 1100
	roleMQB           jlm.Role = 1101
	roleMK            jlm.Role = 1102
	roleMKB           jlm.Role = 1103
	roleMV            jlm.Role = 1104
	roleMVB           jlm.Role = 1105
	roleMOut          jlm.Role = 1106
	roleMOutB         jlm.Role = 1107
	roleMUp           jlm.Role = 1108
	roleMUpB          jlm.Role = 1109
	roleMDown         jlm.Role = 1110
	roleMDownB        jlm.Role = 1111
	roleMNorm1        jlm.Role = 1112
	roleMNorm1B       jlm.Role = 1113
	roleMNorm2        jlm.Role = 1114
	roleMNorm2B       jlm.Role = 1115
	roleVAttnKNorm    jlm.Role = 65529
	roleVAttnQNorm    jlm.Role = 65530
	roleVPostFFNNorm  jlm.Role = 65531
	roleVPostAttnNorm jlm.Role = 65532
)

// stagedRoleName is a staging role's name, the one its source's tensor table
// gives it.
func stagedRoleName(r jlm.Role) (string, bool) {
	switch r {
	case roleVAttnNorm:
		return "v_attn_norm", true
	case roleVAttnNormBias:
		return "v_attn_norm.bias", true
	case roleVAttnQ:
		return "v_attn_q", true
	case roleVAttnK:
		return "v_attn_k", true
	case roleVAttnV:
		return "v_attn_v", true
	case roleVAttnOut:
		return "v_attn_out", true
	case roleVAttnQBias:
		return "v_attn_q.bias", true
	case roleVAttnKBias:
		return "v_attn_k.bias", true
	case roleVAttnVBias:
		return "v_attn_v.bias", true
	case roleVAttnOutBias:
		return "v_attn_out.bias", true
	case roleVFFNNorm:
		return "v_ffn_norm", true
	case roleVFFNNormBias:
		return "v_ffn_norm.bias", true
	case roleVFC1:
		return "v_fc1", true
	case roleVFC1Bias:
		return "v_fc1.bias", true
	case roleVFC2:
		return "v_fc2", true
	case roleVFC2Bias:
		return "v_fc2.bias", true
	case roleVFFNGate:
		return "v_ffn_gate", true
	case roleAAttnNorm:
		return "a.ln1", true
	case roleAAttnNormB:
		return "a.ln1.bias", true
	case roleAQ:
		return "a.attn_q", true
	case roleAQB:
		return "a.attn_q.bias", true
	case roleAK:
		return "a.attn_k", true
	case roleAKB:
		return "a.attn_k.bias", true
	case roleAV:
		return "a.attn_v", true
	case roleAVB:
		return "a.attn_v.bias", true
	case roleAOut:
		return "a.attn_out", true
	case roleAOutB:
		return "a.attn_out.bias", true
	case roleAOutNorm:
		return "a.ln2", true
	case roleAOutNormB:
		return "a.ln2.bias", true
	case roleMQ:
		return "m.attn_q", true
	case roleMQB:
		return "m.attn_q.bias", true
	case roleMK:
		return "m.attn_k", true
	case roleMKB:
		return "m.attn_k.bias", true
	case roleMV:
		return "m.attn_v", true
	case roleMVB:
		return "m.attn_v.bias", true
	case roleMOut:
		return "m.attn_out", true
	case roleMOutB:
		return "m.attn_out.bias", true
	case roleMUp:
		return "m.ffn_up", true
	case roleMUpB:
		return "m.ffn_up.bias", true
	case roleMDown:
		return "m.ffn_down", true
	case roleMDownB:
		return "m.ffn_down.bias", true
	case roleMNorm1:
		return "m.norm1", true
	case roleMNorm1B:
		return "m.norm1.bias", true
	case roleMNorm2:
		return "m.norm2", true
	case roleMNorm2B:
		return "m.norm2.bias", true
	case roleVAttnKNorm:
		return "v.attn_k_norm", true
	case roleVAttnQNorm:
		return "v.attn_q_norm", true
	case roleVPostFFNNorm:
		return "v.ffn_post_norm", true
	case roleVPostAttnNorm:
		return "v.attn_post_norm", true
	}
	return "", false
}

// blockRole is the role a staging role is written as.
func blockRole(r jlm.Role) jlm.Role {
	switch r {
	case roleVAttnK, roleAK, roleMK:
		return jlm.RoleAttnK
	case roleVAttnKBias, roleAKB, roleMKB:
		return jlm.RoleAttnKBias
	case roleVAttnKNorm:
		return jlm.RoleAttnKNorm
	case roleVAttnNorm, roleAAttnNorm, roleMNorm1:
		return jlm.RoleAttnNorm
	case roleVAttnNormBias, roleAAttnNormB, roleMNorm1B:
		return jlm.RoleAttnNormBias
	case roleVAttnOut, roleAOut, roleMOut:
		return jlm.RoleAttnOut
	case roleVAttnOutBias, roleAOutB, roleMOutB:
		return jlm.RoleAttnOutBias
	case roleVAttnQ, roleAQ, roleMQ:
		return jlm.RoleAttnQ
	case roleVAttnQBias, roleAQB, roleMQB:
		return jlm.RoleAttnQBias
	case roleVAttnQNorm:
		return jlm.RoleAttnQNorm
	case roleVAttnV, roleAV, roleMV:
		return jlm.RoleAttnV
	case roleVAttnVBias, roleAVB, roleMVB:
		return jlm.RoleAttnVBias
	case roleVFC2, roleMDown:
		return jlm.RoleFFNDown
	case roleVFC2Bias, roleMDownB:
		return jlm.RoleFFNDownBias
	case roleVFFNGate:
		return jlm.RoleFFNGate
	case roleVFFNNorm, roleMNorm2:
		return jlm.RoleFFNNorm
	case roleVFFNNormBias, roleMNorm2B:
		return jlm.RoleFFNNormBias
	case roleVFC1, roleMUp:
		return jlm.RoleFFNUp
	case roleVFC1Bias, roleMUpB:
		return jlm.RoleFFNUpBias
	case roleAOutNorm:
		return jlm.RoleLayerOutNorm
	case roleAOutNormB:
		return jlm.RoleLayerOutNormBias
	case roleVPostAttnNorm:
		return jlm.RolePostAttnNorm
	case roleVPostFFNNorm:
		return jlm.RolePostFFNNorm
	}
	return r
}

// stagedOther says a staged tensor of role r is one of the blocks or programs
// a picture, a clip or a denoiser runs, not the token blocks': the ranges the
// source files' own tensor tables number them in.
func stagedOther(r jlm.Role) bool {
	return r >= 64 && r <= 93 || r == 200 || r == 201 || r >= 600 && r <= 616 || r >= 700 && r <= 719 ||
		r >= 1002 && r <= 1071 || r >= 1100 && r <= 1164 || r >= 65493
}

// roleString is r's name, a staging role's included.
func roleString(r jlm.Role) string {
	if s, ok := stagedRoleName(r); ok {
		return s
	}
	return r.String()
}

// roleValid says r is a role the container defines or a staging role.
func roleValid(r jlm.Role) bool {
	_, ok := stagedRoleName(r)
	return ok || r.Valid()
}
