package jlm

// The roles of a block whose residual adds weigh the branch and the stream
// per channel, and of a mixture whose routed experts each norm their own
// output. Their codes are apart from every other group's so a concurrent
// addition does not collide.
const (
	// RoleAttnOutGain is the attention branch's factor at its residual add,
	// one a channel.
	RoleAttnOutGain Role = 1200
	// RoleAttnResGain is the residual stream's factor at the attention's add.
	RoleAttnResGain Role = 1201
	// RoleFFNOutGain is the feed-forward branch's factor at its residual add.
	RoleFFNOutGain Role = 1202
	// RoleFFNResGain is the residual stream's factor at the feed-forward's add.
	RoleFFNResGain Role = 1203
	// RoleExpOutNorm is each routed expert's RMSNorm scale over its own
	// output, [experts, n_embd]: a route reads its expert's row.
	RoleExpOutNorm Role = 1204
)

func gainRoleName(r Role) (string, bool) {
	switch r {
	case RoleAttnOutGain:
		return "attn_out_gain", true
	case RoleAttnResGain:
		return "attn_res_gain", true
	case RoleFFNOutGain:
		return "ffn_out_gain", true
	case RoleFFNResGain:
		return "ffn_res_gain", true
	case RoleExpOutNorm:
		return "exp_out_norm", true
	}
	return "", false
}

// gainExpanded says a role of this group is a vector read once at load
// (Role.Expanded): the four factors. The experts' norms are a table a route
// reads a row of, and stay in the block's page.
func gainExpanded(r Role) bool {
	switch r {
	case RoleAttnOutGain, RoleAttnResGain, RoleFFNOutGain, RoleFFNResGain:
		return true
	}
	return false
}
