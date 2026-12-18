package convert

import "github.com/jitllm/jitllm/format/jlm"

// hfBlockRun is one run of a safetensors model's blocks: the prefix its
// tensors carry before the block's index, and the role each name past the
// index takes.
type hfBlockRun struct {
	prefix string
	roles  map[string]jlm.Role
}

// mjBlockRun is a run of blocks as a statement names it: Prefix the name a
// block's tensors carry before its index, and Map the role each name past the
// index takes.
type mjBlockRun struct {
	Prefix string            `json:"prefix"`
	Map    map[string]string `json:"map"`
}
