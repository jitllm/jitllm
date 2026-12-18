package convert

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"strings"

	"github.com/jitllm/jitllm/format/jlm"
)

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

// runBlocks is how many blocks the source carries under a run's prefix: one
// past the highest index it names, so a run with a gap still reaches its last
// block rather than stopping at the gap.
func runBlocks(names []string, prefix string) int {
	most := -1
	for _, n := range names {
		if !strings.HasPrefix(n, prefix) {
			continue
		}
		i, _, err := leadingIndex(n, n[len(prefix):])
		if err != nil {
			continue
		}
		if int(i) > most {
			most = int(i)
		}
	}
	return most + 1
}

// mjPictureSide is a model's picture blocks as a statement names them:
// Projector the library statement that runs them, and each of Layers, Embd,
// Heads, FFN, PatchSize, Square, ProjDim, Scale and Eps an expression over the
// source's own configuration.
type mjPictureSide struct {
	Projector string `json:"projector"`
	Layers    string `json:"layers"`
	Embd      string `json:"embd"`
	Heads     string `json:"heads"`
	FFN       string `json:"ffn"`
	PatchSize string `json:"patch_size"`
	Square    string `json:"square"`
	ProjDim   string `json:"proj_dim"`
	Scale     string `json:"scale"`
	Eps       string `json:"eps"`
	// GELU says the blocks' activation is the error function's, as the
	// source states it; an expression over the configuration.
	GELU string `json:"gelu"`
	// Mean and Std are the three channels a picture is normalised by, each
	// an expression. A publisher's processor config states them; where it
	// states none the expression names the class's own default, which is
	// what its reference processor uses.
	Mean []string `json:"mean"`
	Std  []string `json:"std"`
}

// processorNormalisation reads the publisher's processor config beside the
// source and takes the channels it states over the ones the statement named.
// A statement names the class's own default, which is what its reference
// processor uses; a checkpoint whose processor states its own is normalised
// by that, since the weights were trained under it.
func processorNormalisation(dir hfDir, v *jlm.Vision) error {
	raw, err := dir.read("preprocessor_config.json")
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("convert: %w", err)
	}
	var p struct {
		Mean []float32 `json:"image_mean"`
		Std  []float32 `json:"image_std"`
	}
	if err := json.Unmarshal(raw, &p); err != nil {
		return fmt.Errorf("convert: %s: %w", dir.path("preprocessor_config.json"), err)
	}
	for _, c := range []struct {
		what string
		from []float32
		to   *[3]float32
	}{{"image_mean", p.Mean, &v.Mean}, {"image_std", p.Std, &v.Std}} {
		if len(c.from) == 0 {
			continue
		}
		if len(c.from) != 3 {
			return fmt.Errorf("convert: %s states %d channels of %s", dir.path("preprocessor_config.json"), len(c.from), c.what)
		}
		copy(c.to[:], c.from)
	}
	for i, x := range v.Std {
		if x == 0 {
			return fmt.Errorf("convert: %s divides channel %d by a standard deviation of zero",
				dir.path("preprocessor_config.json"), i)
		}
	}
	return nil
}
