package main

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/sched"
)

// TestRunGeneratesWhereThePromptCannot is `jitllm run` meeting the card's
// decline of a block it would hold with no prompt chunk's scratch beside it
// (JITLLM_TEST_DEVICES, default cuda:0): Qwen3-0.6B, block 27 placed on the
// free card and the rest and the head on the CPU, the tier finding no room
// for a prompt width (JITLLM_GPU_NO_PROMPT_WIDTH). The tier before the
// decline (JITLLM_GPU_KEEPS_ROWLESS) is the control: it holds the block for
// the prompt as well and makes no generation instance, or the arm never met
// the case. The shipping run must make a generation instance holding the
// block, and its 8 greedy tokens must be the CPU's.
//
// VIOLATION SIGNATURE. Without the generation instance run names none:
// "made no generation instance".
func TestRunGeneratesWhereThePromptCannot(t *testing.T) {
	spec := testdevices.Take(t, 1, "cuda:0")[0]
	path := modelPath(t, "Qwen3-0.6B-Q8_0.jlm")
	place, err := engine.ParsePlacement("27="+spec+",*=cpu!,head=cpu!", false)
	if err != nil {
		t.Fatal(err)
	}
	prompt := strings.Repeat("The history of the printing press began in the workshops of the fifteenth century. ", 4)
	runOn := func(devs string, pl *engine.Placement) (string, string) {
		t.Helper()
		stdout, stderr, err := capture(t, func() error {
			return run(path, prompt, 8, 0, devs, -1, sched.Mem{}, 0, gpu.KeepFree{}, false, false, false, false,
				&engine.Sampler{}, mediaSpec{}, nil, nil, "", 0, 0, pl, nil)
		})
		if err != nil && strings.Contains(err.Error(), "-devices") {
			testdevices.NoCard(t, "run could not open -devices %s: %v", devs, err)
		}
		if err != nil {
			t.Fatalf("run on %s: %v\n%s", devs, err, stderr)
		}
		return stdout, stderr
	}
	genLine := func(stderr string) string {
		for _, l := range strings.Split(stderr, "\n") {
			if strings.HasPrefix(l, "generation ") {
				return l
			}
		}
		return ""
	}
	host, _ := runOn("cpu", nil)

	t.Setenv("JITLLM_GPU_NO_PROMPT_WIDTH", "1")
	t.Setenv("JITLLM_GPU_KEEPS_ROWLESS", "1")
	_, kerr := runOn(spec+",cpu", &place)
	if genLine(kerr) != "" || !strings.Contains(kerr, "1/28 blocks") {
		t.Fatalf("the tier before the decline on %s does not hold block 27 for the prompt with no generation instance: the arm never met the case\n%s", spec, kerr)
	}

	t.Setenv("JITLLM_GPU_KEEPS_ROWLESS", "")
	out, serr := runOn(spec+",cpu", &place)
	line := genLine(serr)
	switch {
	case !strings.HasPrefix(line, "generation 1/28 blocks on "):
		t.Errorf("block 27 declined for the prompt on %s, and run made no generation instance holding it (%q)\n%s", spec, line, serr)
	case out != host:
		t.Errorf("the split's text %q, the CPU's %q", out, host)
	default:
		t.Logf("%s; the text is the CPU's: %q", line, out)
	}
}
