package ptx

import (
	"strings"
	"testing"
)

// TestAModuleStatesTheISAItsTargetNeeds: a module for sm_120 that states
// PTX 7.8 is refused by the driver's JIT (CUresult 218) for every kernel, so
// every block is declined on the card. Each target states at least the first
// version that names it.
func TestAModuleStatesTheISAItsTargetNeeds(t *testing.T) {
	for target, want := range map[string]string{
		"sm_70": "7.8", "sm_75": "7.8", "sm_86": "7.8", "sm_89": "7.8", "sm_90": "7.8",
		"sm_100": "8.6", "sm_101": "8.6", "sm_103": "8.8", "sm_110": "9.0", "sm_120": "8.7", "sm_121": "8.8",
	} {
		var b Buf
		text := b.Text(target, "k", nil, [3]int{32, 1, 1}, 0)
		if head := ".version " + want + "\n.target " + target + "\n"; !strings.HasPrefix(text, head) {
			t.Errorf("%s: the module starts %q, want %q", target, text[:min(len(text), 40)], head)
		}
	}
}
