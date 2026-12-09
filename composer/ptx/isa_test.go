package ptx

import (
	"strings"
	"testing"
)

func TestModuleVersionFollowsItsTarget(t *testing.T) {
	for _, c := range []struct{ target, version string }{
		{"sm_70", "7.8"}, {"sm_86", "7.8"}, {"sm_89", "7.8"}, {"sm_90", "7.8"},
		{"sm_100", "8.6"}, {"sm_101", "8.6"}, {"sm_103", "8.8"},
		{"sm_110", "9.0"}, {"sm_120", "8.7"}, {"sm_121", "8.8"},
	} {
		var b Buf
		head := strings.SplitN(b.Text(c.target, "k", nil, [3]int{1, 1, 1}, 0), "\n", 3)
		if head[0] != ".version "+c.version || head[1] != ".target "+c.target {
			t.Errorf("%s: module opens %q %q, want .version %s", c.target, head[0], head[1], c.version)
		}
	}
}
