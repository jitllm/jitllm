package engine

import (
	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// pictureForm is graph g composed on the instance's CPU execution at rows
// rows, over's formats in place of the container's for the roles it names:
// a picture input gate's own part, run beside the picture input's.
func (s *Instance) pictureForm(g *graph.Graph, rows int, over map[jlm.Role]jlm.Type) (*cpudev.Form, error) {
	x := execOf(s)
	defer x.Composer().Place()()
	return x.FormGraph(s.partPlan(g, rows, over))
}
