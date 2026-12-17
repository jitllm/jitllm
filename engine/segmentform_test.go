package engine

import (
	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// segmentForm is graph g composed on the instance's CPU execution at rows
// rows, over's formats in place of the container's for the roles it names:
// a segment gate's own part, run beside the segment's.
func (s *Instance) segmentForm(g *graph.Graph, rows int, over map[jlm.Role]jlm.Type) (*cpudev.Form, error) {
	x := execOf(s)
	defer x.Composer().Place()()
	return x.FormGraph(s.partPlan(g, rows, over))
}
