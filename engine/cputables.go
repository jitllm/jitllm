package engine

import (
	"fmt"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/graph"
)

// cpuTablesBlock is the block a call of the rotary tables' graphs binds: the
// planes it reads are its rotary's (cpuTablePlanes), no block's.
const cpuTablesBlock = -3

// inRun says the instance's blocks are one of the model's runs', not the
// trunk's.
func (s *Instance) inRun() bool { return s.runBlock(s.lo) }

// runBlock says block li is a run's: past the trunk's block space, whatever
// that run reads.
func (s *Instance) runBlock(li int) bool {
	b := s.m.RunBase()
	return li >= b && b < len(s.m.Layers)
}

func (s *Instance) runGraphs() *model.RunGraphs {
	if s.run == nil {
		return nil
	}
	return s.run.Graphs
}

func (s *Instance) runStated() *jlm.Statement {
	if s.run == nil {
		return nil
	}
	return s.run.Stated
}

// tableGraphs is the rotary tables' graphs the instance's blocks read: its
// tower's own (runRotary), none for a tower that turns nothing, the
// model's for any other instance.
func (s *Instance) tableGraphs() []*graph.Graph {
	if !s.inRun() {
		return s.m.FrontGraphs().Tables
	}
	if st := s.runGraphs(); st != nil && st.Table != nil {
		return []*graph.Graph{st.Table}
	}
	return nil
}

// axesPlanes is the planes of the instance's rotary over several position
// axes, its first table's (device.LayerPlan.RopeTabs): the model's, none on a
// tower's, whose rotary is a grid table (gridPlanes), nor on a rotary of
// one position.
func (s *Instance) axesPlanes() []float32 {
	if s.inRun() {
		return nil
	}
	return model.RopeAxesPlanes(&s.m.Rope)
}

// gridPlanes is a tower's grid table's planes for a device
// (device.LayerPlan.GridPlanes), each pair's axis after them; nil on any other
// instance and on a tower that turns nothing.
func (s *Instance) gridPlanes() []float32 {
	if st := s.runGraphs(); s.inRun() && st != nil {
		return st.Planes
	}
	return nil
}

// rotaries is every rotary the instance's blocks turn by: its tower's own,
// none for a tower that turns nothing, the model's for any other instance
// (composing.Rotaries).
func (s *Instance) rotaries() []graph.Rotary {
	if !s.inRun() {
		return s.m.Composing().Rotaries()
	}
	// The run's own rotary, read off the run: its blocks state it as the
	// trunk's state theirs.
	if s.run != nil && len(s.run.Rope.Runs) > 0 {
		return []graph.Rotary{model.RunRotaryOf(s.run.BlockRun)}
	}
	return nil
}

// tablePlanes is rotary table i's planes as the instance's composed tables
// read them: its tower's, or the model's (cpuTablePlanes).
func (s *Instance) tablePlanes(i int) []float32 {
	if !s.inRun() {
		return s.m.CpuTablePlanes(i, s.maxSeq)
	}
	if st := s.runGraphs(); i == 0 && st != nil {
		return st.Planes
	}
	return nil
}

// marksCap is the most rotary marks a sequence of the instance holds: none
// on a tower's, whose table reads its rows' cells (runRotary), the model's
// on any other (ropeMarksCap).
func (s *Instance) marksCap() int {
	if s.inRun() {
		return 0
	}
	return s.m.RopeMarksCap(s.maxSeq)
}

// ropeTables writes the rotary tables of rows rows -- row i at cache
// position pos[i] of slot seq[i] (slot 0 where seq is nil) of the session
// whose marks are marks -- into each of cs's tables, on the device the
// instance places them on (*cpudev.Tables).
func (s *Instance) ropeTables(marks *model.RopeMarks, seq, pos []int, cs device.RopeTables) error {
	if s.tables == nil {
		return fmt.Errorf("model: the rotary tables have no device on this instance")
	}
	n := len(pos)
	if cap(s.tabDesc) < 2*n {
		s.tabDesc = make([]uint32, 2*n)
	}
	desc := s.tabDesc[:2*n]
	marked := marks != nil && s.marksCap() > 0
	for r := range n {
		q := 0
		if seq != nil {
			q = seq[r]
		}
		desc[2*r], desc[2*r+1] = uint32(pos[r]), 0
		if marked {
			desc[2*r+1] = uint32(marks.Offset(q))
		}
	}
	var buf []uint32
	if marks != nil {
		buf = marks.Buf
	}
	return s.tables.Tables(desc, buf, cs)
}

// oneTable makes a decode row's rotary tables in s.cs, which
// the CPU's blocks read, once a token: at the row's cache position, from
// its sequence's marks.
func (s *Instance) oneTable() error {
	if s.oneFresh {
		return nil
	}
	s.onePos[0] = s.pos
	if err := s.ropeTables(&s.rmarks, nil, s.onePos[:], s.cs); err != nil {
		return err
	}
	s.oneFresh = true
	return nil
}

// rowTables makes a step's rows' rotary tables in s.bcs,
// which the CPU's blocks read, once a step: row i of slot seq[i] at cache
// position pos[i], each run of one session's rows from its marks.
func (s *Instance) rowTables(seq, pos []int) error {
	if s.rowsFresh || len(pos) == 0 {
		return nil
	}
	n := len(pos)
	if cap(s.rowSlots) < n {
		s.rowSlots = make([]int, n)
	}
	slots := s.rowSlots[:n]
	for i := 0; i < n; {
		o, sl := s.rowOwner(i, seq)
		slots[i] = sl
		j := i + 1
		for ; j < n; j++ {
			oj, sj := s.rowOwner(j, seq)
			if oj != o {
				break
			}
			slots[j] = sj
		}
		var at device.RopeTables
		for st, b := range s.bcs {
			if b != nil {
				at[st] = b[i*s.tabW[st]:]
			}
		}
		if err := s.ropeTables(&o.rmarks, slots[i:j], pos[i:j], at); err != nil {
			return err
		}
		i = j
	}
	s.rowsFresh = true
	return nil
}

// blockRotary is which of the instance's rotary tables block graph g's
// rotary turns by (composer.RotaryIndex), 0 for a block that turns none.
func (s *Instance) blockRotary(g *graph.Graph) int {
	if g == nil {
		return 0
	}
	for _, o := range g.Ops {
		if o.Kind == graph.OpRope {
			if i, ok := composer.RotaryIndex(s.rotaries(), o.Attr); ok {
				return i
			}
		}
	}
	return 0
}
