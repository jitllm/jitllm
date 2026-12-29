package engine

import (
	"fmt"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/graph"
)

// cpuTablesBlock is the block a call of the rotary tables' graphs binds: the
// planes it reads are its rotary's (cpuTablePlanes), no block's.
const cpuTablesBlock = -3

// callView is what a call's blocks are planned and their tables made
// from: the config they run at, the run they are of (nil for the model's
// own blocks), the positions the call holds, its blocks [lo, hi) and their
// windows.
type callView struct {
	m      *model.Model
	c      *model.Config
	run    *model.Run
	maxSeq int
	lo, hi int
	wins   []blockWindow
}

// view is the instance's own call's view.
func (s *Instance) view() callView {
	return callView{m: s.m, c: s.c, run: s.run, maxSeq: s.maxSeq, lo: s.lo, hi: s.hi, wins: s.winOf}
}

// runView is the view of run i's call, as an instance over the run's
// blocks holds it (newRunState).
func runView(m *model.Model, i int) callView {
	r, c := &m.Runs[i], m.Cfg.Runs[i]
	lo, hi := r.Base, r.Base+len(r.Graphs.Blocks)
	if r.Graphs.Chain {
		hi = lo
	}
	return callView{m: m, c: c, run: r, maxSeq: min(r.Graphs.Rows, c.NCtx), lo: lo, hi: hi, wins: attendWindows(m, lo, hi)}
}

// inRun says the call's blocks are one of the model's runs', not the
// trunk's.
func (v callView) inRun() bool { return runBlockOf(v.m, v.lo) }

// inRun says the instance's blocks are one of the model's runs'.
func (s *Instance) inRun() bool { return s.view().inRun() }

// runBlock says block li is a run's: past the trunk's block space, whatever
// that run reads.
func (s *Instance) runBlock(li int) bool { return runBlockOf(s.m, li) }

func runBlockOf(m *model.Model, li int) bool {
	b := m.RunBase()
	return li >= b && b < len(m.Layers)
}

func (v callView) runGraphs() *model.RunGraphs {
	if v.run == nil {
		return nil
	}
	return v.run.Graphs
}

func (s *Instance) runGraphs() *model.RunGraphs { return s.view().runGraphs() }

func (s *Instance) runStated() *jlm.Statement {
	if s.run == nil {
		return nil
	}
	return s.run.Stated
}

// tableGraphs is the rotary tables' graphs the call's blocks read: its
// run's own (runRotary), none for a run that turns nothing, the model's
// for the model's own blocks.
func (v callView) tableGraphs() []*graph.Graph {
	if !v.inRun() {
		return v.m.FrontGraphs().Tables
	}
	if st := v.runGraphs(); st != nil && st.Table != nil {
		return []*graph.Graph{st.Table}
	}
	return nil
}

func (s *Instance) tableGraphs() []*graph.Graph { return s.view().tableGraphs() }

// axesPlanes is the planes of the call's rotary over several position
// axes, its first table's (nn.LayerPlan.RopeTabs): the model's, none on a
// run's, whose rotary is a grid table (gridPlanes), nor on a rotary of one
// position.
func (v callView) axesPlanes() []float32 {
	if v.inRun() {
		return nil
	}
	return model.RopeAxesPlanes(&v.m.Rope)
}

// gridPlanes is a run's grid table's planes for a device
// (nn.LayerPlan.GridPlanes), each pair's axis after them; nil on the
// model's own blocks and on a run that turns nothing.
func (v callView) gridPlanes() []float32 {
	if st := v.runGraphs(); v.inRun() && st != nil {
		return st.Planes
	}
	return nil
}

func (s *Instance) gridPlanes() []float32 { return s.view().gridPlanes() }

// rotaries is every rotary the call's blocks turn by: its run's own, none
// for a run that turns nothing, the model's for the model's own blocks
// (composing.Rotaries).
func (v callView) rotaries() []graph.Rotary {
	if !v.inRun() {
		return v.m.Composing().Rotaries()
	}
	// The run's own rotary, read off the run: its blocks state it as the
	// trunk's state theirs.
	if v.run != nil && len(v.run.Rope.Runs) > 0 {
		return []graph.Rotary{model.RunRotaryOf(v.run.BlockRun)}
	}
	return nil
}

func (s *Instance) rotaries() []graph.Rotary { return s.view().rotaries() }

// tablePlanes is rotary table i's planes as the call's composed tables read
// them: its run's, or the model's (cpuTablePlanes).
func (v callView) tablePlanes(i int) []float32 {
	if !v.inRun() {
		return v.m.CpuTablePlanes(i, v.maxSeq)
	}
	if st := v.runGraphs(); i == 0 && st != nil {
		return st.Planes
	}
	return nil
}

func (s *Instance) tablePlanes(i int) []float32 { return s.view().tablePlanes(i) }

// marksCap is the most rotary marks a sequence of the call holds: none on
// a run's, whose table reads its rows' cells (runRotary), the model's on
// the model's own blocks (ropeMarksCap).
func (v callView) marksCap() int {
	if v.inRun() {
		return 0
	}
	return v.m.RopeMarksCap(v.maxSeq)
}

func (s *Instance) marksCap() int { return s.view().marksCap() }

// ropeTables writes the rotary tables of rows rows -- row i at cache
// position pos[i] of slot seq[i] (slot 0 where seq is nil) of the session
// whose marks are marks -- into each of cs's tables, on the device the
// instance places them on (nn.TablesDevice).
func (s *Instance) ropeTables(marks *model.RopeMarks, seq, pos []int, cs nn.RopeTables) error {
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
		var at nn.RopeTables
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

// blockRotary is which of rotaries rs block graph g's rotary turns by
// (composer.RotaryIndex), 0 for a block that turns none.
func blockRotary(rs []graph.Rotary, g *graph.Graph) int {
	if g == nil {
		return 0
	}
	for _, o := range g.Ops {
		if o.Kind == graph.OpRope {
			if i, ok := composer.RotaryIndex(rs, o.Attr); ok {
				return i
			}
		}
	}
	return 0
}
