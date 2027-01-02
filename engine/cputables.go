package engine

import (
	"fmt"

	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/graph"
)

// cpuTablesBlock is the block a call of the rotary tables' graphs binds: the
// planes it reads are its rotary's (cpuTablePlanes), no block's.
const cpuTablesBlock = -3

// blockGeom is the geometry block li runs at, as the blocks that share it
// share it (geomAt): their config, the rows a pass over them holds, the
// blocks [lo, hi) of that geometry and their windows, and the model's input
// whose rows they run (nil for the model's own blocks).
type blockGeom struct {
	m       *model.Model
	c       *model.Config
	entered *model.InputGraphs
	maxSeq  int
	lo, hi  int
	wins    []blockWindow
}

// geomOf is geometry k (callOf): the instance's own blocks' for k 0, the
// blocks of the model's input k-1 otherwise.
func (s *Instance) geomOf(k int) blockGeom {
	if k == 0 {
		return blockGeom{m: s.m, c: s.c, maxSeq: s.maxSeq, lo: s.lo, hi: s.hi, wins: s.winOf}
	}
	if s.geoms == nil {
		s.geoms = make([]blockGeom, len(s.m.Inputs))
		for i := range s.geoms {
			s.geoms[i] = inputGeom(s.m, i)
		}
	}
	return s.geoms[k-1]
}

// geomAt is the geometry block li runs at.
func (s *Instance) geomAt(li int) blockGeom { return s.geomOf(s.callOf(li)) }

// inputGeom is the geometry of the blocks input i's rows run through.
func inputGeom(m *model.Model, i int) blockGeom {
	r, c := m.Inputs[i], m.Cfg.Inputs[i]
	lo, hi := r.First, r.First+len(r.Blocks)
	if r.Chain {
		hi = lo
	}
	return blockGeom{m: m, c: c, entered: r, maxSeq: min(r.Rows, c.NCtx), lo: lo, hi: hi, wins: attendWindows(m, lo, hi)}
}

// noHistory says the geometry's blocks keep no history: they run rows an
// input's program wrote, not the prompt's own.
func (v blockGeom) noHistory() bool { return noHistoryAt(v.m, v.lo) }

// noHistory says block li keeps no history: past the blocks that do, the
// rows it runs entered by an input's program.
func (s *Instance) noHistory(li int) bool { return noHistoryAt(s.m, li) }

func noHistoryAt(m *model.Model, li int) bool {
	b := m.HistoryBlocks()
	return li >= b && b < len(m.Layers)
}

// rowsEnter is the program the geometry's rows entered by, nil for blocks
// that keep a history.
func (v blockGeom) rowsEnter() *model.InputGraphs {
	if v.entered == nil {
		return nil
	}
	return v.entered
}

// tableGraphs is the rotary tables' graphs the geometry's blocks read: its
// rows' program's own (runRotary), none where those blocks turn nothing, the
// model's for blocks that keep a history.
func (v blockGeom) tableGraphs() []*graph.Graph {
	if !v.noHistory() {
		return v.m.FrontGraphs().Tables
	}
	if st := v.rowsEnter(); st != nil && st.Table != nil {
		return []*graph.Graph{st.Table}
	}
	return nil
}

// axesPlanes is the planes of the geometry's rotary over several position
// axes, its first table's (nn.LayerPlan.RopeTabs): the model's, none on
// blocks past the history, whose rotary is a grid table (gridPlanes), nor on a rotary
// of one position.
func (v blockGeom) axesPlanes() []float32 {
	if v.noHistory() {
		return nil
	}
	return model.RopeAxesPlanes(&v.m.Rope)
}

// gridPlanes is an input's grid table's planes for a device
// (nn.LayerPlan.GridPlanes), each pair's axis after them; nil on the
// model's own blocks and on an input's that turn nothing.
func (v blockGeom) gridPlanes() []float32 {
	if st := v.rowsEnter(); v.noHistory() && st != nil {
		return st.Planes
	}
	return nil
}

// rotaries is every rotary the geometry's blocks turn by: their input's
// own, none for blocks that turn nothing, the model's for the model's own
// blocks (composing.Rotaries).
func (v blockGeom) rotaries() []graph.Rotary {
	if !v.noHistory() {
		return v.m.Composing().Rotaries()
	}
	if v.entered != nil && v.entered.Rotary.NRot > 0 {
		return []graph.Rotary{v.entered.Rotary}
	}
	return nil
}

func (s *Instance) rotaries() []graph.Rotary { return s.geomOf(0).rotaries() }

// tablePlanes is rotary table i's planes as the geometry's composed tables
// read them: its input's, or the model's (cpuTablePlanes).
func (v blockGeom) tablePlanes(i int) []float32 {
	if !v.noHistory() {
		return v.m.CpuTablePlanes(i, v.maxSeq)
	}
	if st := v.rowsEnter(); i == 0 && st != nil {
		return st.Planes
	}
	return nil
}

// marksCap is the most rotary marks a sequence holds for the geometry's
// blocks: none on an input's, whose table reads its rows' cells
// (runRotary), the model's on the model's own blocks (ropeMarksCap).
func (v blockGeom) marksCap() int {
	if v.noHistory() {
		return 0
	}
	return v.m.RopeMarksCap(v.maxSeq)
}

func (s *Instance) marksCap() int { return s.geomOf(s.geo).marksCap() }

// tableWidths is a row's floats of each of the geometry's rotary tables:
// the first its rotary width, each further one its own (graph.Rotary.NRot).
func (v blockGeom) tableWidths() [nn.MaxRopeTables]int {
	var w [nn.MaxRopeTables]int
	rs := v.rotaries()
	w[0] = v.c.RopeW()
	for i := 1; i < len(rs) && i < len(w); i++ {
		w[i] = rs[i].NRot
	}
	return w
}

// geoParts is what the blocks of one geometry read on the CPU device beside
// their own forms: their input rows' parts and their rotary tables', and a
// row's floats of each table.
type geoParts struct {
	inputs nn.InputsDevice
	tables nn.TablesDevice
	tabW   [nn.MaxRopeTables]int
}

// part is the parts of the geometry the forward runs now (geo).
func (s *Instance) part() *geoParts { return &s.parts[s.geo] }

// geoC is the config of the blocks the forward runs now: the instance's
// own, or over an input's rows the config of the blocks they run through.
func (s *Instance) geoC() *model.Config {
	if s.geo == 0 {
		return s.c
	}
	return s.m.Cfg.Inputs[s.geo-1]
}

// ropeTables writes the rotary tables of rows rows -- row i at cache
// position pos[i] of slot seq[i] (slot 0 where seq is nil) of the session
// whose marks are marks -- into each of cs's tables, on the device the
// instance places them on (nn.TablesDevice).
func (s *Instance) ropeTables(marks *model.RopeMarks, seq, pos []int, cs nn.RopeTables) error {
	tables := s.part().tables
	if tables == nil {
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
	if marks != nil && (s.geo == 0 || marked) {
		buf = marks.Buf
	}
	return tables.Tables(desc, buf, cs)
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
		tabW := &s.part().tabW
		for st, b := range s.bcs {
			if b != nil && tabW[st] > 0 {
				at[st] = b[i*tabW[st]:]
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
