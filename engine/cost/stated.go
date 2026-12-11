package cost

import (
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// statement is what a part's graph states of its cost, apart from any
// step or device: the bytes of the weights it reads whole, those it reads
// a row or a sheet at a time, the history and activations a row moves,
// its arithmetic and the launches it is formed into.
type statement struct {
	// weights is the bytes of the weights read whole at any rows.
	weights float64
	// rowBytes is the bytes a row reads of a table it looks rows up in;
	// sheetBytes a sheet of a bank, sheets the bank's, used the sheets a
	// row selects.
	rowBytes, sheetBytes float64
	sheets, used         int
	// kv is the bytes of history a row reads at each key it attends,
	// window the keys an attention reads at most (0: every key).
	kv     float64
	window int
	// act is the bytes of activations a row writes and reads.
	act float64
	// flops is the arithmetic of a row, flopsKey of a row at each key.
	flops, flopsKey float64
	launches        int
}

// kvBytes is the bytes a history element is held in: binary16, on the
// card and in the host's default cache.
const kvBytes = 2

// stating is part p of model f's statement.
func stating(f composer.Model, p composer.Part) statement {
	var st statement
	block, index := int32(p.Block), p.Index()
	if p.Kind != composer.PartBlock {
		block = jlm.DenseBlock
	}
	used := 1
	if c := f.Config(); c != nil && c.NExpertUsed > 0 {
		used = int(c.NExpertUsed)
	}
	seen := map[jlm.Role]bool{}
	g := p.Graph
	for _, o := range g.Ops {
		for _, v := range o.In {
			st.act += 4 * float64(g.Values[v].Width)
		}
		for _, v := range o.Out {
			st.act += 4 * float64(g.Values[v].Width)
		}
		for j, w := range o.Weight {
			e, ok := f.Find(w.Role, block, index)
			if !ok {
				continue
			}
			n, err := jlm.StoredBytes(e.Type, e.Dims, e.NDim)
			if err != nil {
				continue
			}
			switch {
			case o.Kind == graph.OpEmbed && j == 0:
				st.rowBytes += float64(n) / float64(max(1, e.Rows()))
			case w.Sheets > 0:
				if e.NDim > 2 && e.Dims[2] > 1 {
					n /= e.Dims[2]
				}
				st.sheetBytes += float64(n)
				st.sheets, st.used = w.Sheets, min(used, w.Sheets)
			case !seen[w.Role]:
				st.weights += float64(n)
			}
			seen[w.Role] = true
		}
		switch o.Kind {
		case graph.OpMatVec:
			if len(o.Weight) > 0 {
				st.flops += 2 * float64(o.Weight[0].K*o.Weight[0].Rows)
			}
			st.launches++
		case graph.OpExpertMatVec:
			if len(o.Weight) > 0 {
				st.flops += 2 * float64(used*o.Weight[0].K*o.Weight[0].Rows)
			}
			st.launches++
		case graph.OpEmbed:
			st.launches++
		case graph.OpAttend:
			a := o.Attr
			st.kv += kvBytes * 2 * float64(a.NKVHead*a.HeadDim)
			st.flopsKey += 4 * float64(a.NHead*a.HeadDim)
			st.window = max(st.window, a.Window)
			st.launches += 2
		default:
			for _, v := range o.Out {
				st.flops += float64(g.Values[v].Width)
			}
		}
	}
	st.launches++
	return st
}

// price is the statement's cost at step s on device d: its bytes at the
// device's memory rate, its arithmetic at its float rate, the longer of
// the two, and what its launches hold the device beyond their work.
func (st statement) price(s composer.Step, d Device) Cost {
	rows := float64(max(1, s.Rows))
	keys := max(1, s.Keys)
	if st.window > 0 {
		keys = min(keys, st.window)
	}
	weights := st.weights + rows*st.rowBytes
	if st.sheets > 0 {
		weights += st.sheetBytes * min(float64(st.sheets), rows*float64(st.used))
	}
	moved := weights + rows*(st.kv*float64(keys)+st.act)
	threads := float64(max(1, d.Slots))
	c := Cost{Bytes: int64(moved), Launches: st.launches}
	c.Served[3] = c.Bytes
	if r := (Rate{Thread: d.Thread, Total: d.Bandwidth}).at(threads); r > 0 {
		c.MemSeconds = moved / r
	}
	// A float instruction is a fused multiply-add: on a host, over a
	// vector's lanes.
	per := 2.0
	if d.Kind == composer.DeviceCPU {
		per *= float64(max(1, d.Lanes))
	}
	if r := d.Rates[ClassFloat].at(threads); r > 0 {
		c.ComputeSeconds = rows * (st.flops + st.flopsKey*float64(keys)) / per / r
	}
	c.LaunchSeconds = float64(st.launches) * d.Launch
	c.Seconds = max(c.MemSeconds, c.ComputeSeconds) + c.LaunchSeconds
	if d.Kind == composer.DeviceGPU {
		c.FloorSeconds = float64(st.launches) * d.Floor
		c.Seconds = max(c.MemSeconds, c.ComputeSeconds) + max(c.FloorSeconds, c.LaunchSeconds)
	}
	return c
}

// Stated is part p of model f's cost at step s on device d from what its
// statement states alone, nothing formed: the weights it reads, the
// history its attention reads at the step's keys, its activations and
// arithmetic, at the device's rates, and its launches at the device's
// cost of one. It prices a placement in microseconds where Estimate forms
// every kernel; a Book holds it to the formed price where one is known.
func Stated(f composer.Model, p composer.Part, s composer.Step, d Device) Cost {
	return stating(f, p).price(s, d)
}
