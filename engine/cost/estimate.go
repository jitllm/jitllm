package cost

import (
	"errors"
	"fmt"
	"slices"

	"github.com/jitllm/jitllm/composer"
)

// Former is what pricing needs of the composer: a run of a model's parts as
// final IR. A registry forms it; a cache of kernels formed before can serve
// it too.
type Former interface {
	Kernels(m composer.Model, run []composer.PartPlan, first int, s composer.Step) ([]*composer.Kernel, error)
}

// Composer is a Former that also lowers the kernels it forms, for an
// estimate held beside the code it prices.
type Composer interface {
	Former
	Lower(ks []*composer.Kernel, d composer.Device) ([]composer.PartCode, error)
}

// Estimate is placement p's cost at step s, from the IR r forms of model f:
// each part's kernels formed alone, as a device forms each block it is
// given, priced in the order the step runs them, a run of parts on one
// device sharing its caches. A Kept former prices every placement from one
// forming of each part on each device.
func Estimate(r Former, f composer.Model, s composer.Step, p Placement) (Cost, error) {
	parts, run, devs, err := placed(f, p)
	if err != nil {
		return Cost{}, err
	}
	keys := composer.NewStorageKeys(parts)
	var total Cost
	var errs []error
	var m *costModel
	for i := range run {
		if i == 0 || devs[i] != devs[i-1] {
			m = priced(r, devs[i], s, keys)
		}
		ks, err := r.Kernels(f, run[i:i+1], i, s)
		errs = append(errs, err)
		for _, k := range ks {
			total = total.add(m.cost(k))
		}
	}
	for i := 1; i < len(run); i++ {
		total = total.add(seam(run[i-1].Part, devs[i-1], devs[i], s))
	}
	return total, errors.Join(errs...)
}

// priced is a run of kernels on device d at step s, counted from what r keeps
// where r is a Kept.
func priced(r Former, d Device, s composer.Step, keys composer.StorageKeys) *costModel {
	m := &costModel{d: d, s: s, keys: keys}
	m.kept, _ = r.(*Kept)
	return m
}

// Issued is the instructions of each class kernel k issues at step s on
// device d, as the estimator counts them: the units the estimate weighs a
// class's rate in.
func Issued(k *composer.Kernel, s composer.Step, d Device) [NumClasses]int64 {
	m := costModel{d: d, s: s}
	return m.cost(k).Issued
}

// CallIssued is the instructions one call of host kernel k issues at step
// s on device d, as Issued counts a launch's: the launch's over its calls.
func CallIssued(k *composer.Kernel, s composer.Step, d composer.Device) int64 {
	m := costModel{d: Device{Device: d}, s: s}
	kc := m.count(k)
	var n int64
	for _, x := range kc.issued {
		n += x
	}
	return n / int64(max(1, kc.e.elements()))
}

// placed is model f's parts on placement p: each part's plan for the
// composer, and the device it is priced on.
func placed(f composer.Model, p Placement) ([]composer.Part, []composer.PartPlan, []Device, error) {
	parts, err := composer.Front(f, false)
	if err != nil {
		return nil, nil, nil, err
	}
	run := make([]composer.PartPlan, len(parts))
	devs := make([]Device, len(parts))
	for i, part := range parts {
		devs[i] = p(part)
		run[i] = composer.PartPlan{Part: part, Device: devs[i].Device}
	}
	return parts, run, devs, nil
}

// CodeCost is one call's estimate at a step, beside the call and what the
// estimate assumed of it: the words it passes by value, by field, and for
// each word that holds an address the bytes the call reaches past it; and
// for each of the code's bindings, the bytes it reaches and its constants.
// Storage is, by field, the storage an address word points into: one
// operand for every value the estimate takes as one buffer, a block's
// residual the one the block before it wrote.
type CodeCost struct {
	Code    composer.Code
	Part    int
	Device  Device
	Cost    Cost
	Values  map[int]uint64
	Reach   map[int]int64
	Storage map[int]composer.Operand
	Binds   []BindCost
}

// BindCost is what the estimate of a code assumed of one of its bindings:
// the storage it is, the bytes the code reaches in it, and the constants it
// holds, where it is a block of them.
type BindCost struct {
	Storage composer.Operand
	Reach   int64
	Words   []uint32
}

// EstimateCodes is each call's estimate when placement p runs at step s,
// in the order the step makes them: where steady is set, in the steady
// state of decoding, the caches as a step before this one left them; else
// with nothing the step reads in any cache, as after reads of more than
// the caches hold.
func EstimateCodes(r Composer, f composer.Model, s composer.Step, p Placement, steady bool) ([]CodeCost, error) {
	parts, run, devs, err := placed(f, p)
	if err != nil {
		return nil, err
	}
	var out []CodeCost
	var errs []error
	for i := 0; i < len(run); {
		j := i + 1
		for j < len(run) && devs[j] == devs[i] {
			j++
		}
		d := devs[i]
		ks, err := r.Kernels(f, run[i:j], i, s)
		errs = append(errs, err)
		m := priced(r, d, s, composer.NewStorageKeys(parts))
		for _, k := range ks {
			if steady {
				m.cost(k)
			}
		}
		for _, k := range ks {
			c := m.cost(k)
			codes, err := r.Lower([]*composer.Kernel{k}, d.Device)
			if err != nil || len(codes) != 1 {
				errs = append(errs, err)
				continue
			}
			e := estimator{k: k, s: s, slots: d.Slots, trips: map[int]float64{}, homes: k.Homes()}
			cc := CodeCost{Code: codes[0].Code, Part: k.Of, Device: d, Cost: c, Values: map[int]uint64{}, Reach: map[int]int64{}, Storage: map[int]composer.Operand{}}
			// A GPU code binds the buffers it reaches, in their order.
			var reached []bool
			if codes[0].Code.Lowered.GPU != nil {
				reached = k.BufsReached()
			}
			for b, buf := range k.Bufs {
				if buf.Kind == composer.BufShared || reached != nil && !reached[b] {
					continue
				}
				n := int64(composer.ElemBytes(buf))
				for _, x := range buf.Shape {
					n *= int64(x)
				}
				if buf.Shape == nil {
					n = 0
				}
				cc.Binds = append(cc.Binds, BindCost{Storage: m.keys.Key(buf.Operand), Reach: max(m.reach[b], n, int64(4*len(buf.Words))), Words: buf.Words})
			}
			for _, a := range k.Args {
				switch {
				case a.Buf < 0:
					if v, ok := e.eval(a.Node-1, 0); ok {
						cc.Values[a.Field] = uint64(v)
					}
				case k.Bufs[a.Buf].Word > 0:
					w := 0.0
					if off := k.Bufs[a.Buf].Offset; off > 0 {
						if v, ok := e.eval(off-1, 0); ok {
							w = v
						}
					}
					if v, ok := composer.StepWord(k.Bufs[a.Buf].Operand, int(w), s); ok {
						cc.Values[a.Field] = uint64(v)
					}
				default:
					cc.Reach[a.Field] = max(cc.Reach[a.Field], m.reach[a.Buf])
					cc.Storage[a.Field] = m.keys.Key(k.Bufs[a.Buf].Operand)
				}
			}
			out = append(out, cc)
		}
		i = j
	}
	return out, errors.Join(errs...)
}

// seam is what carrying part a's boundary value to the next part costs,
// a on device da and the next on db, where the two devices differ.
func seam(a composer.Part, da, db Device, s composer.Step) Cost {
	if da == db || len(a.Graph.Out) == 0 {
		return Cost{}
	}
	n := int64(4 * s.Rows * a.Graph.Values[a.Graph.Out[0]].Width)
	c := Cost{Carried: n}
	if l := min(da.Link, db.Link); l > 0 {
		c.Seconds = float64(n) / l
	}
	return c
}

// Suggest is plan mode: a placement over devices at step s, each part on
// the device that makes the model's estimate least, the seams' transfers
// counted.
func Suggest(r Former, f composer.Model, s composer.Step, devices []Device) (Placement, Cost, error) {
	if len(devices) == 0 {
		return nil, Cost{}, fmt.Errorf("cost: no device to place on")
	}
	parts, err := composer.Front(f, false)
	if err != nil {
		return nil, Cost{}, err
	}
	n, m := len(parts), len(devices)
	keys := composer.NewStorageKeys(parts)
	own := make([][]Cost, n)
	for i, part := range parts {
		own[i] = make([]Cost, m)
		for j, d := range devices {
			ks, err := r.Kernels(f, []composer.PartPlan{{Part: part, Device: d.Device}}, i, s)
			if err != nil {
				own[i][j] = Cost{Seconds: 1e30}
				continue
			}
			m := priced(r, d, s, keys)
			for _, k := range ks {
				own[i][j] = own[i][j].add(m.cost(k))
			}
		}
	}
	best := make([][]Cost, n)
	from := make([][]int, n)
	for i := range best {
		best[i], from[i] = make([]Cost, m), make([]int, m)
		for j := range devices {
			if i == 0 {
				best[i][j] = own[i][j]
				continue
			}
			from[i][j] = -1
			for q := range devices {
				c := best[i-1][q].add(seam(parts[i-1], devices[q], devices[j], s)).add(own[i][j])
				if from[i][j] < 0 || c.Seconds < best[i][j].Seconds {
					best[i][j], from[i][j] = c, q
				}
			}
		}
	}
	end := 0
	for j := range devices {
		if best[n-1][j].Seconds < best[n-1][end].Seconds {
			end = j
		}
	}
	pick := make([]int, n)
	pick[n-1] = end
	for i := n - 1; i > 0; i-- {
		pick[i-1] = from[i][pick[i]]
	}
	place := func(pick []int) Placement {
		at := map[[2]int]Device{}
		for i, part := range parts {
			at[[2]int{int(part.Kind), part.Block}] = devices[pick[i]]
		}
		return func(p composer.Part) Device { return at[[2]int{int(p.Kind), p.Block}] }
	}
	// The search prices each part alone, but a run of parts on one device
	// shares what the parts alone do not: a value read from the cache it
	// was written to. So the pick is held, priced as whole runs, against
	// each device alone and against each of its runs moved whole onto a
	// neighbour's device.
	c := best[n-1][end]
	if e, err := Estimate(r, f, s, place(pick)); err == nil {
		c = e
	}
	for better := true; better; {
		better = false
		for _, q := range neighbours(pick, m) {
			if e, err := Estimate(r, f, s, place(q)); err == nil && e.Seconds < c.Seconds {
				pick, c, better = q, e, true
			}
		}
	}
	return place(pick), c, nil
}

// neighbours is each placement over m devices that puts every part on one
// device, and each that moves one run of pick, its parts on one device,
// onto the device of the run before or after it.
func neighbours(pick []int, m int) [][]int {
	var out [][]int
	with := func(lo, hi, d int) {
		q := slices.Clone(pick)
		for i := lo; i < hi; i++ {
			q[i] = d
		}
		if !slices.Equal(q, pick) {
			out = append(out, q)
		}
	}
	for d := range m {
		with(0, len(pick), d)
	}
	for lo := 0; lo < len(pick); {
		hi := lo + 1
		for hi < len(pick) && pick[hi] == pick[lo] {
			hi++
		}
		if lo > 0 {
			with(lo, hi, pick[lo-1])
		}
		if hi < len(pick) {
			with(lo, hi, pick[hi])
		}
		lo = hi
	}
	return out
}
