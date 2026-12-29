package composer

import (
	"cmp"
	"errors"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/jitllm/jitllm/composer/x86"
)

// Pass is one optimization: IR in, rewritten IR out. It decides from the
// IR's shape and structure and the device, never from names.
type Pass interface {
	Name() string
	Apply(ks []*Kernel, d Device) ([]*Kernel, error)
}

// Profile is a device's choices: what its parts' decompositions carry, and
// its passes in order, any of them turned off by name.
type Profile struct {
	Int8 *Int8Form
	// ScanLoops steps a scan's state row in memory, its components loops
	// (generateScanLoops), where a device's element is one thread.
	ScanLoops bool
	// ByteTable is a device whose lowering looks each byte of a word up in
	// a sixteen-byte table at once (OpBytes): a byte shuffle's.
	ByteTable bool
	Passes    []Pass
	Off       map[string]bool
	// Narrow, where set, is the passes of a device whose stated ISA holds
	// Floor's bits and lacks any of Wide's: on x86, a host at the SSE tier
	// without AVX2, FMA and F16C forms its kernels four floats a vector. An
	// arm64 states neither.
	Narrow      []Pass
	Wide, Floor uint64
	// Serial has every pass walk its kernels one at a time, where those
	// that read nothing across kernels walk them side by side
	// (eachKernelPar): the same kernels either way.
	Serial bool
	// resumed is the passes from Induction on (fromInduction): its kernels
	// were set up by the half before, which counted saw first.
	resumed bool
}

// on is the profile p forms by on device d.
func (p Profile) on(d Device) Profile {
	if p.narrows(d) {
		p.Passes, p.Narrow = p.Narrow, nil
	}
	return p
}

// fromInduction is p's passes before its Induction and from it on, each
// half a profile of its own, where every pass from Induction on walks a
// kernel alone (KernelPass): the two halves run in turn form what p forms,
// and a kernel's half from Induction on can be walked again by itself.
func (p Profile) fromInduction() (head, tail Profile, ok bool) {
	at := slices.IndexFunc(p.Passes, func(ps Pass) bool {
		_, ok := ps.(Induction)
		return ok
	})
	if at < 0 {
		return p, Profile{}, false
	}
	for _, ps := range p.Passes[at:] {
		if _, ok := ps.(KernelPass); !ok {
			return p, Profile{}, false
		}
	}
	head, tail = p, p
	head.Passes, tail.Passes = p.Passes[:at:at], p.Passes[at:]
	head.Narrow, tail.Narrow = nil, nil
	tail.resumed = true
	return head, tail, true
}

// clone is p holding none of its passes, switches or int8 form with
// another profile.
func (p Profile) clone() Profile {
	p.Passes = slices.Clone(p.Passes)
	p.Narrow = slices.Clone(p.Narrow)
	p.Off = maps.Clone(p.Off)
	if p.Int8 != nil {
		f := *p.Int8
		p.Int8 = &f
	}
	return p
}

// eachPass is p with f applied to every pass of BOTH its lists. A profile
// holds the wide passes and the narrow ones, and `on` swaps them for the
// host's tier, so a modifier that rewrites one list alone is silently
// ignored on the other tier's host -- a knob a gate pins and a narrow host
// never takes.
func (p Profile) eachPass(f func(Pass) Pass) Profile {
	p.Passes, p.Narrow = slices.Clone(p.Passes), slices.Clone(p.Narrow)
	for _, ps := range [][]Pass{p.Passes, p.Narrow} {
		for i, x := range ps {
			ps[i] = f(x)
		}
	}
	return p
}

// withoutPasses is p holding no pass drop reports, in both its lists; see
// eachPass.
func (p Profile) withoutPasses(drop func(Pass) bool) Profile {
	p.Passes = slices.DeleteFunc(slices.Clone(p.Passes), drop)
	if p.Narrow != nil {
		p.Narrow = slices.DeleteFunc(slices.Clone(p.Narrow), drop)
	}
	return p
}

// narrows reports whether p forms device d's kernels from its narrow passes.
func (p Profile) narrows(d Device) bool {
	return p.Narrow != nil && d.ISA&p.Floor == p.Floor && d.ISA&p.Wide != p.Wide
}

// NarrowsCPU reports whether the composer forms CPU device d's kernels from
// its narrow passes: an x86 host without AVX2, FMA and F16C, whose binary16
// conversions are software. An arm64 states neither set and never does.
func NarrowsCPU(d Device) bool { return cpuProfile().narrows(d) }

// Int8Form is the int8 form a device keeps of a block's contraction inputs
// produced by a row's op: windows of Window by an exact scale amax/127,
// codes rounded half away from zero packed Word to a word, the codes' sums
// a Sums: the scale and its inverse divisions where the device's are exact
// (Device.ExactDiv), made exact in integers where they are not.
// UnsignedDot is the instruction sets (Device.ISA's bits) under which the
// device's byte dot reads one operand's bytes unsigned and sums them
// without saturating (OpDot4U), 0 for none: a signed weight's dot is there
// its bytes offset by 128, less 128 times the input codes' sum.
type Int8Form struct {
	Window, Word, Sums int
	UnsignedDot        uint64
	// Slot, where set, is the elements one scale word covers under a wider
	// window, the window's scale stored once a slot (Context.slot).
	Slot int
	// SumCodes runs the codes map a Sums of a window a row and sums the
	// Sums straight from the codes, with no word sums between.
	SumCodes bool
}

// run applies p's passes to ks in order.
func (p Profile) run(ks []*Kernel, d Device) ([]*Kernel, error) { return p.counted(ks, d, nil, nil) }

// side is how a pass walks its kernels: one at a time where serial (the
// profile's Serial), else side by side on what fan grants, each walk side
// by side counted into fanned where it is set. The zero side walks side by
// side on GOMAXPROCS and counts nothing.
type side struct {
	serial bool
	fanned *atomic.Int64
	fan    Fan
}

// sidePass is a pass that is not a KernelPass and walks its kernels side by
// side (eachKernelPar): counted hands it the run's side, where its Apply
// walks on the zero one.
type sidePass interface {
	Pass
	applySide(ks []*Kernel, d Device, s side) ([]*Kernel, error)
}

// setUp marks ks for p's passes before the first: unvectored where p turns
// Vectorize off.
func (p Profile) setUp(ks []*Kernel, d Device) {
	if p.Off[Vectorize{}.Name()] {
		// No loop across lanes: the form the registers' refusal leaves.
		for _, k := range ks {
			k.Unvector = true
		}
	}
	// Every pass reads which words a vector register holds (VectorWords),
	// so an unvectored kernel's general-register words are its from the
	// first pass, not only the binding's.
	for _, k := range ks {
		k.BitsGPR = k.Unvector && d.ISA&uint64(x86.ISASSE2) != 0
	}
}

// counted is run with each pass's time counted into c, its walks side by
// side on what fan grants.
func (p Profile) counted(ks []*Kernel, d Device, c *formCache, fan Fan) ([]*Kernel, error) {
	s := side{serial: p.Serial, fanned: c.fannedCount(), fan: fan}
	if !p.resumed {
		p.setUp(ks, d)
	}
	for i := 0; i < len(p.Passes); {
		ps := p.Passes[i]
		if p.Off[ps.Name()] {
			i++
			continue
		}
		if _, ok := ps.(KernelPass); ok {
			var run []KernelPass
			for ; i < len(p.Passes); i++ {
				kp, ok := p.Passes[i].(KernelPass)
				if !ok {
					break
				}
				if !p.Off[kp.Name()] {
					run = append(run, kp)
				}
			}
			out, err := walkKernels(run, ks, d, c, s)
			if err != nil {
				return nil, err
			}
			ks = out
			continue
		}
		i++
		t0 := time.Now()
		var out []*Kernel
		var err error
		if sp, ok := ps.(sidePass); ok {
			out, err = sp.applySide(ks, d, s)
		} else {
			out, err = ps.Apply(ks, d)
		}
		c.clock(ps.Name(), time.Since(t0))
		if err != nil {
			return nil, fmt.Errorf("jit: pass %s: %w", ps.Name(), err)
		}
		ks = out
	}
	return ks, nil
}

// KernelPass is a pass whose rewrite of each kernel reads that kernel and
// the device alone: the kernels k becomes and whether the pass is recorded
// on them, as eachKernel takes them, or nil and false where it leaves k
// standing, changed in place or not. A run of such passes in a profile walks
// each kernel through every one of them before the next kernel
// (walkKernels).
type KernelPass interface {
	Pass
	Kernel(k *Kernel, d Device) ([]*Kernel, bool, error)
}

// applyKernels is p over ks: a run of one pass.
func applyKernels(p KernelPass, ks []*Kernel, d Device) ([]*Kernel, error) {
	out, _, err := walkKernelRun([]KernelPass{p}, ks, d, nil, side{})
	return out, err
}

// walkKernels is run over ks, an error named by the pass it came from.
func walkKernels(run []KernelPass, ks []*Kernel, d Device, c *formCache, s side) ([]*Kernel, error) {
	out, at, err := walkKernelRun(run, ks, d, c, s)
	if err != nil {
		return nil, fmt.Errorf("jit: pass %s: %w", run[at].Name(), err)
	}
	return out, nil
}

// walked is one kernel's walk through a run: the kernels it became, or the
// first pass that refused any of them and its errors in their order.
type walked struct {
	out  []*Kernel
	at   int
	errs []error
	took []time.Duration
	// settled is the Simplify passes the walk left out (walkKernel).
	settled int
}

// walkKernelRun is run over ks: each kernel walked through every pass of the
// run in turn, the kernels it becomes taken by the next, the walks side by
// side unless s is serial and their kernels kept in order. The
// kernels are the same as each pass over every kernel in turn gives (each
// pass reads its kernel alone), and so is the error: the earliest pass any
// kernel was refused at (at), its first error in the kernels' order, or
// where every one is register pressure (Regs), one refusal of all of them.
func walkKernelRun(run []KernelPass, ks []*Kernel, d Device, c *formCache, s side) (out []*Kernel, at int, err error) {
	if len(run) == 0 {
		return ks, 0, nil
	}
	rs := make([]walked, len(ks))
	t0 := time.Now()
	var memo *walkMemo
	var runWords keyWords
	if c != nil {
		memo = c.memo.Load()
	}
	if memo != nil && (runWords.walk(reflect.ValueOf(&run).Elem()) != nil || runWords.walk(reflect.ValueOf(d)) != nil) {
		memo = nil
	}
	// walk is kernel i's walk, w and b a walker's scratch for its words and
	// its bytes.
	walk := func(i int, w []uint64, b []byte) ([]uint64, []byte) {
		if memo == nil {
			rs[i] = walkKernel(run, ks[i], d)
			return w, b
		}
		s := memo.standIns(ks[i])
		w = memo.plan.put(append(w[:0], runWords...), unsafe.Pointer(ks[i]), s)
		e, mine := memo.claim(w)
		switch {
		case mine:
			k := ks[i]
			if s != nil {
				k, b = memo.standIn(ks[i], s, b)
			}
			held := len(k.Passes)
			r := walkKernel(run, k, d)
			b = memo.keep(e, held, r, s, b)
			c.walks.Add(1)
			rs[i] = s.restore(r)
		default:
			rs[i] = s.restore(memo.replay(e, ks[i], len(run)))
			c.replays.Add(1)
			if !s.same(e.by) {
				c.stood.Add(1)
			}
		}
		return w, b
	}
	if len(ks) < 2 || s.serial {
		var w []uint64
		var b []byte
		for i := range ks {
			w, b = walk(i, w, b)
		}
	} else {
		s.fan.Each(len(ks), func(take func() (int, bool)) {
			var w []uint64
			var b []byte
			for i, ok := take(); ok; i, ok = take() {
				w, b = walk(i, w, b)
			}
		})
		if s.fanned != nil {
			s.fanned.Add(1)
		}
	}
	wall := time.Since(t0)
	at = len(run)
	took := make([]time.Duration, len(run))
	var walking time.Duration
	settled := 0
	for _, r := range rs {
		at = min(at, r.at)
		for j, t := range r.took {
			took[j] += t
			walking += t
		}
		settled += r.settled
	}
	if c != nil {
		c.settled.Add(int64(settled))
	}
	// The walks run side by side, so their times sum past the run's: each
	// pass is charged its share of the run's time, as a pass over every
	// kernel at once is charged its own (pass times are the form's time,
	// where it went).
	for j, t := range took {
		if walking > 0 {
			c.clock(run[j].Name(), time.Duration(float64(wall)*float64(t)/float64(walking)))
		}
	}
	if at < len(run) {
		var first error
		var pressure *PressureError
		for _, r := range rs {
			if r.at != at {
				continue
			}
			for _, err := range r.errs {
				var pe *PressureError
				if !errors.As(err, &pe) || pe != err {
					first = cmp.Or(first, err)
					continue
				}
				if pressure == nil {
					pressure = pe
				} else {
					pressure = pressure.join(pe)
				}
			}
		}
		if first == nil {
			first = pressure
		}
		return nil, at, first
	}
	n := 0
	for _, r := range rs {
		n += len(r.out)
	}
	out = make([]*Kernel, 0, n)
	for _, r := range rs {
		out = append(out, r.out...)
	}
	return out, 0, nil
}

// walkKernel is k walked through run: at each pass every kernel k has become
// so far in turn, a pass that changes one recorded on what it becomes.
func walkKernel(run []KernelPass, k *Kernel, d Device) walked {
	w := walked{at: len(run), took: make([]time.Duration, len(run))}
	cur := []*Kernel{k}
	// settled[i] is the Simplify cur[i] is as it leaves a kernel, where one
	// made it or found nothing to change in it and no pass changed it since:
	// that Simplify again changes nothing, so it is left out.
	settled := []*Simplify{nil}
	for j, p := range run {
		t0 := time.Now()
		sp, simplify := p.(Simplify)
		next := make([]*Kernel, 0, len(cur))
		nextSettled := make([]*Simplify, 0, len(cur))
		for i, x := range cur {
			if simplify && settled[i] != nil && *settled[i] == sp {
				w.settled++
				next, nextSettled = append(next, x), append(nextSettled, settled[i])
				continue
			}
			ns, changed, err := p.Kernel(x, d)
			if err != nil {
				w.errs = append(w.errs, err)
				continue
			}
			by := settled[i]
			if simplify {
				by = &sp
			}
			if !changed {
				next, nextSettled = append(next, x), append(nextSettled, by)
				continue
			}
			if !simplify {
				by = nil
			}
			for _, n := range ns {
				// n may be x itself.
				ps := make([]string, len(x.Passes)+1)
				ps[copy(ps, x.Passes)] = p.Name()
				n.Passes = ps
				n.compact()
				nextSettled = append(nextSettled, by)
			}
			next = append(next, ns...)
		}
		w.took[j] = time.Since(t0)
		if len(w.errs) > 0 {
			w.at = j
			return w
		}
		cur, settled = next, nextSettled
	}
	w.out = cur
	return w
}

// eachKernelPar is eachKernel for a pass whose f reads nothing across kernels
// and writes only the kernel it forms: the kernels run side by side on as
// many goroutines as the process runs threads, their results taken in the
// kernels' order, so the same kernels and the first error come out as one
// at a time gives. A serial side runs them one at a time.
func eachKernelPar(name string, ks []*Kernel, s side, f func(k *Kernel) ([]*Kernel, bool, error)) ([]*Kernel, error) {
	if len(ks) < 2 || s.serial {
		return eachKernel(name, ks, f)
	}
	type result struct {
		ns      []*Kernel
		changed bool
		err     error
	}
	rs := make([]result, len(ks))
	s.fan.Each(len(ks), func(take func() (int, bool)) {
		for i, ok := take(); ok; i, ok = take() {
			rs[i].ns, rs[i].changed, rs[i].err = f(ks[i])
		}
	})
	if s.fanned != nil {
		s.fanned.Add(1)
	}
	at := 0
	return eachKernel(name, ks, func(k *Kernel) ([]*Kernel, bool, error) {
		r := rs[at]
		at++
		return r.ns, r.changed, r.err
	})
}

// eachKernel applies f to every kernel, recording the pass on those f
// changes. The kernels are the form's own, generated for this run of the
// passes and handed from one to the next, so a pass that changes every kernel
// it takes may change it where it stands and return it; one that may change
// nothing returns nil, false and leaves the kernel as it found it.
func eachKernel(name string, ks []*Kernel, f func(k *Kernel) ([]*Kernel, bool, error)) ([]*Kernel, error) {
	out := make([]*Kernel, 0, len(ks))
	for _, k := range ks {
		ns, changed, err := f(k)
		if err != nil {
			return nil, err
		}
		if !changed {
			out = append(out, k)
			continue
		}
		for _, n := range ns {
			n.Passes = append(append([]string(nil), k.Passes...), name)
			n.compact()
		}
		out = append(out, ns...)
	}
	return out, nil
}
