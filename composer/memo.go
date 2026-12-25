package composer

import (
	"fmt"
	"hash/maphash"
	"reflect"
	"slices"
	"sync"
	"time"
	"unsafe"
)

// walkMemo is what each run of kernel passes made of a kernel, held while
// formations are in flight (formCache.memo): a kernel that enters a run as
// another one entered it, field for field and with the same passes on its
// record (a pass reads the record: Kernel.streamed), on the same device,
// becomes what that one became, without the passes walking it again. A
// registry's forms meet the same kernels where a refused split forms its
// request again and where two requests share a part (the sampler's heads).
type walkMemo struct {
	plan  *wordPlan
	seeds [2]maphash.Seed
	mu    sync.Mutex
	m     map[[2]uint64]*memoWalk
}

// memoWalk is one kernel's walk through a run, ready once done is closed: a
// copy of each kernel it became and the passes recorded on it in the run,
// or the pass the run refused it at and why.
type memoWalk struct {
	done  chan struct{}
	out   []*Kernel
	added [][]string
	at    int
	errs  []error
}

func newWalkMemo() (*walkMemo, error) {
	plan, err := planWords(reflect.TypeFor[Kernel](), map[reflect.Type]*wordPlan{}, map[string]bool{"vwords": true, "serial": true, "fanned": true})
	if err != nil {
		return nil, err
	}
	return &walkMemo{plan: plan, seeds: [2]maphash.Seed{maphash.MakeSeed(), maphash.MakeSeed()}, m: map[[2]uint64]*memoWalk{}}, nil
}

// claim is the walk of the kernel whose words (the run's, then the
// kernel's) are w: one another caller is making or made, or a new one this
// caller makes (mine), every other caller of the same words waiting for it.
// The words are held by their hash, 128 bits.
func (m *walkMemo) claim(w []uint64) (e *memoWalk, mine bool) {
	b := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(w))), len(w)*8)
	key := [2]uint64{maphash.Bytes(m.seeds[0], b), maphash.Bytes(m.seeds[1], b)}
	m.mu.Lock()
	defer m.mu.Unlock()
	if e, ok := m.m[key]; ok {
		return e, false
	}
	e = &memoWalk{done: make(chan struct{}), at: -1}
	m.m[key] = e
	return e, true
}

// keep holds r, the walk of a kernel that held passes on its record as it
// entered the run, for every later kernel that enters the run as it did. The
// count is taken before the walk: a pass that rewrites its kernel in place
// (Threads) records itself on the kernel that entered.
func (e *memoWalk) keep(held int, r walked) {
	defer close(e.done)
	e.at, e.errs = r.at, r.errs
	for _, o := range r.out {
		e.out = append(e.out, o.clone())
		e.added = append(e.added, slices.Clone(o.Passes[held:]))
	}
}

// replay is the walk e holds, of a kernel k is a copy of: a copy of each
// kernel it became, recorded as k's history and the run's passes.
func (e *memoWalk) replay(k *Kernel, n int) walked {
	<-e.done
	r := walked{at: e.at, errs: e.errs, took: make([]time.Duration, n)}
	for i, o := range e.out {
		c := o.clone()
		c.Passes = append(slices.Clone(k.Passes), e.added[i]...)
		c.serial, c.fanned = k.serial, k.fanned
		r.out = append(r.out, c)
	}
	return r
}

// wordPlan is how a type's value becomes words: every field, unexported ones
// too, read where it lies, so two values with equal fields have equal words.
type wordPlan struct{ ops []wordOp }

type wordOp struct {
	kind wordKind
	off  uintptr
	// size is a slice's element size; elem the plan of a slice's or a
	// pointer's element.
	size uintptr
	elem *wordPlan
}

type wordKind uint8

const (
	word8 wordKind = iota
	word16
	word32
	word64
	wordString
	wordSlice
	wordPointer
)

// planWords is t's plan, skipping the fields of t named in skip; plans holds
// the plans made so far, so a type that holds itself is planned once.
func planWords(t reflect.Type, plans map[reflect.Type]*wordPlan, skip map[string]bool) (*wordPlan, error) {
	if p, ok := plans[t]; ok {
		return p, nil
	}
	p := &wordPlan{}
	plans[t] = p
	if err := p.add(t, 0, plans, skip); err != nil {
		return nil, err
	}
	return p, nil
}

func (p *wordPlan) add(t reflect.Type, off uintptr, plans map[reflect.Type]*wordPlan, skip map[string]bool) error {
	switch t.Kind() {
	case reflect.Bool, reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr,
		reflect.Float32, reflect.Float64:
		var kind wordKind
		switch t.Size() {
		case 1:
			kind = word8
		case 2:
			kind = word16
		case 4:
			kind = word32
		case 8:
			kind = word64
		default:
			return fmt.Errorf("jit: a kernel's %s is %d bytes", t, t.Size())
		}
		p.ops = append(p.ops, wordOp{kind: kind, off: off})
	case reflect.String:
		p.ops = append(p.ops, wordOp{kind: wordString, off: off})
	case reflect.Slice, reflect.Pointer:
		e, err := planWords(t.Elem(), plans, nil)
		if err != nil {
			return err
		}
		kind := wordPointer
		if t.Kind() == reflect.Slice {
			kind = wordSlice
		}
		p.ops = append(p.ops, wordOp{kind: kind, off: off, size: t.Elem().Size(), elem: e})
	case reflect.Array:
		for i := range t.Len() {
			if err := p.add(t.Elem(), off+uintptr(i)*t.Elem().Size(), plans, nil); err != nil {
				return err
			}
		}
	case reflect.Struct:
		for i := range t.NumField() {
			f := t.Field(i)
			if skip[f.Name] {
				continue
			}
			if err := p.add(f.Type, off+f.Offset, plans, nil); err != nil {
				return err
			}
		}
	default:
		return fmt.Errorf("jit: a kernel's %s (%s) has no words", t, t.Kind())
	}
	return nil
}

// put appends the words of the value at v to w: a scalar its bits, a string
// its length and bytes, a slice its length, whether it is nil and its
// elements, a pointer whether it is nil and what it points at.
func (p *wordPlan) put(w []uint64, v unsafe.Pointer) []uint64 {
	for i := range p.ops {
		o := &p.ops[i]
		at := unsafe.Add(v, o.off)
		switch o.kind {
		case word8:
			w = append(w, uint64(*(*uint8)(at)))
		case word16:
			w = append(w, uint64(*(*uint16)(at)))
		case word32:
			w = append(w, uint64(*(*uint32)(at)))
		case word64:
			w = append(w, *(*uint64)(at))
		case wordString:
			s := *(*string)(at)
			w = append(w, uint64(len(s)))
			var x uint64
			for j := range len(s) {
				x |= uint64(s[j]) << (8 * (j % 8))
				if j%8 == 7 {
					w, x = append(w, x), 0
				}
			}
			if len(s)%8 != 0 {
				w = append(w, x)
			}
		case wordSlice:
			s := (*sliceWords)(at)
			w = append(w, uint64(s.n)<<1|b2u(s.data == nil))
			for j := range s.n {
				w = o.elem.put(w, unsafe.Add(s.data, uintptr(j)*o.size))
			}
		case wordPointer:
			e := *(*unsafe.Pointer)(at)
			w = append(w, b2u(e != nil))
			if e != nil {
				w = o.elem.put(w, e)
			}
		}
	}
	return w
}

// sliceWords is a slice's header as the runtime lays it out.
type sliceWords struct {
	data unsafe.Pointer
	n    int
	c    int
}
