package composer

import (
	varint "encoding/binary"
	"fmt"
	"hash/maphash"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unsafe"

	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/offheap"
)

// walkMemo is what each run of kernel passes made of a kernel, held while
// formations are in flight (formCache.memo): a kernel that enters a run as
// another one entered it, field for field and with the same passes on its
// record (a pass reads the record: Kernel.streamed), on the same device,
// becomes what that one became, without the passes walking it again. A
// registry's forms meet the same kernels where a refused split forms its
// request again and where two requests share a part (the sampler's heads).
//
// Field for field but its names and its graph values: a kernel walks a run
// as its stand-in (standIn), each name and each value numbered in its order
// among the kernel's own, and what the walk makes of it is its kernels with
// the names and values put back (standIns.restore). A pass reads a name or
// a value only to tell it from another, and to name what it makes after it,
// so kernels alike but in what they read and write -- one sampler's softmax
// and another's, a block's and the next block's -- take one walk.
//
// The kernels it holds are their bytes (wordPlan.write) in memory off the Go
// heap (heldBytes): on the heap they were live for the whole burst, the load's
// collector goal grew by a multiple of them, and the runtime returned that
// heap to the system a page at a time under the decode that followed, every
// page interrupting every worker. Off the heap they leave the goal alone and
// go back at once, when the burst ends (drop).
type walkMemo struct {
	plan  *wordPlan
	bytes *wordPlan
	seeds [2]maphash.Seed
	mu    sync.Mutex
	m     map[[2]uint64]*memoWalk
	held  heldBytes
	strs  stringTable
}

// memoWalk is one kernel's walk through a run, ready once done is closed: the
// bytes of each kernel it became and the passes recorded on it in the run,
// or the pass the run refused it at and why.
type memoWalk struct {
	done  chan struct{}
	out   [][]byte
	added [][]string
	at    int
	errs  []error
	// own is a refusal of stand-ins: each kernel that enters as they did
	// walks itself, for its refusal to name it. by is what the walker's
	// stand-ins stood for.
	own bool
	by  *standIns
}

func newWalkMemo() (*walkMemo, error) {
	skip := map[string]bool{"vwords": true, "serial": true, "fanned": true}
	plan, err := planWords(reflect.TypeFor[Kernel](), map[reflect.Type]*wordPlan{}, skip)
	if err != nil {
		return nil, err
	}
	// A replay's record is the kernel's own and the run's (replay), so the
	// bytes leave the record out.
	skip["Passes"] = true
	bytes, err := planWords(reflect.TypeFor[Kernel](), map[reflect.Type]*wordPlan{}, skip)
	if err != nil {
		return nil, err
	}
	return &walkMemo{plan: plan, bytes: bytes, seeds: [2]maphash.Seed{maphash.MakeSeed(), maphash.MakeSeed()}, m: map[[2]uint64]*memoWalk{}}, nil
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

// keep holds r in e, the walk of a kernel that held passes on its record as
// it entered the run, for every later kernel that enters the run as it did;
// b is scratch for the bytes, returned for the next. The count is taken
// before the walk: a pass that rewrites its kernel in place (Threads)
// records itself on the kernel that entered.
func (m *walkMemo) keep(e *memoWalk, held int, r walked, s *standIns, b []byte) []byte {
	defer close(e.done)
	if s != nil && r.at < len(r.took) {
		e.own = true
		return b
	}
	e.by = s
	e.at, e.errs = r.at, r.errs
	for _, o := range r.out {
		b = m.bytes.write(b[:0], unsafe.Pointer(o), &m.strs)
		e.out = append(e.out, m.held.put(b))
		e.added = append(e.added, slices.Clone(o.Passes[held:]))
	}
	return b
}

// replay is the walk e holds, of a kernel k is a copy of up to its names
// and values: each kernel it became, read back from its bytes, recorded as
// k's history and the run's passes; own where k is to walk itself
// (memoWalk.own).
func (m *walkMemo) replay(e *memoWalk, k *Kernel, n int) (walked, bool) {
	<-e.done
	if e.own {
		return walked{}, true
	}
	r := walked{at: e.at, errs: e.errs, took: make([]time.Duration, n)}
	for i, o := range e.out {
		c := new(Kernel)
		m.bytes.read(o, unsafe.Pointer(c), &m.strs)
		c.Passes = append(slices.Clone(k.Passes), e.added[i]...)
		c.serial, c.fanned = k.serial, k.fanned
		r.out = append(r.out, c)
	}
	return r, false
}

// standIns is what a kernel's stand-in stood for: its graph values and its
// names, each in its order, stand-in i the i-th.
type standIns struct {
	values []graph.ValueID
	names  []string
}

// same reports whether s and o stand for the same names and values.
func (s *standIns) same(o *standIns) bool {
	if s == nil || o == nil {
		return s == o
	}
	return slices.Equal(s.values, o.values) && slices.Equal(s.names, o.names)
}

// standInValue is the first value a stand-in reads, past every graph's.
const standInValue = graph.ValueID(1 << 28)

// standIn is k's stand-in and what it stood for, or k and nil where k has
// no name and reads no value; b is scratch, returned for the next. The
// stand-in is a copy: each value operand's value is standInValue plus its
// place among k's values, and each name, the kernel's and the operands',
// a token of its place among k's names (standInName), so two kernels whose
// names and values fall in the same order have the same stand-in.
func (m *walkMemo) standIn(k *Kernel, b []byte) (*Kernel, *standIns, []byte) {
	var s standIns
	add := func(o *Operand) {
		if o.Kind == OperandValue {
			s.values = append(s.values, o.Value)
		}
		if o.Name != "" {
			s.names = append(s.names, o.Name)
		}
	}
	if k.Name != "" {
		s.names = append(s.names, k.Name)
	}
	k.eachOperand(add)
	if len(s.values) == 0 && len(s.names) == 0 || len(s.names) > 1<<16 {
		return k, nil, b
	}
	slices.Sort(s.values)
	s.values = slices.Compact(s.values)
	slices.Sort(s.names)
	s.names = slices.Compact(s.names)
	b = m.bytes.write(b[:0], unsafe.Pointer(k), nil)
	c := new(Kernel)
	m.bytes.read(b, unsafe.Pointer(c), nil)
	c.Passes = slices.Clone(k.Passes)
	c.serial, c.fanned = k.serial, k.fanned
	token := func(x string) string {
		if x == "" {
			return x
		}
		i, _ := slices.BinarySearch(s.names, x)
		return standInName(i)
	}
	c.Name = token(c.Name)
	c.eachOperand(func(o *Operand) {
		if o.Kind == OperandValue {
			i, _ := slices.BinarySearch(s.values, o.Value)
			o.Value = standInValue + graph.ValueID(i)
		}
		o.Name = token(o.Name)
	})
	return c, &s, b
}

// standInName is the token name i stands for: a byte no name holds, its
// place in four hexadecimal digits, and the byte again.
func standInName(i int) string {
	const hex = "0123456789abcdef"
	return string([]byte{0, hex[i>>12&15], hex[i>>8&15], hex[i>>4&15], hex[i&15], 0})
}

// restore puts back in each kernel r made of a stand-in what s stood for:
// the values, and every token in a name, whole or within one a pass made
// from it. Nothing where s is nil.
func (s *standIns) restore(r walked) walked {
	if s == nil {
		return r
	}
	for _, k := range r.out {
		k.Name = s.name(k.Name)
		k.eachOperand(func(o *Operand) {
			if o.Kind == OperandValue && o.Value >= standInValue && int(o.Value-standInValue) < len(s.values) {
				o.Value = s.values[o.Value-standInValue]
			}
			o.Name = s.name(o.Name)
		})
	}
	return r
}

func (s *standIns) name(x string) string {
	i := strings.IndexByte(x, 0)
	if i < 0 {
		return x
	}
	var b strings.Builder
	for i >= 0 && i+6 <= len(x) && x[i+5] == 0 {
		n, err := strconv.ParseUint(x[i+1:i+5], 16, 16)
		if err != nil || int(n) >= len(s.names) {
			break
		}
		b.WriteString(x[:i])
		b.WriteString(s.names[n])
		x = x[i+6:]
		i = strings.IndexByte(x, 0)
	}
	b.WriteString(x)
	return b.String()
}

// eachOperand calls f on every operand k holds: its buffers', what it
// writes at its points' own places and reaches of, and its running split's
// partition.
func (k *Kernel) eachOperand(f func(o *Operand)) {
	for i := range k.Bufs {
		f(&k.Bufs[i].Operand)
	}
	for i := range k.Own {
		f(&k.Own[i])
	}
	for i := range k.Reach {
		f(&k.Reach[i].Operand)
	}
	if k.Running != nil {
		f(&k.Running.Part)
	}
}

// drop returns the bytes m holds, once no formation can replay a walk.
func (m *walkMemo) drop() { m.held.free() }

// heldBytes is bytes copied into memory mapped off the Go heap, in chunks
// handed out in turn.
type heldBytes struct {
	mu     sync.Mutex
	chunks [][]byte
	mapped []bool
	at     int
}

// heldChunk is the bytes a mapping holds, a larger copy taking one of its
// own.
const heldChunk = 64 << 20

// put is a copy of b, held until free.
func (h *heldBytes) put(b []byte) []byte {
	h.mu.Lock()
	defer h.mu.Unlock()
	if n := len(h.chunks); n == 0 || len(h.chunks[n-1])-h.at < len(b) {
		size := max(heldChunk, len(b))
		c, mapped, err := offheap.MapOffHeap(size)
		if err != nil {
			c, mapped = make([]byte, size), false
		}
		h.chunks, h.mapped, h.at = append(h.chunks, c), append(h.mapped, mapped), 0
	}
	c := h.chunks[len(h.chunks)-1][h.at : h.at+len(b) : h.at+len(b)]
	copy(c, b)
	h.at += len(b)
	return c
}

// free unmaps every chunk.
func (h *heldBytes) free() {
	h.mu.Lock()
	defer h.mu.Unlock()
	for i, c := range h.chunks {
		if h.mapped[i] {
			offheap.UnmapOffHeap(c)
		}
	}
	h.chunks, h.mapped, h.at = nil, nil, 0
}

// stringTable numbers the strings a memo's bytes hold, each once: a string's
// bytes are its number, and reading one back makes no string.
type stringTable struct {
	mu  sync.RWMutex
	ids map[string]uint32
	// strs is the strings by number, in chunks that never move, so a reader
	// that was handed a number reads its string under no lock: the number
	// reached it through the walk's done, after the string was stored.
	strs [1 << 12]*[1 << 10]string
	n    int
}

func (t *stringTable) id(s string) uint32 {
	t.mu.RLock()
	i, ok := t.ids[s]
	t.mu.RUnlock()
	if ok {
		return i
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if i, ok := t.ids[s]; ok {
		return i
	}
	c := t.n >> 10
	if c >= len(t.strs) {
		// A table this full numbers no more: the string is its bytes.
		return ^uint32(0)
	}
	if t.strs[c] == nil {
		t.strs[c] = new([1 << 10]string)
	}
	t.strs[c][t.n&(1<<10-1)] = s
	if t.ids == nil {
		t.ids = map[string]uint32{}
	}
	i = uint32(t.n)
	t.ids[s] = i
	t.n++
	return i
}

func (t *stringTable) at(i uint32) string { return t.strs[i>>10][i&(1<<10-1)] }

// wordPlan is how a type's value becomes words: every field, unexported ones
// too, read where it lies, so two values with equal fields have equal words.
type wordPlan struct{ ops []wordOp }

type wordOp struct {
	kind wordKind
	off  uintptr
	// size is a slice's element size; elem the plan of a slice's or a
	// pointer's element, and typ what a slice is or a pointer points at,
	// for its bytes to be read back (wordPlan.read). signed is an integer
	// that is.
	size   uintptr
	elem   *wordPlan
	typ    reflect.Type
	signed bool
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
		signed := t.Kind() >= reflect.Int && t.Kind() <= reflect.Int64
		p.ops = append(p.ops, wordOp{kind: kind, off: off, signed: signed})
	case reflect.String:
		p.ops = append(p.ops, wordOp{kind: wordString, off: off})
	case reflect.Slice, reflect.Pointer:
		e, err := planWords(t.Elem(), plans, nil)
		if err != nil {
			return err
		}
		kind, typ := wordPointer, t.Elem()
		if t.Kind() == reflect.Slice {
			kind, typ = wordSlice, t
		}
		p.ops = append(p.ops, wordOp{kind: kind, off: off, size: t.Elem().Size(), elem: e, typ: typ})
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

// write appends the bytes of the value at v to b: put's words, each
// integer a varint (zigzag where it is signed), a string its number in
// strs, or 0 and its bytes where strs is nil or numbers no more.
func (p *wordPlan) write(b []byte, v unsafe.Pointer, strs *stringTable) []byte {
	for i := range p.ops {
		o := &p.ops[i]
		at := unsafe.Add(v, o.off)
		switch o.kind {
		case word8:
			b = append(b, *(*uint8)(at))
		case word16:
			b = appendInt(b, o.signed, uint64(*(*uint16)(at)), int64(*(*int16)(at)))
		case word32:
			b = appendInt(b, o.signed, uint64(*(*uint32)(at)), int64(*(*int32)(at)))
		case word64:
			b = appendInt(b, o.signed, *(*uint64)(at), *(*int64)(at))
		case wordString:
			s := *(*string)(at)
			if strs != nil {
				if n := strs.id(s); n != ^uint32(0) {
					b = varint.AppendUvarint(b, uint64(n)+1)
					continue
				}
			}
			b = varint.AppendUvarint(b, 0)
			b = varint.AppendUvarint(b, uint64(len(s)))
			b = append(b, s...)
		case wordSlice:
			s := (*sliceWords)(at)
			b = varint.AppendUvarint(b, uint64(s.n)<<1|b2u(s.data == nil))
			for j := range s.n {
				b = o.elem.write(b, unsafe.Add(s.data, uintptr(j)*o.size), strs)
			}
		case wordPointer:
			e := *(*unsafe.Pointer)(at)
			b = append(b, uint8(b2u(e != nil)))
			if e != nil {
				b = o.elem.write(b, e, strs)
			}
		}
	}
	return b
}

func appendInt(b []byte, signed bool, u uint64, s int64) []byte {
	if signed {
		u = uint64(s<<1) ^ uint64(s>>63)
	}
	return varint.AppendUvarint(b, u)
}

// read sets the value at v, zeroed memory of the plan's type, from bytes
// write made, and returns the bytes after them: each slice and pointer its
// own memory, a nil one nil and an empty one empty.
func (p *wordPlan) read(b []byte, v unsafe.Pointer, strs *stringTable) []byte {
	for i := range p.ops {
		o := &p.ops[i]
		at := unsafe.Add(v, o.off)
		switch o.kind {
		case word8:
			*(*uint8)(at), b = b[0], b[1:]
		case word16:
			var u uint64
			u, b = readInt(b, o.signed)
			*(*uint16)(at) = uint16(u)
		case word32:
			var u uint64
			u, b = readInt(b, o.signed)
			*(*uint32)(at) = uint32(u)
		case word64:
			var u uint64
			u, b = readInt(b, o.signed)
			*(*uint64)(at) = u
		case wordString:
			var n uint64
			n, b = readUvarint(b)
			if n > 0 {
				*(*string)(at) = strs.at(uint32(n - 1))
				continue
			}
			n, b = readUvarint(b)
			*(*string)(at), b = string(b[:n]), b[n:]
		case wordSlice:
			var h uint64
			h, b = readUvarint(b)
			if h&1 != 0 {
				continue
			}
			n := int(h >> 1)
			data := reflect.MakeSlice(o.typ, n, n).UnsafePointer()
			for j := range n {
				b = o.elem.read(b, unsafe.Add(data, uintptr(j)*o.size), strs)
			}
			*(*sliceWords)(at) = sliceWords{data: data, n: n, c: n}
		case wordPointer:
			set := b[0]
			b = b[1:]
			if set != 0 {
				e := reflect.New(o.typ).UnsafePointer()
				b = o.elem.read(b, e, strs)
				*(*unsafe.Pointer)(at) = e
			}
		}
	}
	return b
}

func readUvarint(b []byte) (uint64, []byte) {
	u, n := varint.Uvarint(b)
	return u, b[n:]
}

func readInt(b []byte, signed bool) (uint64, []byte) {
	u, b := readUvarint(b)
	if signed {
		u = uint64(int64(u>>1) ^ -int64(u&1))
	}
	return u, b
}

// sliceWords is a slice's header as the runtime lays it out.
type sliceWords struct {
	data unsafe.Pointer
	n    int
	c    int
}
