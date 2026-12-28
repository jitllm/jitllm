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
	// tokens are the first stand-in names (standInName).
	tokens [256]string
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
	// by is what the walker's stand-ins stood for.
	by *standIns
}

func newWalkMemo() (*walkMemo, error) {
	skip := map[string]bool{"vwords": true, "serial": true, "fanned": true, "fan": true}
	plan, err := planWords(reflect.TypeFor[Kernel](), map[reflect.Type]*wordPlan{}, skip, true)
	if err != nil {
		return nil, err
	}
	// A replay's record is the kernel's own and the run's (replay), so the
	// bytes leave the record out.
	skip["Passes"] = true
	bytes, err := planWords(reflect.TypeFor[Kernel](), map[reflect.Type]*wordPlan{}, skip, false)
	if err != nil {
		return nil, err
	}
	m := &walkMemo{plan: plan, bytes: bytes, seeds: [2]maphash.Seed{maphash.MakeSeed(), maphash.MakeSeed()}, m: map[[2]uint64]*memoWalk{}}
	for i := range m.tokens {
		m.tokens[i] = standInName(i)
	}
	return m, nil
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
// it entered the run, for every later kernel that enters the run as it did,
// a refusal as any other walk. b is scratch for the bytes, returned for the
// next. The
// count is taken before the walk: a pass that rewrites its kernel in place
// (Threads) records itself on the kernel that entered.
func (m *walkMemo) keep(e *memoWalk, held int, r walked, s *standIns, b []byte) []byte {
	defer close(e.done)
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
// k's history and the run's passes.
func (m *walkMemo) replay(e *memoWalk, k *Kernel, n int) walked {
	<-e.done
	r := walked{at: e.at, errs: e.errs, took: make([]time.Duration, n)}
	for i, o := range e.out {
		c := new(Kernel)
		m.bytes.read(o, unsafe.Pointer(c), &m.strs)
		c.Passes = append(slices.Clone(k.Passes), e.added[i]...)
		c.serial, c.fanned, c.fan = k.serial, k.fanned, k.fan
		r.out = append(r.out, c)
	}
	return r
}

// standIns is what a kernel's stand-in stood for: its graph values and its
// names, each in its order, stand-in i the i-th.
type standIns struct {
	values []graph.ValueID
	names  []string
	tokens *[256]string
	// op is the operand put stands in, one at a time.
	op Operand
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

// standIns is what k's stand-in stands for (standIn), or nil where k has no
// name and reads no value: its values and its names, each sorted. A table's
// operand is none of them: a pass finds it as the table's own (Table.op),
// its label and all, and it is the same in every kernel that binds it.
func (m *walkMemo) standIns(k *Kernel) *standIns {
	s := &standIns{tokens: &m.tokens}
	add := func(o *Operand) {
		if o.Kind == OperandTable {
			return
		}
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
		return nil
	}
	slices.Sort(s.values)
	s.values = slices.Compact(s.values)
	slices.Sort(s.names)
	s.names = slices.Compact(s.names)
	return s
}

// token is the name x's stand-in reads: a token of its place among the
// names (standInName), or x where it is none of them (no name).
func (s *standIns) token(x string) string {
	i, ok := slices.BinarySearch(s.names, x)
	if !ok {
		return x
	}
	if i < len(s.tokens) {
		return s.tokens[i]
	}
	return standInName(i)
}

// stand is o as its stand-in reads it: a value operand's value standInValue
// plus its place among the values, and its name a token.
func (s *standIns) stand(o *Operand) {
	if o.Kind == OperandTable {
		return
	}
	if o.Kind == OperandValue {
		if i, ok := slices.BinarySearch(s.values, o.Value); ok {
			o.Value = standInValue + graph.ValueID(i)
		}
	}
	o.Name = s.token(o.Name)
}

// standIn is k's stand-in, a copy of k reading what s stands for in its
// place, so two kernels whose names and values fall in the same order have
// the same stand-in; b is scratch, returned for the next. The memo's key of
// k (wordPlan.put through s) is its stand-in's, so the copy is made only
// for a walk.
func (m *walkMemo) standIn(k *Kernel, s *standIns, b []byte) (*Kernel, []byte) {
	b = m.bytes.write(b[:0], unsafe.Pointer(k), nil)
	c := new(Kernel)
	m.bytes.read(b, unsafe.Pointer(c), nil)
	c.Passes = slices.Clone(k.Passes)
	c.serial, c.fanned, c.fan = k.serial, k.fanned, k.fan
	c.Name = s.token(c.Name)
	c.eachOperand(s.stand)
	return c, b
}

// standInName is the token name i stands for: a byte no name holds, its
// place in four hexadecimal digits, and the byte again.
func standInName(i int) string {
	const hex = "0123456789abcdef"
	return string([]byte{0, hex[i>>12&15], hex[i>>8&15], hex[i>>4&15], hex[i&15], 0})
}

// restore puts back in each kernel r made of a stand-in what s stood for:
// the values, and every token in a name, whole or within one a pass made
// from it, and in the message of each refusal. Nothing where s is nil.
func (s *standIns) restore(r walked) walked {
	if s == nil {
		return r
	}
	if len(r.errs) > 0 {
		errs := make([]error, len(r.errs))
		for i, err := range r.errs {
			errs[i] = s.renamed(err)
		}
		r.errs = errs
	}
	for _, k := range r.out {
		k.Name = s.name(k.Name)
		k.eachOperand(func(o *Operand) { *o = s.back(*o) })
	}
	return r
}

// back is o with what s stood for put back.
func (s *standIns) back(o Operand) Operand {
	if o.Kind == OperandValue && o.Value >= standInValue && int(o.Value-standInValue) < len(s.values) {
		o.Value = s.values[o.Value-standInValue]
	}
	o.Name = s.name(o.Name)
	return o
}

// renamed is err naming what s stood for: a refusal of register pressure
// keeps its kernels, the primitives they were made of given back what the
// stand-ins stood for, and its message is given back.
func (s *standIns) renamed(err error) error {
	if pe, ok := err.(*PressureError); ok {
		c := pe.renamed(s.back)
		c.Err = s.renamed(pe.Err)
		return c
	}
	msg := err.Error()
	if strings.IndexByte(msg, 0) < 0 {
		return err
	}
	return &standInError{msg: s.name(msg), err: err}
}

// standInError is an error of a stand-in's walk, its message naming what
// the stand-ins stood for; it unwraps to the error itself.
type standInError struct {
	msg string
	err error
}

func (e *standInError) Error() string { return e.msg }

func (e *standInError) Unwrap() error { return e.err }

func (s *standIns) name(x string) string {
	i := strings.IndexByte(x, 0)
	if i < 0 {
		return x
	}
	if i == 0 && len(x) == 6 && x[5] == 0 {
		if n, err := strconv.ParseUint(x[1:5], 16, 16); err == nil && int(n) < len(s.names) {
			return s.names[n]
		}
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
// writes at its points' own places, what it was made of and reaches of,
// and its running split's partition.
func (k *Kernel) eachOperand(f func(o *Operand)) {
	for i := range k.Bufs {
		f(&k.Bufs[i].Operand)
	}
	for i := range k.Own {
		f(&k.Own[i])
	}
	for i := range k.Made {
		f(&k.Made[i])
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
	// wordOperand is an operand and wordName a kernel's name, each as a
	// stand-in reads it where put is given what it stands for.
	wordOperand
	wordName
)

// planWords is t's plan, skipping the fields of t named in skip; plans holds
// the plans made so far, so a type that holds itself is planned once. A plan
// that stands is a key's: each operand and a kernel's name are put as a
// stand-in reads them (wordOperand, wordName).
func planWords(t reflect.Type, plans map[reflect.Type]*wordPlan, skip map[string]bool, stands bool) (*wordPlan, error) {
	if p, ok := plans[t]; ok {
		return p, nil
	}
	p := &wordPlan{}
	plans[t] = p
	if err := p.add(t, 0, plans, skip, stands); err != nil {
		return nil, err
	}
	return p, nil
}

func (p *wordPlan) add(t reflect.Type, off uintptr, plans map[reflect.Type]*wordPlan, skip map[string]bool, stands bool) error {
	if stands && t == reflect.TypeFor[Operand]() {
		plain, err := planWords(t, map[reflect.Type]*wordPlan{}, nil, false)
		if err != nil {
			return err
		}
		p.ops = append(p.ops, wordOp{kind: wordOperand, off: off, elem: plain})
		return nil
	}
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
		e, err := planWords(t.Elem(), plans, nil, stands)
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
			if err := p.add(t.Elem(), off+uintptr(i)*t.Elem().Size(), plans, nil, stands); err != nil {
				return err
			}
		}
	case reflect.Struct:
		for i := range t.NumField() {
			f := t.Field(i)
			if skip[f.Name] {
				continue
			}
			if stands && t == reflect.TypeFor[Kernel]() && f.Name == "Name" {
				p.ops = append(p.ops, wordOp{kind: wordName, off: off + f.Offset})
				continue
			}
			if err := p.add(f.Type, off+f.Offset, plans, nil, stands); err != nil {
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
// elements, a pointer whether it is nil and what it points at; an operand
// and a kernel's name as s's stand-in reads them, where s is given.
func (p *wordPlan) put(w []uint64, v unsafe.Pointer, s *standIns) []uint64 {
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
			w = putString(w, *(*string)(at))
		case wordName:
			x := *(*string)(at)
			if s != nil {
				x = s.token(x)
			}
			w = putString(w, x)
		case wordOperand:
			if s != nil {
				s.op = *(*Operand)(at)
				s.stand(&s.op)
				at = unsafe.Pointer(&s.op)
			}
			w = o.elem.put(w, at, nil)
		case wordSlice:
			sw := (*sliceWords)(at)
			w = append(w, uint64(sw.n)<<1|b2u(sw.data == nil))
			for j := range sw.n {
				w = o.elem.put(w, unsafe.Add(sw.data, uintptr(j)*o.size), s)
			}
		case wordPointer:
			e := *(*unsafe.Pointer)(at)
			w = append(w, b2u(e != nil))
			if e != nil {
				w = o.elem.put(w, e, s)
			}
		}
	}
	return w
}

// putString appends x's words: its length and its bytes.
func putString(w []uint64, x string) []uint64 {
	w = append(w, uint64(len(x)))
	var u uint64
	for j := range len(x) {
		u |= uint64(x[j]) << (8 * (j % 8))
		if j%8 == 7 {
			w, u = append(w, u), 0
		}
	}
	if len(x)%8 != 0 {
		w = append(w, u)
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
