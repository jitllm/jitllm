package composer

import (
	"cmp"
	"fmt"
	"hash/fnv"
	"maps"
	"math"
	"reflect"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/jitllm/jitllm/composer/ir"
)

// Key names a request by everything it is formed from: its graph (every
// value, op, weight and attribute), formats, rotaries, step and device, and
// the profile and lowering the registry forms it under. Two requests of one
// Key form the same kernels, so a call site's kernels are cached under it,
// once, here and on its device.
type Key uint64

// formCache is a registry's formed requests by Key, each kept with the words
// it was keyed from: a hit whose words differ is a collision, an error, never
// another request's kernels. A request that did not form is kept too. n is
// the requests formed afresh.
type formCache struct {
	mu sync.Mutex
	m  map[Key]*formed
	n  int64
	// took is the time each pass took over the kernels it was given, by
	// its name, and the lowerings' as "lower", under tmu: forms run their
	// passes side by side.
	tmu  sync.Mutex
	took map[string]time.Duration
	// fanned is the passes that walked their kernels side by side
	// (eachKernelPar).
	fanned atomic.Int64
	// flight is the formations under way and the bursts held open
	// (Registry.Burst), under mu, and memo the walks they share while any
	// is (walkMemo): made by the first formation, dropped with the last of
	// either, so the memo holds one burst's kernels and no more.
	flight int
	memo   atomic.Pointer[walkMemo]
	// replays is the kernels a run of passes took from the memo, stood
	// those of them whose names or values were not the walker's, walks
	// those it walked.
	replays, stood, walks atomic.Int64
	// settled is the Simplify passes walks left out of kernels as a
	// Simplify left them (walkKernel).
	settled atomic.Int64
	// forming is the time the formations took, in nanoseconds, summed over
	// formations made side by side: what took's passes and lowerings are
	// part of.
	forming atomic.Int64
}

// enter is a formation starting: the burst's memo made if it has none.
func (c *formCache) enter() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.flight++
	if c.memo.Load() == nil {
		if m, err := newWalkMemo(); err == nil {
			c.memo.Store(m)
		}
	}
}

// hold is a burst held open: its memo made by the first formation in it.
func (c *formCache) hold() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.flight++
}

// leave is a formation done: the memo dropped if it was the last.
func (c *formCache) leave() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.flight--
	if c.flight == 0 {
		if m := c.memo.Swap(nil); m != nil {
			m.drop()
		}
	}
}

// Burst holds r's burst open until end runs, end safe to call twice: the
// walks its formations share (walkMemo) are kept across formations made one
// after another inside it, as across those made side by side. A placement
// holds one, so a block formed after another takes the walks the other
// made however few goroutines the fan grants.
func (r *Registry) Burst() (end func()) {
	if r.cache == nil {
		return func() {}
	}
	r.cache.hold()
	var done atomic.Bool
	return func() {
		if !done.Swap(true) {
			r.cache.leave()
		}
	}
}

// Replays is the kernels the registry's runs of passes took from the
// kernels another walk made, and walks those they walked.
func (r *Registry) Replays() (replays, walks int64) {
	if r.cache == nil {
		return 0, 0
	}
	return r.cache.replays.Load(), r.cache.walks.Load()
}

// ranCount is the count a pass walking its kernels side by side adds to; nil
// for a registry with no cache.
func (c *formCache) fannedCount() *atomic.Int64 {
	if c == nil {
		return nil
	}
	return &c.fanned
}

// ParallelPasses is how many times a pass walked its kernels side by side
// over every form r and its copies made: none where r is Serial.
func (r *Registry) ParallelPasses() int64 {
	if r.cache == nil {
		return 0
	}
	return r.cache.fanned.Load()
}

// clock adds d to what the step named took; a registry with no cache
// counts nothing.
func (c *formCache) clock(name string, d time.Duration) {
	if c == nil {
		return
	}
	c.tmu.Lock()
	c.took[name] += d
	c.tmu.Unlock()
}

// formed is one Key's formation: its codes and error are the former's to
// write until done is closed.
type formed struct {
	words []uint64
	codes []Code
	err   error
	done  chan struct{}
}

func newFormCache() *formCache {
	return &formCache{m: map[Key]*formed{}, took: map[string]time.Duration{}}
}

// Forming is the time r and the registries sharing its cache took forming
// requests afresh, summed over formations made side by side: a request
// found formed, or waited on while another formed it, takes none of it.
// Zero where r keeps no cache.
func (r *Registry) Forming() time.Duration {
	if r.cache == nil {
		return 0
	}
	return time.Duration(r.cache.forming.Load())
}

// PassTimes is the time each pass took over every form r and its copies
// made, by the pass's name, and the lowerings' as "lower": where composing
// went. Nil where r keeps no cache.
func (r *Registry) PassTimes() map[string]time.Duration {
	if r.cache == nil {
		return nil
	}
	r.cache.tmu.Lock()
	defer r.cache.tmu.Unlock()
	return maps.Clone(r.cache.took)
}

// Digests is each request r and the registries sharing its cache formed, by
// Key, as a hash of its codes in launch order (KernelKey's walk) or of the
// error it was refused with: what two builds' forms are compared by. Nil
// where r keeps no cache.
func (r *Registry) Digests() (map[Key]uint64, error) {
	if r.cache == nil {
		return nil, nil
	}
	r.cache.mu.Lock()
	fs := maps.Clone(r.cache.m)
	r.cache.mu.Unlock()
	out := make(map[Key]uint64, len(fs))
	for key, f := range fs {
		<-f.done
		var w keyWords
		if f.err != nil {
			w.str(f.err.Error())
		} else if err := w.walk(reflect.ValueOf(f.codes)); err != nil {
			return nil, err
		}
		out[key] = fnvWords(fnvOffset, w)
	}
	return out, nil
}

// keyOf is req's Key and the words it hashes: the suffix of its device's
// kind (suffixOf), then req, walked field by field, so a field added to any
// of them is keyed without being named here.
func (r *Registry) keyOf(req Request) (Key, []uint64, error) {
	sfx, err := r.suffixOf(req.Device.Kind)
	if err != nil {
		return 0, nil, err
	}
	w := make(keyWords, len(sfx.words), len(sfx.words)+len(sfx.words)/2)
	copy(w, sfx.words)
	if err := w.walk(reflect.ValueOf(req)); err != nil {
		return 0, nil, err
	}
	return Key(fnvWords(sfx.hash, w[len(sfx.words):])), w, nil
}

// suffixes is a registry's suffix by device kind, under mu. walks counts
// the suffixes walked.
type suffixes struct {
	mu    sync.Mutex
	kinds map[DeviceKind]suffix
	walks int
}

// suffix is the words of a device kind's profile, its lowering and the
// registry's decompositions, and their hash so far.
type suffix struct {
	words []uint64
	hash  uint64
}

// suffixOf is the suffix of device kind: its profile, its lowering and the
// decompositions, each by its code, so a registry whose entry was replaced
// forms another Key, never the old entry's kernels. They are the same for
// every request of the kind until an edit (Registry.edited), so they are
// walked once per kind until then.
func (r *Registry) suffixOf(kind DeviceKind) (suffix, error) {
	if r.suffix == nil {
		return r.walkSuffix(kind)
	}
	r.suffix.mu.Lock()
	defer r.suffix.mu.Unlock()
	if s, ok := r.suffix.kinds[kind]; ok {
		return s, nil
	}
	s, err := r.walkSuffix(kind)
	if err != nil {
		return suffix{}, err
	}
	if r.suffix.kinds == nil {
		r.suffix.kinds = map[DeviceKind]suffix{}
	}
	r.suffix.kinds[kind] = s
	r.suffix.walks++
	return s, nil
}

func (r *Registry) walkSuffix(kind DeviceKind) (suffix, error) {
	var w keyWords
	if err := w.walk(reflect.ValueOf(r.profiles[kind])); err != nil {
		return suffix{}, err
	}
	if err := w.walk(reflect.ValueOf(&r.lowerings).Elem().MapIndex(reflect.ValueOf(kind))); err != nil {
		return suffix{}, err
	}
	if err := w.walk(reflect.ValueOf(r.decomps)); err != nil {
		return suffix{}, err
	}
	return suffix{words: w, hash: fnvWords(fnvOffset, w)}, nil
}

const (
	fnvOffset = 14695981039346656037
	fnvPrime  = 1099511628211
)

// fnvWords is FNV-1a from h over ws' bytes, each word low byte first.
func fnvWords(h uint64, ws []uint64) uint64 {
	for _, x := range ws {
		for i := range 8 {
			h ^= uint64(byte(x >> (8 * i)))
			h *= fnvPrime
		}
	}
	return h
}

// KernelKey is k's words hashed, as keyOf hashes a request's: kernels with
// equal fields have one KernelKey, and a device lowers them to one source.
func KernelKey(k *ir.Kernel) (uint64, error) {
	var w keyWords
	if err := w.walk(reflect.ValueOf(k).Elem()); err != nil {
		return 0, err
	}
	return fnvWords(fnvOffset, w), nil
}

type keyWords []uint64

// walk appends v's words: a scalar its bits, a string its hash, a sequence
// its length and elements, a map its length and entries in key order, a
// pointer or interface whether it is nil and what it holds (an interface its
// dynamic type's name too), a struct its fields.
func (w *keyWords) walk(v reflect.Value) error {
	if !v.IsValid() {
		*w = append(*w, 0)
		return nil
	}
	switch v.Kind() {
	case reflect.Bool:
		*w = append(*w, b2u(v.Bool()))
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		*w = append(*w, uint64(v.Int()))
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		*w = append(*w, v.Uint())
	case reflect.Float32, reflect.Float64:
		*w = append(*w, math.Float64bits(v.Float()))
	case reflect.String:
		w.str(v.String())
	case reflect.Array, reflect.Slice:
		*w = append(*w, uint64(v.Len()))
		for i := range v.Len() {
			if err := w.walk(v.Index(i)); err != nil {
				return err
			}
		}
	case reflect.Map:
		keys := v.MapKeys()
		var err error
		slices.SortFunc(keys, func(a, b reflect.Value) int {
			c, e := compareKeys(a, b)
			if e != nil {
				err = e
			}
			return c
		})
		if err != nil {
			return err
		}
		*w = append(*w, uint64(len(keys)))
		for _, k := range keys {
			if err := w.walk(k); err != nil {
				return err
			}
			if err := w.walk(v.MapIndex(k)); err != nil {
				return err
			}
		}
	case reflect.Pointer:
		*w = append(*w, b2u(!v.IsNil()))
		if !v.IsNil() {
			return w.walk(v.Elem())
		}
	case reflect.Interface:
		*w = append(*w, b2u(!v.IsNil()))
		if !v.IsNil() {
			w.str(v.Elem().Type().String())
			return w.walk(v.Elem())
		}
	case reflect.Func:
		// A function is its code: within the process that holds the
		// cache, one address is one function.
		*w = append(*w, uint64(v.Pointer()))
	case reflect.Struct:
		for i := range v.NumField() {
			if err := w.walk(v.Field(i)); err != nil {
				return err
			}
		}
	default:
		return fmt.Errorf("jit: a request's %s (%s) has no key", v.Type(), v.Kind())
	}
	return nil
}

func (w *keyWords) str(s string) {
	h := fnv.New64a()
	h.Write([]byte(s))
	*w = append(*w, uint64(len(s)), h.Sum64())
}

func b2u(b bool) uint64 {
	if b {
		return 1
	}
	return 0
}

func compareKeys(a, b reflect.Value) (int, error) {
	switch a.Kind() {
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return cmp.Compare(a.Int(), b.Int()), nil
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return cmp.Compare(a.Uint(), b.Uint()), nil
	case reflect.String:
		return cmp.Compare(a.String(), b.String()), nil
	}
	return 0, fmt.Errorf("jit: a map keyed by %s has no key order", a.Type())
}
