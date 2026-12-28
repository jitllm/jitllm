// Package kcache keeps what this machine's jitllm composed, for the next
// process: each entry a form's composed output as gob writes it, named by the build that
// composed it, the device it was composed for and everything the form was
// composed from, so a different build, device or form never reads it. An
// entry is read only whole and checked: its length and its checksum, and
// the name it was written under. Anything else is ignored, removed and
// composed again. The directory is bounded in bytes, the entries read
// longest ago evicted first.
package kcache

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/gob"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Name is an entry's name: what it was composed from, hashed (Cache.Name).
type Name [sha256.Size]byte

// Cache is the entries kept in one directory, shared by every process
// naming it. Writes are atomic: an entry is written to a temporary file and
// renamed into place, so a reader sees the whole entry or none. A Cache is
// safe for concurrent use; a nil *Cache keeps nothing.
type Cache struct {
	dir   string
	build [sha256.Size]byte
	limit int64
	mu    sync.Mutex
	// size is what the directory's entries came to when it was last
	// scanned, and those written since; scanned is whether it has been.
	size    int64
	scanned bool
	// The counts Stats reads.
	hits, misses, refused, written, evicted atomic.Int64
}

// Option configures a Cache.
type Option func(*options)

type options struct {
	limit int64
	build string
	set   bool
}

// DefaultLimit is the bytes a cache keeps where WithLimit says none.
const DefaultLimit = 1 << 30

// WithLimit is the bytes the cache's entries may come to; past it, the
// entries read longest ago go first.
func WithLimit(bytes int64) Option { return func(o *options) { o.limit = bytes } }

// WithBuild names the build in place of this binary's own (Build): what a
// test binary, which states no revision, names itself by. An empty build
// keeps nothing.
func WithBuild(b string) Option { return func(o *options) { o.build, o.set = b, true } }

// ErrUnstamped is a build that names no revision, or one built from a
// modified tree: what it composes is kept nowhere, since another build of
// the same name may compose differently.
const ErrUnstamped cacheError = "kcache: this build states no revision, or was built from a modified tree"

type cacheError string

func (e cacheError) Error() string { return string(e) }

// ErrShared is a directory another user may write. Its entries are code
// this process maps and runs, so only its owner may put them there.
const ErrShared cacheError = "kcache: the directory is not this user's alone to write"

// Open is the cache in dir, made where it does not exist: ErrUnstamped
// where the build names no revision (Build), ErrShared where dir is not the
// user's own to write.
func Open(dir string, opts ...Option) (*Cache, error) {
	o := options{limit: DefaultLimit}
	for _, f := range opts {
		f(&o)
	}
	b := o.build
	if !o.set {
		b = Build()
	}
	if b == "" {
		return nil, ErrUnstamped
	}
	if o.limit <= 0 {
		return nil, errors.New("kcache: a cache of no bytes keeps nothing")
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	fi, err := os.Stat(dir)
	if err != nil {
		return nil, err
	}
	if !private(fi) {
		return nil, ErrShared
	}
	return &Cache{dir: dir, build: sha256.Sum256([]byte(b)), limit: o.limit}, nil
}

// Build is this binary's build: its toolchain, module, dependencies and
// build settings, revision among them. Empty where the binary states no
// revision or was built from a modified tree.
func Build() string {
	bi, ok := debug.ReadBuildInfo()
	if !ok {
		return ""
	}
	rev := ""
	for _, s := range bi.Settings {
		switch {
		case s.Key == "vcs.revision":
			rev = s.Value
		case s.Key == "vcs.modified" && s.Value != "false":
			return ""
		}
	}
	if rev == "" {
		return ""
	}
	return bi.String()
}

// Dir is the directory the entries are kept in.
func (c *Cache) Dir() string {
	if c == nil {
		return ""
	}
	return c.dir
}

// Name is the entry name of a form composed by this cache's build for
// device, from what words state: a different build, device or words is
// another name.
func (c *Cache) Name(device string, words []uint64) Name {
	h := sha256.New()
	h.Write([]byte(magic))
	h.Write(c.build[:])
	var n [8]byte
	binary.LittleEndian.PutUint64(n[:], uint64(len(device)))
	h.Write(n[:])
	h.Write([]byte(device))
	buf := make([]byte, 0, 8<<10)
	for _, w := range words {
		buf = binary.LittleEndian.AppendUint64(buf, w)
		if len(buf) == cap(buf) {
			h.Write(buf)
			buf = buf[:0]
		}
	}
	h.Write(buf)
	var out Name
	h.Sum(out[:0])
	return out
}

// An entry is the magic, its name, its payload's length and checksum, and
// the payload.
const (
	magic  = "jitllmK1"
	header = len(magic) + sha256.Size + 8 + sha256.Size
)

// Get is the payload kept under n: false where there is none, or where what
// is there is not an entry written under n whole, which is removed.
func (c *Cache) Get(n Name) ([]byte, bool) {
	b, ok := c.entry(n)
	if ok {
		c.served(n)
	}
	return b, ok
}

// Load decodes into v, a pointer, the value Keep kept under n: false where
// there is none, or where what is there is not an entry written under n
// whole or does not decode into v, which is removed.
func (c *Cache) Load(n Name, v any) bool {
	b, ok := c.entry(n)
	if !ok {
		return false
	}
	if err := gob.NewDecoder(bytes.NewReader(b)).Decode(v); err != nil {
		c.refuse(n)
		return false
	}
	c.served(n)
	return true
}

// Keep keeps v under n as gob writes it, where it reads back as it is: a
// value the encoding would change (an empty slice read back nil, a field it
// does not carry) is not kept (ErrChanged).
func (c *Cache) Keep(n Name, v any) error {
	if c == nil {
		return nil
	}
	var b bytes.Buffer
	if err := gob.NewEncoder(&b).Encode(v); err != nil {
		return err
	}
	back := reflect.New(reflect.TypeOf(v))
	if err := gob.NewDecoder(bytes.NewReader(b.Bytes())).Decode(back.Interface()); err != nil {
		return err
	}
	if !reflect.DeepEqual(back.Elem().Interface(), v) {
		return ErrChanged
	}
	return c.Put(n, b.Bytes())
}

// ErrChanged is a value Keep did not keep, because it does not read back as
// it is.
const ErrChanged cacheError = "kcache: the value does not read back as it is"

// entry is the payload of the entry kept under n, counting a miss where
// there is none or it cannot be read now (Windows refuses to open a file
// another writer is renaming over), and refusing and removing one that is
// not an entry written under n whole.
func (c *Cache) entry(n Name) ([]byte, bool) {
	if c == nil {
		return nil, false
	}
	b, err := c.read(c.path(n))
	if errors.Is(err, errEntry) {
		c.refuse(n)
		return nil, false
	}
	if err != nil {
		c.misses.Add(1)
		return nil, false
	}
	payload, ok := open(b, n)
	if !ok {
		c.refuse(n)
		return nil, false
	}
	return payload, true
}

// served counts the entry under n read, and marks it read now, the last to
// be evicted.
func (c *Cache) served(n Name) {
	c.hits.Add(1)
	now := time.Now()
	os.Chtimes(c.path(n), now, now)
}

// refuse counts the entry under n refused, and removes it.
func (c *Cache) refuse(n Name) {
	c.refused.Add(1)
	os.Remove(c.path(n))
}

// read is the file at p whole, refused past the cache's limit.
func (c *Cache) read(p string) ([]byte, error) {
	f, err := os.Open(p)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if fi.Size() < int64(header) || fi.Size() > c.limit {
		return nil, errEntry
	}
	b := make([]byte, fi.Size())
	if _, err := io.ReadFull(f, b); err != nil {
		return nil, err
	}
	return b, nil
}

const errEntry cacheError = "kcache: not an entry"

// open is entry b's payload: false where b is not one written under n, of
// its stated length and checksum.
func open(b []byte, n Name) ([]byte, bool) {
	if len(b) < header || string(b[:len(magic)]) != magic {
		return nil, false
	}
	at := len(magic)
	if !bytes.Equal(b[at:at+sha256.Size], n[:]) {
		return nil, false
	}
	at += sha256.Size
	size := binary.LittleEndian.Uint64(b[at:])
	at += 8
	sum := b[at : at+sha256.Size]
	payload := b[header:]
	if uint64(len(payload)) != size {
		return nil, false
	}
	got := sha256.Sum256(payload)
	if !bytes.Equal(got[:], sum) {
		return nil, false
	}
	return payload, true
}

// Put keeps payload under n, in place of what was there; past the limit, the
// entries read longest ago are removed.
func (c *Cache) Put(n Name, payload []byte) error {
	if c == nil {
		return nil
	}
	if int64(header+len(payload)) > c.limit/4 {
		return errors.New("kcache: an entry past a quarter of the cache")
	}
	b := make([]byte, header, header+len(payload))
	copy(b, magic)
	at := len(magic)
	copy(b[at:], n[:])
	at += sha256.Size
	binary.LittleEndian.PutUint64(b[at:], uint64(len(payload)))
	at += 8
	sum := sha256.Sum256(payload)
	copy(b[at:], sum[:])
	b = append(b, payload...)
	tmp, err := os.CreateTemp(c.dir, tmpPrefix+"*")
	if err != nil {
		return err
	}
	if _, err := tmp.Write(b); err != nil {
		tmp.Close()
		os.Remove(tmp.Name())
		return err
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmp.Name())
		return err
	}
	if err := rename(tmp.Name(), c.path(n)); err != nil {
		os.Remove(tmp.Name())
		return err
	}
	c.written.Add(1)
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.scanned {
		c.scan(false)
		return nil
	}
	c.size += int64(len(b))
	if c.size > c.limit {
		c.scan(true)
	}
	return nil
}

// tmpPrefix starts an entry being written; one a writer left behind for
// longer than staleTemp is removed by the next scan.
const (
	tmpPrefix = ".tmp-"
	staleTemp = time.Hour
)

// scan sizes the directory's entries, and where evict is set or they are
// past the limit, removes those read longest ago until they come to three
// quarters of it. Callers hold mu.
func (c *Cache) scan(evict bool) {
	des, err := os.ReadDir(c.dir)
	if err != nil {
		return
	}
	type entry struct {
		path string
		size int64
		at   time.Time
	}
	var es []entry
	var total int64
	for _, de := range des {
		fi, err := de.Info()
		if err != nil || !fi.Mode().IsRegular() {
			continue
		}
		p := filepath.Join(c.dir, de.Name())
		if strings.HasPrefix(de.Name(), tmpPrefix) {
			if time.Since(fi.ModTime()) > staleTemp {
				os.Remove(p)
			}
			continue
		}
		if !isName(de.Name()) {
			continue
		}
		es = append(es, entry{p, fi.Size(), fi.ModTime()})
		total += fi.Size()
	}
	c.scanned = true
	c.size = total
	if !evict && total <= c.limit {
		return
	}
	slices.SortFunc(es, func(a, b entry) int { return a.at.Compare(b.at) })
	for _, e := range es {
		if c.size <= c.limit/4*3 {
			break
		}
		if err := os.Remove(e.path); err == nil || errors.Is(err, os.ErrNotExist) {
			c.size -= e.size
			c.evicted.Add(1)
		}
	}
}

// isName reports a file name an entry is kept under.
func isName(s string) bool {
	if len(s) != 2*sha256.Size {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}

func (c *Cache) path(n Name) string { return filepath.Join(c.dir, hex.EncodeToString(n[:])) }

// Stats is what a cache did: the entries it found, those it did not, those
// it refused (not whole, not of the name read, or unreadable) and removed,
// those it wrote, and those it evicted for the limit.
type Stats struct {
	Hits, Misses, Refused, Written, Evicted int64
}

// Stats is what c did so far.
func (c *Cache) Stats() Stats {
	if c == nil {
		return Stats{}
	}
	return Stats{c.hits.Load(), c.misses.Load(), c.refused.Load(), c.written.Load(), c.evicted.Load()}
}
