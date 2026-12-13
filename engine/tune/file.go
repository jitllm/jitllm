package tune

import (
	"encoding/json"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"time"

	"github.com/jitllm/jitllm/internal/filelock"
)

// The file's name in its directory, the lock writers take beside it, the
// lock a measurement holds (Exclusive), and its format's version: a file of
// another version is read as empty and replaced by the next save.
const (
	fileName    = "tune.json"
	lockName    = "tune.lock"
	measureName = "measure.lock"
	fileVersion = 1
)

// maxFile is the largest file read, maxEntries the most entries kept: a save
// past it drops the oldest.
const (
	maxFile    = 4 << 20
	maxEntries = 4096
)

// File is Entries kept in a directory, shared by every process naming it.
// A Load takes the directory's lock shared and reads the file again where it
// changed since it was read; a Save takes the lock alone, reads the file
// again, so another process's entries written since are kept, and replaces
// it whole (a temporary file renamed into place), so even a reader holding
// no lock sees the old file or the new one, never part of either. Readers
// lock because Windows refuses a rename over a file another handle has open
// for reading (Go opens files without FILE_SHARE_DELETE). A file that
// cannot be read, does not parse or is of another version is read as
// empty, and the next save replaces it.
type File struct {
	dir string
	mu  sync.Mutex
	got bool
	at  fileStamp
	m   map[Key]json.RawMessage
}

// fileStamp is what says the file changed: a save renames a new file over
// it, so its identity changes whatever its time and size.
type fileStamp struct {
	mod  time.Time
	size int64
	fi   os.FileInfo
}

func (a fileStamp) same(b fileStamp) bool {
	if a.fi == nil || b.fi == nil {
		return a.fi == nil && b.fi == nil
	}
	return a.mod.Equal(b.mod) && a.size == b.size && os.SameFile(a.fi, b.fi)
}

// OpenFile is the entries kept in dir, made where it does not exist.
func OpenFile(dir string) (*File, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	return &File{dir: dir}, nil
}

// Path is the file the entries are kept in.
func (f *File) Path() string { return filepath.Join(f.dir, fileName) }

// Load is the value saved under k.
func (f *File) Load(k Key) ([]byte, bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	// A directory the lock cannot be made in has no writer to wait for.
	if done, err := f.lock(lockName, filelock.RLock); err == nil {
		defer done()
	}
	if at := f.stamp(); !f.got || !at.same(f.at) {
		f.m, f.at, f.got = f.read(), at, true
	}
	v, ok := f.m[k]
	return slices.Clone([]byte(v)), ok
}

// Save keeps v under k in place of its slot's entry, in the file.
func (f *File) Save(k Key, v []byte) error {
	if err := check(k, v); err != nil {
		return err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	done, err := f.lock(lockName, filelock.Lock)
	if err != nil {
		return err
	}
	defer done()
	m, order := f.readOrdered()
	maps.DeleteFunc(m, func(o Key, _ json.RawMessage) bool { return o.slot() == k.slot() })
	order = slices.DeleteFunc(order, func(o Key) bool { return o.slot() == k.slot() })
	m[k] = slices.Clone(v)
	order = append(order, k)
	for len(order) > maxEntries {
		delete(m, order[0])
		order = order[1:]
	}
	if err := f.write(m, order); err != nil {
		return err
	}
	f.m, f.at, f.got = m, f.stamp(), true
	return nil
}

// Exclusive takes the directory's measurement lock, held until the
// returned function is called: one measurement of the machine at a time,
// across processes.
func (f *File) Exclusive() (func(), error) { return f.lock(measureName, filelock.Lock) }

// lock takes the lock file name in the directory with take, held until the
// returned function is called.
func (f *File) lock(name string, take func(*os.File) error) (func(), error) {
	lk, err := os.OpenFile(filepath.Join(f.dir, name), os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, err
	}
	if err := take(lk); err != nil {
		lk.Close()
		return nil, err
	}
	return func() {
		filelock.Unlock(lk)
		lk.Close()
	}, nil
}

// stamp is the file's stamp now, the zero stamp where it is not there.
func (f *File) stamp() fileStamp {
	fi, err := os.Stat(f.Path())
	if err != nil {
		return fileStamp{}
	}
	// Windows reads a FileInfo's file identity at its first comparison, by
	// path, from whatever file is there then: compared now, it is the file
	// stamped.
	os.SameFile(fi, fi)
	return fileStamp{mod: fi.ModTime(), size: fi.Size(), fi: fi}
}

// fileBody is the file as JSON.
type fileBody struct {
	Version int         `json:"version"`
	Entries []fileEntry `json:"entries"`
}

type fileEntry struct {
	Key   Key             `json:"key"`
	Value json.RawMessage `json:"value"`
}

// read is the file's entries, none where it cannot be read or parsed.
func (f *File) read() map[Key]json.RawMessage {
	m, _ := f.readOrdered()
	return m
}

// readOrdered is the file's entries and their keys, oldest first.
func (f *File) readOrdered() (map[Key]json.RawMessage, []Key) {
	r, err := os.Open(f.Path())
	if err != nil {
		return map[Key]json.RawMessage{}, nil
	}
	defer r.Close()
	b, err := io.ReadAll(io.LimitReader(r, maxFile+1))
	if err != nil {
		return map[Key]json.RawMessage{}, nil
	}
	m, order, err := parse(b)
	if err != nil {
		return map[Key]json.RawMessage{}, nil
	}
	return m, order
}

// parse is the entries of file body b: an error for a body longer than
// maxFile, one that does not parse or one of another version; an entry no
// reader would take (check) is left out, and of two entries of one slot the
// later is kept.
func parse(b []byte) (map[Key]json.RawMessage, []Key, error) {
	if len(b) > maxFile {
		return nil, nil, errFile
	}
	var body fileBody
	if err := json.Unmarshal(b, &body); err != nil {
		return nil, nil, err
	}
	if body.Version != fileVersion {
		return nil, nil, errFile
	}
	last := map[Key]int{}
	for i, e := range body.Entries {
		if check(e.Key, e.Value) == nil {
			last[e.Key.slot()] = i
		}
	}
	m := map[Key]json.RawMessage{}
	var order []Key
	for i, e := range body.Entries {
		if j, ok := last[e.Key.slot()]; ok && j == i {
			m[e.Key] = e.Value
			order = append(order, e.Key)
		}
	}
	if len(order) > maxEntries {
		for _, k := range order[:len(order)-maxEntries] {
			delete(m, k)
		}
		order = order[len(order)-maxEntries:]
	}
	return m, order, nil
}

// write replaces the file with entries m, in order.
func (f *File) write(m map[Key]json.RawMessage, order []Key) error {
	body := fileBody{Version: fileVersion, Entries: make([]fileEntry, 0, len(order))}
	for _, k := range order {
		body.Entries = append(body.Entries, fileEntry{Key: k, Value: m[k]})
	}
	b, err := json.Marshal(body)
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(f.dir, fileName+".*.tmp")
	if err != nil {
		return err
	}
	if _, err := tmp.Write(append(b, '\n')); err != nil {
		tmp.Close()
		os.Remove(tmp.Name())
		return err
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		os.Remove(tmp.Name())
		return err
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmp.Name())
		return err
	}
	if err := os.Rename(tmp.Name(), f.Path()); err != nil {
		os.Remove(tmp.Name())
		return err
	}
	return nil
}

const errFile entryError = "tune: the file is longer than 4 MiB or of another version"
