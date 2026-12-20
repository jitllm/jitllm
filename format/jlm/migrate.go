package jlm

import (
	"encoding/binary"
	"fmt"
	"os"

	"github.com/jitllm/jitllm/format/layout"
)

// Container migrations. The reader opens one version (Version); a container
// written by an older build would be brought forward by a chain of
// migrations, one per version, each rewriting only what that version changed
// and carrying every other byte across.
//
// THERE IS NO CHAIN. Every container below Version is refused and
// reconverted. A migration earns its keep by what it saves re-making, and it
// is paid for in the reader: every version a step reaches back to is a second
// shape the package must still be able to read, and the record of the runs
// the prompt's inputs went through was held in a section of its own until
// 36 -- so a step reaching below 36 is what kept a per-modality record alive
// in a format that states none. The sources every container on the model
// disks was made from sit beside it, so what a step would save is conversion
// time and not a download.
//
// The machinery below stays, with nothing in it: a future version whose
// predecessor is worth not re-making adds its step to migrationFor, and
// upgradeWith walks whatever is there (TestEveryVersionHasItsMigration).
// A step rewrites the container through Write from its own entries, their
// stored planes carried verbatim (Tensor.Stored), so the result is byte for
// byte what a fresh conversion at the new version writes
// (TestUpgradeIsAFreshConversion).

// OldestMigrated is the oldest container version a chain of migrations
// reaches Version from. It is Version itself: nothing older is read.
const OldestMigrated = Version

// migrationFor is the step that rewrites the version v container at path as
// version v+1, or nil when there is none. Every Version bump that is worth a
// migration adds the entry for the version before it
// (TestEveryVersionHasItsMigration).
func migrationFor(v uint32) func(path string) error { return nil }

// Upgradable reports whether a chain of migrations reaches Version from v.
func Upgradable(v uint32) bool {
	return upgradableWith(func(v uint32) func(string) error { return migrationFor(v) }, v)
}

func upgradableWith(steps func(uint32) func(string) error, v uint32) bool {
	if v >= Version {
		return false
	}
	for ; v < Version; v++ {
		if steps(v) == nil {
			return false
		}
	}
	return true
}

// ReadVersion is the version word of the container at path.
func ReadVersion(path string) (uint32, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	var b [12]byte
	if _, err := f.ReadAt(b[:], 0); err != nil {
		return 0, fmt.Errorf("jlm: reading %s: %w", path, err)
	}
	if string(b[0:8]) != Magic {
		return 0, fmt.Errorf("jlm: %s is not a jlm container", path)
	}
	return binary.LittleEndian.Uint32(b[8:]), nil
}

// Upgrade brings the container at path to Version through the migrations,
// st what a v30 container must state, and reports the version it started at.
// A current container is left as it is; one no chain reaches is refused,
// naming the convert command.
func Upgrade(path string) (from uint32, err error) {
	return upgradeWith(func(v uint32) func(string) error { return migrationFor(v) }, path)
}

func upgradeWith(steps func(uint32) func(string) error, path string) (from uint32, err error) {
	from, err = ReadVersion(path)
	if err != nil {
		return 0, err
	}
	if from == Version {
		return from, nil
	}
	if !upgradableWith(steps, from) {
		return from, fmt.Errorf("jlm: %s is version %d and no migration reaches %d from it; "+
			"re-run `jitllm convert` on its source", path, from, Version)
	}
	for v := from; v < Version; v++ {
		if err := steps(v)(path); err != nil {
			return from, fmt.Errorf("jlm: upgrading %s from version %d to %d: %w", path, v, v+1, err)
		}
		if got, err := ReadVersion(path); err != nil || got != v+1 {
			return from, fmt.Errorf("jlm: the migration from version %d left %s at version %d (%v)", v, path, got, err)
		}
	}
	return from, nil
}

// setVersion writes v into path's version word in place.
func setVersion(path string, v uint32) error {
	f, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		return err
	}
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], v)
	if _, err := f.WriteAt(b[:], 8); err != nil {
		f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// storedBytes reads entry e's bytes as the container stores them: a verbatim
// type's bytes, every sheet back to back; a packed type's planes, every
// sheet's QS, then D, then SC (Tensor.Stored's layout).
func (f *File) storedBytes(e *Entry) ([]byte, error) {
	sheets, rows := sheetsOf(e.Dims, e.NDim)
	split := expertPaged(e)
	// The exact bytes of one sheet's plane, as writeTensor puts them (spans'
	// lengths carry the alignment padding).
	type plane struct{ off, per uint64 }
	var planes []plane
	if q, ok := packerOf(e.Type); ok {
		nq, nd, nsc, err := layout.PackedWords(q, int(rows), e.K())
		if err != nil {
			return nil, err
		}
		planes = []plane{{e.QSOff, uint64(nq) * 4}, {e.DOff, uint64(nd) * 4}, {e.SCOff, uint64(nsc) * 4}}
	} else {
		per, err := verbatimBytes(e.Type, rows, e.Dims[0])
		if err != nil {
			return nil, err
		}
		planes = []plane{{e.QSOff, per}}
	}
	var total uint64
	for _, pl := range planes {
		total += pl.per * sheets
	}
	out := make([]byte, total)
	at := uint64(0)
	for _, pl := range planes {
		per := pl.per
		if per == 0 {
			continue
		}
		for sh := uint64(0); sh < sheets; sh++ {
			src := pl.off + sh*per
			if split {
				src = pl.off + sh*f.H.ExpPageSize
			}
			if _, err := f.f.ReadAt(out[at:at+per], int64(src)); err != nil {
				return nil, fmt.Errorf("jlm: reading %v block %d: %w", e.Role, e.Block, err)
			}
			at += per
		}
	}
	return out, nil
}

// Restate rewrites the current container at path with the config state
// leaves, every tensor's planes carried as they are: what a container
// written before a config field an older reader drops was stated is brought
// forward by, with no version word to change. A container state reports
// unchanged is left as it is.
func Restate(path string, state func(f *File, c *Config) (bool, error)) (bool, error) {
	f, err := openAt(path, Version)
	if err != nil {
		return false, err
	}
	c := *f.cfg
	changed, err := state(f, &c)
	if err != nil || !changed {
		f.Close()
		return false, err
	}
	src := &Source{Config: &c, Vocab: f.voc}
	for i := range f.tab {
		src.Tensors = append(src.Tensors, f.carried(&f.tab[i]))
	}
	return true, f.publish(path, src, Version)
}

// carried is entry e as Write takes it back: its stored planes, read when the
// writer reaches it, placed without packing.
func (f *File) carried(e *Entry) Tensor {
	return Tensor{Role: e.Role, Block: e.Block, Index: e.Index, Owner: e.Owner, Type: e.Type, NDim: e.NDim,
		Dims: e.Dims, Name: e.Name, Stored: true, RowTable: f.RowTable(e), Load: func() ([]byte, error) { return f.storedBytes(e) }}
}

// publish writes src as a version ver container in place of the one f was opened from,
// beside it, and moves it over path once f is closed: Windows refuses to
// replace a file that is still open. One streaming copy; the peak is a
// tensor.
func (f *File) publish(path string, src *Source, ver uint32) error {
	next := path + ".upgrade"
	if _, err := writeAt(next, src, f.FP, ver); err != nil {
		f.Close()
		os.Remove(next)
		return err
	}
	f.Close()
	if err := os.Rename(next, path); err != nil {
		os.Remove(next)
		return fmt.Errorf("jlm: publishing %s: %w", path, err)
	}
	return nil
}
