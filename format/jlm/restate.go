package jlm

import (
	"encoding/binary"
	"fmt"
	"os"

	"github.com/jitllm/jitllm/format/layout"
)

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
	f, err := openAt(path)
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
	return true, f.publish(path, src)
}

// carried is entry e as Write takes it back: its stored planes, read when the
// writer reaches it, placed without packing.
func (f *File) carried(e *Entry) Tensor {
	return Tensor{Role: e.Role, Block: e.Block, Index: e.Index, Type: e.Type, NDim: e.NDim,
		Dims: e.Dims, Name: e.Name, Stored: true, RowTable: f.RowTable(e), Load: func() ([]byte, error) { return f.storedBytes(e) }}
}

// publish writes src in place of the container f was opened from, beside it,
// and moves it over path once f is closed: Windows refuses to replace a file
// that is still open. One streaming copy; the peak is a tensor.
func (f *File) publish(path string, src *Source) error {
	next := path + ".restate"
	if _, err := Write(next, src, f.FP); err != nil {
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
