package jlm

import (
	"encoding/binary"
	"os"
)

// PartPath is the file Write grows beside dst, renamed over dst once it is
// complete.
func PartPath(dst string) string { return dst + ".part" }

// Written is how far a Write of dst has got: the bytes its part holds on the
// disk, and the size of the container it becomes, which Write sizes the part
// to before it writes a tensor. ok is false when no part is there. Where the
// filesystem reports no allocation, written is the part's size from the start.
func Written(dst string) (written, size int64, ok bool) {
	fi, err := os.Stat(PartPath(dst))
	if err != nil {
		return 0, 0, false
	}
	return allocated(fi), fi.Size(), true
}

// runFieldsSince is the first container version whose header carries the
// run fields where this build reads them: OldRunsLen at 128 and NRunBlocks
// at 152, since a run's blocks moved into the container (v12).
const runFieldsSince = 12

// HasStatedRun reports whether the container at path carries a run beside
// the trunk, reading two header fields rather than opening it, so it answers
// for a container of another version too, which Open refuses. known is false
// for a file from before runFieldsSince. A rebuild from the source reads it
// so a model that reads more than tokens does not come back text-only.
func HasStatedRun(path string) (runs, known bool, err error) {
	v, err := ReadVersion(path)
	if err != nil || v < runFieldsSince {
		return false, false, err
	}
	f, err := os.Open(path)
	if err != nil {
		return false, false, err
	}
	defer f.Close()
	var b [156]byte
	if _, err := f.ReadAt(b[:], 0); err != nil {
		return false, false, err
	}
	visLen := binary.LittleEndian.Uint64(b[128:136])
	nVis := binary.LittleEndian.Uint32(b[152:156])
	return visLen != 0 || nVis != 0, true, nil
}
