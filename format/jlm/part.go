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

// segmentSince is the first container version whose header carries the vision
// fields where this build reads them: VisLen at 128 and NVisBlocks at 152,
// since the segment moved into the container (v12).
const segmentSince = 12

// HasSegment reports whether the container at path carries a vision segment,
// reading two header fields rather than opening it, so it answers for a
// container of another version too, which Open refuses. known is false for a
// file from before segmentSince. A rebuild from the source reads it so a vision
// model does not come back text-only.
func HasSegment(path string) (segment, known bool, err error) {
	v, err := ReadVersion(path)
	if err != nil || v < segmentSince {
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
