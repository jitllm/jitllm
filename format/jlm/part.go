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

// takesPicturesBefore is the first version whose header no longer says
// whether a container reads more than tokens: from it on the front table
// does (File.TakesPictures).
const takesPicturesBefore = 40

// oldInputsSince is the first older version whose header carries the fields
// that said a container reads more than tokens: a length at 128 and a block
// count at 152.
const oldInputsSince = 12

// TakesPictures reports whether the container at path reads more than
// tokens, for a container of another version too, which Open refuses: a
// rebuild from the source reads it so a model that reads pictures does not
// come back text-only. known is false for a file from before oldInputsSince.
func TakesPictures(path string) (pictures, known bool, err error) {
	v, err := ReadVersion(path)
	if err != nil || v < oldInputsSince {
		return false, false, err
	}
	if v >= takesPicturesBefore {
		f, err := openAt(path)
		if err != nil {
			return false, false, err
		}
		defer f.Close()
		return f.TakesPictures(), true, nil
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
	n := binary.LittleEndian.Uint64(b[128:136])
	blocks := binary.LittleEndian.Uint32(b[152:156])
	return n != 0 || blocks != 0, true, nil
}
