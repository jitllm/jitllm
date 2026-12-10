//go:build unix

package jlm

import (
	"os"
	"syscall"
)

// allocated is the bytes the filesystem holds for the file: the part is
// sized whole before a tensor is written, so its size says nothing of how far
// the write has got and its blocks do.
func allocated(fi os.FileInfo) int64 {
	if st, ok := fi.Sys().(*syscall.Stat_t); ok {
		return int64(st.Blocks) * 512
	}
	return fi.Size()
}
