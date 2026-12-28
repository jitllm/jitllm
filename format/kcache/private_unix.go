//go:build unix

package kcache

import (
	"io/fs"
	"os"
	"syscall"
)

// private reports whether only this process's user may write the directory
// fi describes: the user owns it, and others may not write it.
func private(fi fs.FileInfo) bool {
	st, ok := fi.Sys().(*syscall.Stat_t)
	return ok && int(st.Uid) == os.Getuid() && fi.Mode().Perm()&0o002 == 0
}
