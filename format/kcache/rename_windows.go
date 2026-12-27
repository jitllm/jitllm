//go:build windows

package kcache

import (
	"errors"
	"os"
	"syscall"
	"time"
)

// errSharingViolation is ERROR_SHARING_VIOLATION: another handle holds the
// file and does not share it.
const errSharingViolation syscall.Errno = 32

// rename moves a written entry into place over what was there. Windows
// refuses to replace a file another handle holds open without sharing its
// deletion (ERROR_ACCESS_DENIED, or a sharing violation), which a reader
// does for as long as it reads one entry, so the rename is tried again for
// up to a second before the entry goes unkept.
func rename(from, to string) error {
	deadline := time.Now().Add(time.Second)
	for wait := time.Millisecond; ; wait = min(2*wait, 50*time.Millisecond) {
		err := os.Rename(from, to)
		var e syscall.Errno
		if err == nil || !errors.As(err, &e) || (e != syscall.ERROR_ACCESS_DENIED && e != errSharingViolation) || time.Now().After(deadline) {
			return err
		}
		time.Sleep(wait)
	}
}
