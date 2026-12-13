//go:build windows

package filelock

import (
	"os"
	"syscall"
	"unsafe"
)

// LockFileEx and UnlockFileEx are not in Go's syscall package on Windows, and
// the root module takes no dependency for a file lock, so they are called
// through kernel32 directly.
func kernel32(proc string) *syscall.LazyProc {
	return syscall.NewLazyDLL("kernel32.dll").NewProc(proc)
}

const lockfileExclusiveLock = 0x2

// Lock takes an exclusive lock on the file's first byte, blocking until it is
// free: the wait flock(LOCK_EX) gives on Unix.
func Lock(f *os.File) error { return lock(f, lockfileExclusiveLock) }

// RLock takes a shared lock on the file's first byte, blocking while another
// holds it exclusively: flock(LOCK_SH)'s wait.
func RLock(f *os.File) error { return lock(f, 0) }

func lock(f *os.File, flags uintptr) error {
	var ol syscall.Overlapped
	r, _, err := kernel32("LockFileEx").Call(f.Fd(), flags, 0, 1, 0, uintptr(unsafe.Pointer(&ol)))
	if r == 0 {
		return err
	}
	return nil
}

// Unlock's result is moot: closing the handle releases the lock anyway.
func Unlock(f *os.File) {
	var ol syscall.Overlapped
	kernel32("UnlockFileEx").Call(f.Fd(), 0, 1, 0, uintptr(unsafe.Pointer(&ol)))
}
