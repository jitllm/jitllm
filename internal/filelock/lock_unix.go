//go:build unix

package filelock

import (
	"os"
	"syscall"
)

// Lock takes an exclusive lock on f, blocking until it is free.
func Lock(f *os.File) error { return syscall.Flock(int(f.Fd()), syscall.LOCK_EX) }

// Unlock's error is moot: closing the file releases the lock anyway.
func Unlock(f *os.File) { syscall.Flock(int(f.Fd()), syscall.LOCK_UN) }
