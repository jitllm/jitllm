//go:build unix

package filelock

import (
	"os"
	"syscall"
)

// Lock takes an exclusive lock on f, blocking until it is free.
func Lock(f *os.File) error { return syscall.Flock(int(f.Fd()), syscall.LOCK_EX) }

// RLock takes a shared lock on f, blocking while another holds it
// exclusively.
func RLock(f *os.File) error { return syscall.Flock(int(f.Fd()), syscall.LOCK_SH) }

// Unlock's error is moot: closing the file releases the lock anyway.
func Unlock(f *os.File) { syscall.Flock(int(f.Fd()), syscall.LOCK_UN) }
