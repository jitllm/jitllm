//go:build !unix && !windows

package filelock

import "os"

// Lock is a no-op where there is no file lock to take.
func Lock(f *os.File) error { return nil }

func RLock(f *os.File) error { return nil }

func Unlock(f *os.File) {}
