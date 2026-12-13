// Package filelock takes an exclusive or a shared lock on an open file, across
// processes: flock on Unix, LockFileEx on Windows, nothing where neither
// exists. Closing the file releases it too.
package filelock
