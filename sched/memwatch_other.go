//go:build !linux && !darwin && !windows

package sched

// MemWatch has nothing to read on this platform: Read is 0, unknown.
type MemWatch struct{}

func NewMemWatch() *MemWatch                   { return &MemWatch{} }
func (w *MemWatch) Read() (free, total uint64) { return 0, 0 }
func (w *MemWatch) Close()                     {}
