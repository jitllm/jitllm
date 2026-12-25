package cpu

import "runtime"

// callError is ErrClosedCode's type.
type callError string

func (e callError) Error() string { return string(e) }

// ErrClosedCode is the error of a call on code that has been closed.
const ErrClosedCode callError = "jit: Call on closed code"

// Call enters the kernel with args in the first integer argument register:
// RDI on amd64, x0 on arm64.
//
// args must stay reachable for the whole call. It does, because it is an
// argument of this function and the assembly stub declares it as a pointer, so
// the GC sees it — but every pointer the kernel follows must be reachable from
// args itself, never smuggled in as a uintptr.
func (c *Code) Call(args *Args) error {
	if c.entry == nil {
		return ErrClosedCode
	}
	callKernel(c.entry, args)
	runtime.KeepAlive(c)
	runtime.KeepAlive(args)
	return nil
}

// CallLong is Call entered as a system call (callLong): for a call long
// enough that a stop of the world must not wait for it.
func (c *Code) CallLong(args *Args) error {
	if c.entry == nil {
		return ErrClosedCode
	}
	callLong(c.entry, args)
	runtime.KeepAlive(c)
	runtime.KeepAlive(args)
	return nil
}
