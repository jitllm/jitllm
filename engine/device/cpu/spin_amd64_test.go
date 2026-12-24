package cpu

import (
	"testing"

	"github.com/jitllm/jitllm/composer/x86"
)

// spinCode is a kernel that counts Args.Rows down to zero and returns: a
// call as long as the caller asks, with no safe point inside it.
func spinCode(t testing.TB) []byte {
	var a x86.Buf
	a.DeclareISA(x86.ISASSE2)
	a.MOVLoad(x86.RAX, x86.At(x86.RDI, 32))
	l := a.Label()
	a.Bind(l)
	a.DEC(x86.RAX)
	a.JNZ(l)
	a.RET()
	return asmBytes(t, &a)
}
