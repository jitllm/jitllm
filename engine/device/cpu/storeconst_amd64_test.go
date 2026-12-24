package cpu

import (
	"testing"

	"github.com/jitllm/jitllm/composer/x86"
)

// storeConstCode is a kernel that stores v at Args.Scr, the same length for
// every v.
func storeConstCode(t testing.TB, v uint32) []byte {
	var a x86.Buf
	a.DeclareISA(x86.ISASSE2)
	a.MOVLoad(x86.RCX, x86.At(x86.RDI, 56))
	a.MOVimm(x86.RAX, int64(int32(v)))
	a.MOVStore(x86.At(x86.RCX, 0), x86.RAX)
	a.RET()
	return asmBytes(t, &a)
}
