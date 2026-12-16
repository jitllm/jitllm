package cpu

import (
	"testing"

	"github.com/jitllm/jitllm/composer/a64"
)

// storeConstCode is a kernel that stores v at Args.Scr, the same length for
// every v.
func storeConstCode(t testing.TB, v uint32) []byte {
	var a a64.A64
	a.LDRx(a64.X1, a64.X0, 56)
	a.MOVimm(a64.X2, 0)
	a.MOVK(a64.X2, uint16(v), 0)
	a.MOVK(a64.X2, uint16(v>>16), 1)
	a.STRx(a64.X2, a64.X1, 0)
	a.RET()
	b, err := a.Bytes()
	if err != nil {
		t.Fatal(err)
	}
	return b
}
