package cpu

import (
	"testing"

	"github.com/jitllm/jitllm/composer/a64"
)

// spinCode is a kernel that counts Args.Rows down to zero and returns: a
// call as long as the caller asks, with no safe point inside it.
func spinCode(t testing.TB) []byte {
	var a a64.A64
	a.LDRx(a64.X1, a64.X0, 32)
	l := a.Label()
	a.Bind(l)
	a.SUBimm(a64.X1, a64.X1, 1)
	a.CBNZ(a64.X1, l)
	a.RET()
	b, err := a.Bytes()
	if err != nil {
		t.Fatal(err)
	}
	return b
}
