package ptx

import (
	"strings"
	"testing"
)

func TestAZeroRegIsNotARegisterName(t *testing.T) {
	var r Reg
	if s := r.String(); strings.HasPrefix(s, "%r") || strings.HasPrefix(s, "%f") || s == "" {
		t.Fatalf("a zero Reg printed as %q, which reads as a register", s)
	}
}
