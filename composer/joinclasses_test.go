package composer

import (
	"testing"

	"github.com/jitllm/jitllm/composer/ir"
)

// The join takes two codes as one where they are deeply equal, whether or not
// their key tells them apart.
func TestJoinClassesAreDeepEquality(t *testing.T) {
	code := func(imm int64, comment string) PartCode {
		return PartCode{Code: Code{Name: "c", Lowered: Lowered{GPU: &ir.Kernel{Ops: []ir.Op{{Imm: imm}}, Comment: comment}}}}
	}
	// The third differs from the first in a field the key does not read.
	vec := []PartCode{code(1, "a"), code(2, "a"), code(1, "b")}
	mat := []PartCode{code(2, "a"), code(1, "b"), code(1, "a"), code(3, "a")}
	v, m := classes(vec, mat)
	if joinKeyOf(&vec[0]) != joinKeyOf(&vec[2]) {
		t.Fatal("the codes meant to share a key do not")
	}
	for i := range vec {
		for j := range mat {
			if got, want := v[i] == m[j], vec[i].GPU.Ops[0].Imm == mat[j].GPU.Ops[0].Imm && vec[i].GPU.Comment == mat[j].GPU.Comment; got != want {
				t.Errorf("vec %d and mat %d: one class %v, equal %v", i, j, got, want)
			}
		}
	}
}
