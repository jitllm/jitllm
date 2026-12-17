package convert

import (
	"os"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestEveryStatedTensorIsRead: a container that would hold a model-wide
// tensor no stated part binds is refused at conversion, by the tensor's
// role. What no program reads cannot be run, and this is where a file is in
// front of a person -- the check used to sit in the code generator
// (composer.unread), which made the composer reason about what a model ought
// to carry rather than compile the program it was handed.
//
// The control is a real conversion: every model-wide tensor tinyllama stores
// is bound by a stated part or by a block's graph. The violation is one more
// such tensor, of a role no program of a dense model binds at all -- a
// mixture's router, which tinyllama has none of.
func TestEveryStatedTensorIsRead(t *testing.T) {
	p := testmodels.Path("tinyllama-1.1b-q3_K_M.gguf")
	if _, err := os.Stat(p); err != nil {
		testmodels.Missing(t, "%s", p)
	}
	s := ggufConverted(t, p, true)
	if len(s.Tensors) == 0 {
		t.Fatal("the conversion stated no tensors, so this gate proves nothing")
	}
	if err := StateFront(s.Config, s, nil); err != nil {
		t.Fatalf("a real conversion's model-wide tensors are not all read: %v", err)
	}
	s.Tensors = append(s.Tensors, jlm.Tensor{Role: jlm.RoleRouter, Block: jlm.DenseBlock, Index: -1,
		Type: jlm.TypeF32, NDim: 2, Dims: [4]uint64{uint64(s.Config.NEmbd), uint64(s.Config.NEmbd)}})
	err := StateFront(s.Config, s, nil)
	if err == nil {
		t.Fatal("a model-wide tensor no stated part reads converts")
	}
	if !strings.Contains(err.Error(), "no stated part reads") || !strings.Contains(err.Error(), jlm.RoleRouter.String()) {
		t.Errorf("the refusal does not name the tensor nothing reads: %v", err)
	}
	t.Logf("the violation: %v", err)
}
