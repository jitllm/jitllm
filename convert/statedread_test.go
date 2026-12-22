package convert

import (
	"os"
	"slices"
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
	if err := StateFront(s.Config, s.Source, nil); err != nil {
		t.Fatalf("a real conversion's model-wide tensors are not all read: %v", err)
	}
	s.Tensors = append(s.Tensors, jlm.Tensor{Role: jlm.RoleRouter, Block: jlm.DenseBlock, Index: -1,
		Type: jlm.TypeF32, NDim: 2, Dims: [4]uint64{uint64(s.Config.NEmbd), uint64(s.Config.NEmbd)}})
	err := StateFront(s.Config, s.Source, nil)
	if err == nil {
		t.Fatal("a model-wide tensor no stated part reads converts")
	}
	if !strings.Contains(err.Error(), "no stated part reads") || !strings.Contains(err.Error(), jlm.RoleRouter.String()) {
		t.Errorf("the refusal does not name the tensor nothing reads: %v", err)
	}
	t.Logf("the violation: %v", err)
}

// TestAPoolingReadoutStatesNoHead pins the reason the exemption below is
// sound: the converter states a head program only where the readout reads
// logits (front.go's `reads`), and a pooling model gets a pool part in its
// place. So an embedding model's output projection is unbound by
// construction, not by a blind spot in readsEveryStated -- which is the other
// way a model-wide tensor goes unseen, the way ngram_token_embd did when a
// block's own pre-read bound it and the check did not look there.
func TestAPoolingReadoutStatesNoHead(t *testing.T) {
	p := testmodels.Path("tinyllama-1.1b-q3_K_M.gguf")
	if _, err := os.Stat(p); err != nil {
		testmodels.Missing(t, "%s", p)
	}
	for _, c := range []struct {
		what string
		pool jlm.Flags
		head bool
	}{
		{"a logits readout", 0, true},
		{"a mean pool", jlm.FlagPoolMean, false},
	} {
		s := ggufConverted(t, p, true)
		s.Config.Flags = (s.Config.Flags &^ (jlm.FlagPoolMean | jlm.FlagPoolCLS | jlm.FlagPoolLast)) | c.pool
		s.Config.Front = jlm.FrontGraphs{}
		if err := StateFront(s.Config, s.Source, nil); err != nil {
			t.Fatalf("%s: %v", c.what, err)
		}
		got := slices.Contains(s.Config.Front.Names, "head")
		if got != c.head {
			t.Errorf("%s: states a head = %v, want %v (parts %v)", c.what, got, c.head, s.Config.Front.Names)
		}
		if !c.head && !slices.Contains(s.Config.Front.Names, "pool") {
			t.Errorf("%s: states neither a head nor a pool: %v", c.what, s.Config.Front.Names)
		}
		t.Logf("%-18s pooling=%-5v parts=%v", c.what, s.Config.Flags.Pooling(), s.Config.Front.Names)
	}
}

// TestAHeadNoReadoutReadsMayGoUnread: only the head program reads the output
// projection, and it is stated only where the readout reads logits. A model
// whose readout pools its rows, and a token classifier reading its labels,
// get a pool or a tag part instead -- both of which read output_norm and not
// output. Their statements must still name a head tensor (parseModelJSON
// refuses a class-bearing statement that does not), so that head reaches the
// container unread, which is dead weight rather than a file nothing can run.
//
// The violation is the same unread head where a head program WAS stated: a
// logits readout reads its vocab through that very tensor, so a container
// missing it cannot be run and the refusal stands.
func TestAHeadNoReadoutReadsMayGoUnread(t *testing.T) {
	head := []jlm.Tensor{{Role: jlm.RoleOutput, Block: jlm.DenseBlock, Index: -1,
		Type: jlm.TypeF32, NDim: 2, Dims: [4]uint64{64, 64}}}
	for _, c := range []struct {
		what       string
		cfg        jlm.Config
		headStated bool
	}{
		{"a mean pool", jlm.Config{Flags: jlm.FlagPoolMean}, false},
		{"a CLS pool", jlm.Config{Flags: jlm.FlagPoolCLS}, false},
		{"a last-row pool", jlm.Config{Flags: jlm.FlagPoolLast}, false},
		{"a token classifier", jlm.Config{TokenLabels: []string{"O", "B"}}, false},
		{"a logits readout", jlm.Config{}, true},
	} {
		cfg := c.cfg
		err := readsEveryStated(&cfg, newSource(&jlm.Source{Config: &cfg, Tensors: head}), tensorNames{}, map[jlm.Role]bool{}, c.headStated)
		switch {
		case c.headStated && err == nil:
			t.Errorf("%s: a container missing the head its readout reads converts", c.what)
		case c.headStated:
			if !strings.Contains(err.Error(), jlm.RoleOutput.String()) {
				t.Errorf("%s: the refusal does not name the head: %v", c.what, err)
			}
			t.Logf("%s: the violation: %v", c.what, err)
		case err != nil:
			t.Errorf("%s: its unread head is refused: %v", c.what, err)
		}
	}
}
