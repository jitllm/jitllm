package tok

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
)

// TestRetiredStagesAreRefused holds a container's stored stages to the kinds
// this build reads: a stage named for the pipeline it came from (codes 8 to
// 11, written before v32 stored every split as its pattern) is refused with
// the conversion that replaces it, and a code no build defined is refused
// too, never read as the name's table row. A pattern stage in the same
// vocabulary opens: the refusal is the stage's, not the vocabulary's.
func TestRetiredStagesAreRefused(t *testing.T) {
	vocab := func(k jlm.PreOpKind) *jlm.Vocab {
		toks := []string{"a", "b", "ab"}
		return &jlm.Vocab{Kind: jlm.VocabBPE, Tokens: toks, Kinds: make([]jlm.TokenKind, len(toks)),
			BOS: -1, EOS: -1, Unk: -1, Sep: -1, Pad: -1, Mask: -1, PreName: "hunyuan-dense",
			Merges: []jlm.Merge{{Left: "a", Right: "b"}},
			Pre:    []jlm.PreOp{{Kind: k, Pattern: `\p{N}{1,3}`, Behavior: "Isolated"}}}
	}
	if _, err := New(vocab(jlm.PrePattern)); err != nil {
		t.Fatalf("a pattern stage did not open: %v", err)
	}
	for k := jlm.PreRetiredLo; k <= jlm.PreRetiredHi; k++ {
		_, err := New(vocab(k))
		if err == nil || !strings.Contains(err.Error(), "jitllm convert") {
			t.Errorf("stage kind %d: %v, want a refusal naming jitllm convert", k, err)
		}
	}
	if _, err := New(vocab(200)); err == nil || !strings.Contains(err.Error(), "does not read") {
		t.Errorf("stage kind 200: %v, want a refusal", err)
	}
}

// TestAContainerWithNoStagesIsRefused: a BPE vocabulary that stored no
// pre-tokenizer stages is refused, whatever name it carries; stages are never
// looked up by name. A name the converter now resolves names the conversion;
// one it cannot names the caller's tokenizer.json.
func TestAContainerWithNoStagesIsRefused(t *testing.T) {
	for _, tc := range []struct{ name, want string }{
		{"llama-bpe", "jitllm convert"}, {"qwen2", "jitllm convert"}, {"gpt-2", "jitllm convert"},
		{"starcoder", "jitllm convert"}, {"default", "jitllm convert"}, {"dbrx", "jitllm convert"},
		{"jais", "jitllm convert"}, {"llama3", "jitllm convert"}, {"no-such-pre", "-tokenizer"},
	} {
		name, want := tc.name, tc.want
		toks := []string{"a", "b", "ab"}
		vc := &jlm.Vocab{Kind: jlm.VocabBPE, Tokens: toks, Kinds: make([]jlm.TokenKind, len(toks)),
			BOS: -1, EOS: -1, Unk: -1, Sep: -1, Pad: -1, Mask: -1, PreName: name,
			Merges: []jlm.Merge{{Left: "a", Right: "b"}}}
		if _, err := New(vc); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s with no stages: %v, want a refusal naming %s", name, err, want)
		}
		vc.Pre = []jlm.PreOp{{Kind: jlm.PrePattern, Pattern: `\p{N}{1,3}`, Behavior: "Isolated"}}
		if _, err := New(vc); err != nil {
			t.Errorf("%s with stages: %v", name, err)
		}
	}
}
