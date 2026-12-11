package model

import (
	"strings"
	"testing"
)

// TestReasoningStreamSplitsAtEveryCut: a reply cut into pushes of every
// width resolves to the same reasoning and answer as the whole reply, the
// marks on neither side, each side trimmed, and two blocks two thoughts.
func TestReasoningStreamSplitsAtEveryCut(t *testing.T) {
	reply := "\n plan one\n</think>\n\nThe answer<think>second</think> tail"
	const think, answer = "plan one\n\nsecond", "The answer tail"
	if th, an := SplitReasoning(reply, "<think>", "</think>", true); th != think || an != answer {
		t.Fatalf("whole: reasoning %q answer %q, want %q and %q", th, an, think, answer)
	}
	for w := 1; w <= len(reply); w++ {
		r := NewTextReasoningStream("<think>", "</think>", true)
		var th, an strings.Builder
		for i := 0; i < len(reply); i += w {
			for _, p := range r.PushText(reply[i:min(i+w, len(reply))]) {
				an.WriteString(p.Chat)
			}
			got := r.Thought()
			if strings.Contains(got, "<") || strings.Contains(an.String(), "<") {
				t.Fatalf("width %d: a mark leaked: reasoning %q answer %q", w, got, an.String())
			}
			th.WriteString(got)
		}
		for _, p := range r.Finish() {
			an.WriteString(p.Chat)
		}
		th.WriteString(r.Thought())
		if th.String() != think || an.String() != answer {
			t.Fatalf("width %d: reasoning %q answer %q, want %q and %q", w, th.String(), an.String(), think, answer)
		}
	}
}

// TestReasoningStreamReadsMarksInTheRawText: marks written in control
// tokens, whose chat text is empty or another spelling, are found in the
// raw text, and the tokens of a mark show on neither side.
func TestReasoningStreamReadsMarksInTheRawText(t *testing.T) {
	type piece struct{ raw, chat string }
	for _, c := range []struct {
		name        string
		open, close string
		inside      bool
		pieces      []piece
	}{
		{"control close", "<think>", "</think>", true,
			[]piece{{"step", "step"}, {" two", " two"}, {"</think>", ""}, {"\n\n", "\n\n"}, {"Done", "Done"}}},
		{"harmony", "<|channel|>analysis<|message|>", "<|end|>", false,
			[]piece{{"<|channel|>", ""}, {"analysis", ""}, {"<|message|>", "<think>"}, {"step two", "step two"},
				{"<|end|>", "</think>"}, {"<|start|>", ""}, {"assistant", ""}, {"<|channel|>", ""}, {"final", ""},
				{"<|message|>", ""}, {"Done", "Done"}}},
	} {
		r := NewTextReasoningStream(c.open, c.close, c.inside)
		var an strings.Builder
		for _, p := range c.pieces {
			for _, q := range r.PushPiece(p.raw, p.chat) {
				an.WriteString(q.Chat)
			}
		}
		for _, q := range r.Finish() {
			an.WriteString(q.Chat)
		}
		if th := r.Thought(); th != "step two" || an.String() != "Done" {
			t.Errorf("%s: reasoning %q answer %q, want %q and %q", c.name, th, an.String(), "step two", "Done")
		}
	}
}

// TestReasoningStreamHoldsAMarksStart: text that may begin a mark waits for
// the next push, and is the answer's when the mark never comes.
func TestReasoningStreamHoldsAMarksStart(t *testing.T) {
	r := NewTextReasoningStream("<think>", "</think>", false)
	if ps := r.PushText("a <thi"); len(ps) != 1 || ps[0].Chat != "a " {
		t.Fatalf("pushed %+v, want the text before the partial mark", ps)
	}
	if ps := r.PushText("n"); len(ps) != 0 {
		t.Fatalf("pushed %+v, want nothing while the mark may still close", ps)
	}
	var an strings.Builder
	for _, p := range r.Finish() {
		an.WriteString(p.Chat)
	}
	if an.String() != "<thin" || r.Thought() != "" {
		t.Fatalf("finished %q, want the held text as the answer", an.String())
	}
}
