package model

import (
	"strings"
	"unicode"

	"github.com/jitllm/jitllm/tok"
)

// ReasoningStream separates a reply's reasoning from its answer as it
// streams: the text between the marks its tool form states (ThinkOpen and
// ThinkClose, <think> and </think> where it states none), read in the raw
// text with control tokens spelled out, as ToolStream reads calls. What it
// returns is the chat text a person reads (tok.ChatStream), the marks left
// out. Two blocks of reasoning are two thoughts, joined by a newline. Each
// side is trimmed of the white space it opens and closes with, which a
// stream holds back until text follows it.
type ReasoningStream struct {
	open, close string
	v           *tok.Vocab
	cs          *tok.ChatStream
	inside      bool

	raw    strings.Builder
	pieces []toolPiece
	// at is how far the raw text has been resolved; next is the first piece
	// not wholly resolved.
	at, next int
	// thought is the reasoning since Thought last took it; wrote says any
	// reasoning was written, for the newline a second block opens with.
	thought      strings.Builder
	think        trimmed
	wrote        bool
	answerOpened bool
}

// ReasonPiece is one token's share of the answer, as ToolStream reads it:
// its raw text and its chat text.
type ReasonPiece struct{ Raw, Chat string }

// NewReasoningStream reads a reply of this model's for its reasoning, given
// the end of its prompt as raw text (tok.Vocab.Literal): inside a block when
// the prompt opened one. nil when the reply does not reason: the template
// writes no such block and the prompt opened none, or the prompt wrote it
// already closed (a template's thinking switched off).
func (m *Model) NewReasoningStream(prompt string) *ReasoningStream {
	r := newReasoning(m, prompt)
	if r != nil {
		r.v, r.cs = m.Vocab, m.Vocab.NewChatStream()
	}
	return r
}

func newReasoning(m *Model, prompt string) *ReasoningStream {
	syn, err := m.ToolSyntax()
	if err != nil {
		syn = ToolSyntax{}
	}
	src, _ := m.ChatTemplateFor(false, false)
	reason := syn.Reasoning(src, prompt)
	if reason == ReasonNone {
		return nil
	}
	open, close := syn.thinkMarks()
	if open == "" || close == "" {
		return nil
	}
	return &ReasoningStream{open: open, close: close, inside: reason == ReasonInside}
}

// NewTextReasoningStream reads text pushes between open and close, starting
// inside a block when inside is set.
func NewTextReasoningStream(open, close string, inside bool) *ReasoningStream {
	return &ReasoningStream{open: open, close: close, inside: inside}
}

// SplitReasoning separates a whole reply's reasoning, between open and
// close, from its answer. A close before any open means the prompt opened
// the block, for a caller that cannot tell (inside unset).
func SplitReasoning(s, open, close string, inside bool) (think, answer string) {
	if c := strings.Index(s, close); !inside && c >= 0 {
		if o := strings.Index(s, open); o < 0 || o > c {
			inside = true
		}
	}
	r := NewTextReasoningStream(open, close, inside)
	var a strings.Builder
	for _, p := range r.PushText(s) {
		a.WriteString(p.Chat)
	}
	for _, p := range r.Finish() {
		a.WriteString(p.Chat)
	}
	return r.Thought(), strings.TrimSpace(a.String())
}

// Next takes the next token of the reply and returns the answer's text it
// adds; its reasoning waits for Thought.
func (r *ReasoningStream) Next(id int32) string {
	var b strings.Builder
	for _, p := range r.Push(id) {
		b.WriteString(p.Chat)
	}
	return b.String()
}

// Push takes the next token of the reply and returns the answer's pieces it
// resolves.
func (r *ReasoningStream) Push(id int32) []ReasonPiece {
	return r.add(r.v.Literal(id), r.cs.Next(id))
}

// PushText takes the next text of the reply.
func (r *ReasoningStream) PushText(s string) []ReasonPiece { return r.add(s, s) }

// PushPiece takes a token whose raw and chat text the caller decoded.
func (r *ReasoningStream) PushPiece(raw, chat string) []ReasonPiece { return r.add(raw, chat) }

// Thought returns the reasoning resolved since it was last asked.
func (r *ReasoningStream) Thought() string {
	s := r.thought.String()
	r.thought.Reset()
	return s
}

// Finish ends the reply: whatever was held for a mark that never came goes
// where the reply stood, and the answer's pieces it held are returned.
func (r *ReasoningStream) Finish() []ReasonPiece {
	var out []ReasonPiece
	r.flush(r.raw.Len(), &out)
	return out
}

func (r *ReasoningStream) add(raw, chat string) []ReasonPiece {
	st := r.raw.Len()
	r.raw.WriteString(raw)
	r.pieces = append(r.pieces, toolPiece{start: st, end: r.raw.Len(), chat: chat, plain: raw == chat})
	var out []ReasonPiece
	for {
		text := r.raw.String()
		mark := r.open
		if r.inside {
			mark = r.close
		}
		i := strings.Index(text[r.at:], mark)
		if i < 0 {
			r.flush(len(text)-heldFor(text[r.at:], mark), &out)
			return out
		}
		at := r.at + i
		r.flush(at, &out)
		r.skip(at + len(mark))
		r.inside = !r.inside
		if r.inside && r.wrote {
			r.write("\n", &out)
		}
	}
}

// heldFor is how many bytes s ends with that may begin mark.
func heldFor(s, mark string) int {
	for n := min(len(mark)-1, len(s)); n > 0; n-- {
		if strings.HasSuffix(s, mark[:n]) {
			return n
		}
	}
	return 0
}

// flush resolves the raw text [at, to) to the side the reply stands on: a
// plain piece cut at the byte, any other whole once it has wholly arrived
// and only when no mark took its start.
func (r *ReasoningStream) flush(to int, out *[]ReasonPiece) {
	text := r.raw.String()
	for r.next < len(r.pieces) {
		p := r.pieces[r.next]
		if p.plain {
			if lo, hi := max(p.start, r.at), min(p.end, to); hi > lo {
				r.write(text[lo:hi], out)
			}
			if p.end <= to {
				r.next++
				continue
			}
			r.at = max(r.at, to)
			return
		}
		if p.end > to {
			r.at = max(r.at, min(p.start, to))
			return
		}
		if p.start >= r.at {
			r.writePiece(text[p.start:p.end], p.chat, out)
		}
		r.next++
	}
	r.at = max(r.at, to)
}

// skip drops a mark ending at raw offset end: the pieces it covers are
// markup, shown on neither side.
func (r *ReasoningStream) skip(end int) {
	for r.next < len(r.pieces) && r.pieces[r.next].end <= end {
		r.next++
	}
	r.at = end
}

func (r *ReasoningStream) write(s string, out *[]ReasonPiece) { r.writePiece(s, s, out) }

func (r *ReasoningStream) writePiece(raw, chat string, out *[]ReasonPiece) {
	if r.inside {
		r.wrote = r.wrote || chat != ""
		r.thought.WriteString(r.think.add(chat))
		return
	}
	if !r.answerOpened && raw == chat {
		chat = strings.TrimLeftFunc(chat, unicode.IsSpace)
		raw = chat
	}
	if chat == "" && raw == "" {
		return
	}
	r.answerOpened = r.answerOpened || chat != ""
	*out = append(*out, ReasonPiece{Raw: raw, Chat: chat})
}

// trimmed is a side's text with the white space it opens with dropped and
// the white space it ends on held until text follows it.
type trimmed struct {
	started bool
	held    string
}

func (t *trimmed) add(s string) string {
	if !t.started {
		s = strings.TrimLeftFunc(s, unicode.IsSpace)
		if s == "" {
			return ""
		}
		t.started = true
	}
	body := strings.TrimRightFunc(s, unicode.IsSpace)
	if body == "" {
		t.held += s
		return ""
	}
	out := t.held + body
	t.held = s[len(body):]
	return out
}
