package server

import (
	"slices"
	"testing"
)

// A chat model lists the thinking variables its template reads; a base
// model or an encoder lists none, whatever the template reads.
func TestCapabilitiesNameTheThinkingSettings(t *testing.T) {
	for _, c := range []struct {
		chat, encoder, thinking, effort bool
		want, not                       []string
	}{
		{chat: true, thinking: true, want: []string{"chat", "thinking"}, not: []string{"reasoning_effort"}},
		{chat: true, effort: true, want: []string{"chat", "reasoning_effort"}, not: []string{"thinking"}},
		{chat: true, thinking: true, effort: true, want: []string{"thinking", "reasoning_effort"}},
		{chat: true, not: []string{"thinking", "reasoning_effort"}},
		{thinking: true, effort: true, not: []string{"chat", "thinking", "reasoning_effort"}},
		{chat: true, encoder: true, thinking: true, not: []string{"thinking"}},
	} {
		got := modelCapabilities(c.chat, false, c.encoder, c.encoder, c.thinking, c.effort)
		for _, w := range c.want {
			if !slices.Contains(got, w) {
				t.Errorf("%+v: %v lacks %s", c, got, w)
			}
		}
		for _, n := range c.not {
			if slices.Contains(got, n) {
				t.Errorf("%+v: %v has %s", c, got, n)
			}
		}
	}
}

// The /api format has one word for both: a template reading either thinking
// variable shows "thinking", once.
func TestTheAPIShowsThinkingOnce(t *testing.T) {
	for _, caps := range [][]string{{"chat", "thinking"}, {"chat", "reasoning_effort"}, {"thinking", "reasoning_effort"}} {
		got := apiCaps(ModelCard{Capabilities: caps})
		if n := len(slices.DeleteFunc(slices.Clone(got), func(s string) bool { return s != "thinking" })); n != 1 {
			t.Errorf("%v shows %v: thinking %d times", caps, got, n)
		}
	}
	if got := apiCaps(ModelCard{Capabilities: []string{"chat", "tools"}}); slices.Contains(got, "thinking") {
		t.Errorf("a template reading neither shows %v", got)
	}
}
