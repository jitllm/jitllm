package session

import (
	"strings"
	"testing"
)

func TestTheThinkingControlCycles(t *testing.T) {
	thinks := []string{"low", "medium", "high"}
	var got []string
	for s, i := "", 0; i < 4; i++ {
		s = NextThink(s, thinks)
		got = append(got, ThinkLabel(s))
	}
	if g, want := strings.Join(got, " "), "low medium high auto"; g != want {
		t.Errorf("cycle %q, want %q", g, want)
	}
	if ThinkFor("high", []string{"on", "off"}) != "" || ThinkFor("off", []string{"on", "off"}) != "off" {
		t.Error("a setting the model does not take was kept")
	}
	if NextThink("", nil) != "" || NextThink("on", nil) != "" {
		t.Error("a model with no settings has a next one")
	}
}
