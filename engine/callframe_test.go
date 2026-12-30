package engine

import (
	"fmt"
	"image"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/model"
)

// TestACallLeavesTheSequenceAsItWas: a picture's call runs on the instance
// the prompt is on, in a frame and session of its own, and leaves the
// instance's own as they were -- the same session and frame, the same
// position, the same view of the device -- after a call that encodes a
// picture and after one that fails partway. The next token decodes as it
// does on an instance that ran no call. Against a call that keeps the
// instance in its frame (callKept) it must fail.
func TestACallLeavesTheSequenceAsItWas(t *testing.T) {
	m, img := openSmolVLM(t)
	defer m.Close()
	ids := m.Vocab.Encode("A picture of", true)
	ctl := testInstance(t, m, 256)
	defer ctl.Close()
	lg, err := ctl.Prefill(ids)
	if err != nil {
		t.Fatal(err)
	}
	tok := int32(argmax(lg))
	want, err := ctl.Forward(tok)
	if err != nil {
		t.Fatal(err)
	}
	want = slices.Clone(want)
	if why := callLeaves(t, m, img, ids, tok, want, false); why != "" {
		t.Fatal(why)
	}
	if why := callLeaves(t, m, img, ids, tok, want, true); why == "" {
		t.Fatal("VIOLATION: a call keeping the instance in its frame left the sequence as it was: the gate cannot see it")
	} else {
		t.Logf("the violation: %s", why)
	}
}

// callLeaves prefills ids, runs a picture's call and a failing one, then
// decodes tok, and says how the instance's own sequence differs from what
// it was ("" for nothing); kept makes the calls keep their frame.
func callLeaves(t *testing.T, m *model.Model, img image.Image, ids []int32, tok int32, want []float32, kept bool) string {
	t.Helper()
	s := testInstance(t, m, 256)
	defer s.Close()
	if _, err := s.Prefill(ids); err != nil {
		t.Fatal(err)
	}
	sess, fr, view, pos := s.Session, s.callFrame, s.places[routeView], s.pos
	s.callKept = kept
	// The violation's instance is closed in its own frame.
	defer func() { s.Session, s.callFrame, s.places[routeView] = sess, fr, view }()
	check := func(after string) string {
		switch {
		case s.Session != sess:
			return after + ": the instance runs for another session"
		case s.callFrame != fr:
			return after + ": the instance runs in another frame"
		case s.places[routeView] != view:
			return after + ": the instance runs on another view of its device"
		case s.pos != pos:
			return fmt.Sprintf("%s: the sequence is at %d, was at %d", after, s.pos, pos)
		}
		return ""
	}
	if _, err := testEncodePicture(s, img); err != nil {
		t.Fatal(err)
	}
	if why := check("a picture's call"); why != "" {
		return why
	}
	sp, err := m.PictureSpan(img)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Encode(*sp.Input, make([]float32, 1), nil); err == nil {
		t.Fatal("a picture's call into one value did not fail")
	}
	if why := check("a failed call"); why != "" {
		return why
	}
	s.callKept = false
	got, err := s.Forward(tok)
	if err != nil {
		return fmt.Sprintf("the next token: %v", err)
	}
	for i := range want {
		if got[i] != want[i] {
			return fmt.Sprintf("the next token's logit %d is %g after the calls, %g with none", i, got[i], want[i])
		}
	}
	return ""
}
