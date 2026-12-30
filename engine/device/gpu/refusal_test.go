package gpu

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/nn"
)

// TestARefusalNamesItsOwnCall: a session's call that refuses reads its own
// reason, not one an earlier call left -- here a block on no device, after
// the session's placement recorded a refusal of its own.
func TestARefusalNamesItsOwnCall(t *testing.T) {
	g, err := New([]Slot{{Dev: &fakeDev{}, Bytes: 1 << 20}}, WithDeviceTune(TuneOff))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(g.Close)
	s, ok := g.Attach().(*gpuSession)
	if !ok {
		t.Fatal("Attach gave no session of this GPU")
	}
	const left = "an earlier call's refusal"
	v := g.devs[0].as(s.sid)
	if v == nil {
		t.Fatal("the session has no view of the card")
	}
	v.mu.Lock()
	v.fail(left)
	v.mu.Unlock()
	v.done()
	if s.Err() != left {
		t.Fatalf("the session reads %q after the earlier refusal, want %q: the gate proves nothing", s.Err(), left)
	}
	if s.Layers(0, 1, 0, 1, make([]float32, 8), nn.RopeTables{}, nil) {
		t.Fatal("a block on no device ran")
	}
	if why := s.Err(); why == left || !strings.Contains(why, "block 0") {
		t.Fatalf("a call for a block on no device refuses with %q, want its own reason naming block 0", why)
	}
}
