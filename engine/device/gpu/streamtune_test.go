package gpu

import (
	"testing"
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine/tune"
)

// TestGroupTunerClimbsToTheKnee feeds the fill tuner a cost curve with its
// minimum at 4 groups: it must climb 1 -> 2 -> 4, refuse 8, and hold 4; a
// knee below a ladder's start is reached by descending; a stated
// Config.StreamGroups is never tuned.
func TestGroupTunerClimbsToTheKnee(t *testing.T) {
	cost := map[int]time.Duration{1: 180, 2: 120, 4: 100, 8: 130, 16: 200}
	g := newDevice(&devShared{Config: &Config{}})
	for i := 0; i < 400; i++ {
		n := g.streamGroups(3)
		g.fillDone(cost[n] * time.Millisecond)
		if g.ftune.groups.settled() {
			break
		}
	}
	if !g.ftune.groups.settled() || g.ftune.groups.bestValue() != 4 || g.StreamGroupsTuned != 4 {
		t.Fatalf("settled %v on %d groups (reported %d), want 4", g.ftune.groups.settled(), g.ftune.groups.bestValue(), g.StreamGroupsTuned)
	}
	// Then the half: a curve with its knee at 8 MiB, below the start, the
	// group count held.
	hcost := map[int]time.Duration{4 << 20: 130, 8 << 20: 100, 12 << 20: 110, 16 << 20: 120, 32 << 20: 150}
	for i := 0; i < 400; i++ {
		g.streamGroups(3)
		g.fillDone(hcost[g.pinHalfBytes()] * time.Millisecond)
		if g.ftune.half.settled() {
			break
		}
	}
	if !g.ftune.half.settled() || g.StreamPinHalfTuned != 8<<20 {
		t.Fatalf("the half settled %v on %d, want %d", g.ftune.half.settled(), g.StreamPinHalfTuned, 8<<20)
	}
	// Then the threshold: falling all the way to the lowest rung.
	dcost := map[int]time.Duration{256 << 10: 80, 512 << 10: 90, 1 << 20: 100, 2 << 20: 105, 4 << 20: 110}
	for i := 0; i < 400; i++ {
		g.streamGroups(3)
		g.fillDone(dcost[g.directBytes()] * time.Millisecond)
	}
	if !g.ftune.direct.settled() || g.StreamDirectTuned != 256<<10 {
		t.Fatalf("the threshold settled %v on %d, want %d", g.ftune.direct.settled(), g.StreamDirectTuned, 256<<10)
	}
	// A rung above the start that wins is climbed past, and the ladder never
	// turns back down after it has moved.
	up := newLadder([]int{1, 2, 4, 8}, 2)
	ucost := map[int]time.Duration{1: 90, 2: 100, 4: 80, 8: 85}
	up.per = 1
	for i := 0; i < 400 && !up.settled(); i++ {
		up.done(ucost[up.value()] * time.Millisecond)
	}
	if up.bestValue() != 4 {
		t.Fatalf("the climbing ladder settled on %d, want 4", up.bestValue())
	}
	// A flat cost, clean or noisy, settles at the start: noise is not a loss.
	for _, jit := range []float64{0, 0.4} {
		flat := newLadder([]int{1, 2, 4, 8}, 2)
		flat.per = 1
		x := uint32(7)
		for i := 0; i < 400 && !flat.settled(); i++ {
			x = x*1664525 + 1013904223
			if flat.value() < 2 {
				t.Fatalf("jitter %v: a flat cost walked down to %d", jit, flat.value())
			}
			flat.done(time.Duration(float64(100*time.Millisecond) * (1 + jit*(float64(x>>8)/(1<<24)-0.5))))
		}
		if !flat.settled() || flat.bestValue() != 2 {
			t.Fatalf("jitter %v: a flat cost settled %v on %d, want 2", jit, flat.settled(), flat.bestValue())
		}
	}
	f := newDevice(&devShared{Config: &Config{StreamGroups: 2}})
	for i := 0; i < 50; i++ {
		f.fillDone(cost[f.streamGroups(3)] * time.Millisecond)
	}
	if f.streamGroups(3) != 2 {
		t.Fatal("a stated group count was tuned")
	}
}

// namedCard is a card with a UUID and a driver, all the tune store reads of
// one.
type namedCard struct {
	backend.Device
	uuid, driver string
}

func (c namedCard) API() string { return "ptx" }
func (c namedCard) Identity() backend.Identity {
	return backend.Identity{Key: "uuid:" + c.uuid, Source: "test"}
}
func (c namedCard) DriverVersion() string { return c.driver }

// TestTheFillTunerResumesItsAnswers tunes the fill's three ladders on one
// card into a tune store, then holds a second tier on the same card, driver
// and sheet bytes to starting at those answers with no fill timed, and one
// on another driver or of other sheets to tuning again.
func TestTheFillTunerResumesItsAnswers(t *testing.T) {
	st := tune.New(tune.NewMemory())
	gcost := map[int]time.Duration{1: 180, 2: 120, 4: 100, 8: 130, 16: 200}
	hcost := map[int]time.Duration{4 << 20: 130, 8 << 20: 100, 12 << 20: 110, 16 << 20: 120, 32 << 20: 150}
	dcost := map[int]time.Duration{256 << 10: 80, 512 << 10: 90, 1 << 20: 100, 2 << 20: 105, 4 << 20: 110}
	run := func(dev backend.Device, sheet int) *devTier {
		g := newDevice(&devShared{Config: &Config{kb: knobs{store: st}}})
		g.dev, g.fillSheet = dev, sheet
		for i := 0; i < 1200; i++ {
			g.streamGroups(3)
			g.fillDone((gcost[g.streamGroups(3)] + hcost[g.pinHalfBytes()] + dcost[g.directBytes()]) * time.Millisecond)
		}
		return g
	}
	a := namedCard{uuid: "aa", driver: "cuda13000"}
	first := run(a, 1<<20)
	if first.StreamTuneFills == 0 || first.StreamGroupsTuned != 4 || first.StreamPinHalfTuned != 8<<20 || first.StreamDirectTuned == 0 {
		t.Fatalf("the first tier timed %d fills and settled on %d groups, a %d-byte half, %d direct",
			first.StreamTuneFills, first.StreamGroupsTuned, first.StreamPinHalfTuned, first.StreamDirectTuned)
	}
	second := run(a, 1<<20)
	if second.StreamTuneFills != 0 || second.streamGroups(3) != 4 || second.pinHalfBytes() != 8<<20 || second.directBytes() != first.StreamDirectTuned {
		t.Fatalf("the second tier timed %d fills and runs %d groups, a %d-byte half, %d direct",
			second.StreamTuneFills, second.streamGroups(3), second.pinHalfBytes(), second.directBytes())
	}
	for _, x := range []struct {
		dev   backend.Device
		sheet int
	}{{namedCard{uuid: "aa", driver: "cuda13010"}, 1 << 20}, {namedCard{uuid: "bb", driver: "cuda13000"}, 1 << 20}, {a, 2 << 20}} {
		if g := run(x.dev, x.sheet); g.StreamTuneFills == 0 {
			t.Fatalf("%+v at %d sheet bytes timed no fill", x.dev, x.sheet)
		}
	}
}
