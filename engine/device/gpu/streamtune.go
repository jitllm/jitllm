package gpu

import (
	"fmt"
	"os"
	"slices"
	"strconv"
	"time"

	"github.com/jitllm/jitllm/engine/tune"
)

// The streamed fill's knobs are measured, not tabulated: how many groups a
// selection is split into (more reads in flight behind the transfers, more
// pipeline restarts), the size of each page-locked half (the first half of
// every group is copied before any transfer starts), and the plane size from
// which a sheet is sent from its frame rather than gathered. On Kimi-K3 over
// the V100s 4 groups beat 1 and 16 lost to both, and a 12 MiB half beat 32
// (placement.md 16c); where each knee sits is the disk's, the link's and the
// sheet size's.
//
// Each knob is a ladderTuner, run one after another so a run measures one knob:
// paired duels of the incumbent against the next rung, interleaved in ABBA
// quads so drift cancels, climbing while the challenger wins by more than the
// margin. Where the first rung above the start loses by more than the margin,
// the ladder descends the same way, so the start is where the search begins and
// any rung can be reached. A run is one token's fills on this device, so both
// arms see the same blocks.
type ladderTuner struct {
	vals         []int
	best, chal   int // rungs; chal -1 once settled
	start        int
	cur          int
	step         int  // +1 climbing, -1 descending
	moved        bool // a challenger has won
	per, n, turn int
	t            time.Duration
	quad         [4]time.Duration
	rat          []float64
}

const (
	ladderRound  = 6    // paired ratios per duel
	ladderMargin = 0.98 // a challenger must be >2% faster
	ladderMaxIQR = 0.10
	// streamGroupsTop is the group ladder's widest rung.
	streamGroupsTop = 16
)

// newLadder starts at the highest rung not above start.
func newLadder(vals []int, start int) *ladderTuner {
	b := 0
	for i, v := range vals {
		if v <= start {
			b = i
		}
	}
	t := &ladderTuner{vals: vals, best: b, chal: b + 1, start: b, cur: b, step: 1, rat: make([]float64, 0, ladderRound+1)}
	if t.chal >= len(vals) {
		t.chal, t.step = b-1, -1
	}
	return t
}

func (t *ladderTuner) value() int     { return t.vals[t.cur] }
func (t *ladderTuner) settled() bool  { return t.chal < 0 }
func (t *ladderTuner) bestValue() int { return t.vals[t.best] }

// The ladder as a tune.Search: the store resumes its answer and keeps it.
func (t *ladderTuner) Setting() int            { return t.value() }
func (t *ladderTuner) Observe(seconds float64) { t.done(time.Duration(seconds * float64(time.Second))) }
func (t *ladderTuner) Settled() bool           { return t.settled() }
func (t *ladderTuner) Best() int               { return t.bestValue() }

// Settle ends the ladder at rung value v, false where no rung is v.
func (t *ladderTuner) Settle(v int) bool {
	for i, x := range t.vals {
		if x == v {
			t.best, t.cur, t.chal = i, i, -1
			return true
		}
	}
	return false
}

// done charges one fill's wall and moves the tuner on at the end of a run.
func (t *ladderTuner) done(d time.Duration) {
	if t.settled() {
		return
	}
	t.t += d
	if t.n++; t.n < t.per {
		return
	}
	q := t.turn % 4
	t.quad[q], t.n, t.t = t.t, 0, 0
	t.turn++
	if q == 3 {
		// Incumbent at 0 and 3, challenger at 1 and 2: time ratios, so below
		// one is the challenger faster.
		t.rat = append(t.rat, float64(t.quad[1])/float64(t.quad[0]), float64(t.quad[2])/float64(t.quad[3]))
		if len(t.rat) >= ladderRound {
			med, iqr := medianIQRf(t.rat)
			t.rat = t.rat[:0]
			switch {
			case iqr/med <= ladderMaxIQR && med < ladderMargin:
				t.best, t.moved = t.chal, true
				if t.chal += t.step; t.chal < 0 || t.chal >= len(t.vals) {
					t.chal = -1
				}
			case !t.moved && t.step > 0 && t.best > 0 && iqr/med <= ladderMaxIQR && med*ladderMargin > 1:
				t.chal, t.step = t.best-1, -1
			default:
				t.chal = -1
			}
		}
	}
	if t.settled() {
		t.cur = t.best
	} else if p := t.turn % 4; p == 1 || p == 2 {
		t.cur = t.chal
	} else {
		t.cur = t.best
	}
}

// fillTune is the device's three ladders, tuned in turn, and the keys their
// answers are kept under in the tune store, none where the store or the
// card's identity is not known.
type fillTune struct {
	groups, half, direct *ladderTuner
	keys                 [3]tune.Key
	keep                 bool
}

// fillRev is the fill ladders' revision in the tune store.
const fillRev = 1

// tune returns the fill tuner, made on first use; per is the device's
// streamed blocks, one run's worth of fills. Each ladder starts settled at
// the answer the tune store holds of this card, its driver and the sheet
// bytes a fill moves (g.fillSheet), where it holds one.
func (g *devTier) tune(per int) *fillTune {
	if g.ftune == nil {
		f := &fillTune{
			groups: newLadder([]int{1, 2, 4, 8, streamGroupsTop}, max(g.StreamGroupsStart, 1)),
			half:   newLadder([]int{4 << 20, 8 << 20, 12 << 20, 16 << 20, 32 << 20}, pinHalf),
			direct: newLadder([]int{256 << 10, 512 << 10, 1 << 20, 2 << 20, 4 << 20}, directSheet),
		}
		if g.kb.store != nil && g.dev != nil {
			shape := "sheet=" + strconv.Itoa(g.fillSheet)
			for i, name := range []string{"gpu.fill.groups", "gpu.fill.half", "gpu.fill.direct"} {
				f.keys[i], f.keep = tune.CardKey(g.dev, name, fillRev, shape)
			}
		}
		for i, l := range f.ladders() {
			if f.keep {
				tune.Resume(g.kb.store.Entries(), f.keys[i], l)
			}
		}
		g.ftune = f
	}
	f := g.ftune
	for _, l := range []*ladderTuner{f.groups, f.half, f.direct} {
		l.per = max(per, 1)
	}
	return f
}

// streamGroups is the group count for this fill: Config.StreamGroups when
// set, else the tuner's.
func (g *devTier) streamGroups(per int) int {
	if g.StreamGroups != 0 {
		return g.StreamGroups
	}
	return g.tune(per).groups.value()
}

// pinHalfBytes is the page-locked half's size: Config.StreamPinHalf when set,
// else the tuner's.
func (g *devTier) pinHalfBytes() int {
	if g.StreamPinHalf > 0 {
		return g.StreamPinHalf
	}
	if f := g.ftune; f != nil {
		return f.half.value()
	}
	return pinHalf
}

// directBytes is the direct-send threshold: Config.StreamDirectBytes when set,
// else the tuner's.
func (g *devTier) directBytes() int {
	if g.StreamDirectBytes > 0 {
		return g.StreamDirectBytes
	}
	if f := g.ftune; f != nil {
		return f.direct.value()
	}
	return directSheet
}

// fillDone charges one fill's wall to whichever ladder is tuning: the group
// count, then the half, then the threshold, each unless stated.
func (g *devTier) fillDone(d time.Duration) {
	f := g.ftune
	if f == nil {
		return
	}
	var l *ladderTuner
	switch {
	case g.StreamGroups == 0 && !f.groups.settled():
		l = f.groups
	case g.StreamPinHalf == 0 && !f.half.settled():
		l = f.half
	case g.StreamDirectBytes == 0 && !f.direct.settled():
		l = f.direct
	}
	if l != nil {
		g.StreamTuneFills++
		if l.cur != l.best {
			g.StreamTuneChal++
		}
		if l.cur < l.start {
			g.StreamTuneBelow++
		}
		step := l.step
		l.done(d)
		if step > 0 && l.step < 0 {
			g.StreamTuneDescents++
		}
		if l.settled() && f.keep {
			f.kept(g, l)
		}
	}
	if g.StreamGroups == 0 {
		g.StreamGroupsTuned = f.groups.bestValue()
	}
	g.StreamPinHalfTuned = f.half.bestValue()
	g.StreamDirectTuned = f.direct.bestValue()
}

// ladders is the three ladders, in the order they are tuned.
func (f *fillTune) ladders() [3]*ladderTuner { return [3]*ladderTuner{f.groups, f.half, f.direct} }

// kept saves ladder l's answer, just settled, in the tune store; a save that
// fails leaves the next start to tune it again.
func (f *fillTune) kept(g *devTier, l *ladderTuner) {
	for i, x := range f.ladders() {
		if x == l {
			if err := tune.Keep(g.kb.store.Entries(), f.keys[i], l); err != nil && g.kb.verbose {
				fmt.Fprintf(os.Stderr, "jitllm: the fill tuner's answer was not kept: %v\n", err)
			}
		}
	}
}

// medianIQRf sorts v in place: a fill's tuner reads its ratios once.
func medianIQRf(v []float64) (med, iqr float64) {
	slices.Sort(v)
	at := func(f float64) float64 { return v[int(f*float64(len(v)-1))] }
	return at(0.5), at(0.75) - at(0.25)
}
