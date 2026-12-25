package engine

import (
	"fmt"
	"os"
	"slices"
	"sort"
	"strconv"
	"time"

	"github.com/jitllm/jitllm/engine/tune"
)

// The seam tuner: how many blocks belong on the device, decided by measurement.
//
// Unlike a kernel's tuner it cannot alternate per token: switching a placement costs
// a migration far larger than a token, so arms are runs of tokens with the
// migration between them, outside the timed window.
//
// It descends from the load-time placement ("as many as the card would take"),
// asking only whether fewer blocks would be faster, e.g. on a contended or slow
// device. It is off by default; see .notes/engineering-history/placement.md.
type seamTuner struct {
	on      bool
	settled bool

	cands []int // block counts to try, best first
	best  int
	chal  int

	warmup  int // tokens to skip before starting
	perRun  int // tokens in one timed run
	rounds  int // ABBA quads before deciding
	tok     int
	turn    int
	quad    [4]float64
	ratios  []float64
	runN    int
	runFrom time.Time
	verbose bool
	why     string // what settled it
	// warming and warmLeft skip the tokens just after a migration.
	warming  bool
	warmLeft int
	counting bool // a timed run is under way
	// runs counts the timed runs; key is its answer's in the tune store,
	// keep whether there is one, resumed whether it started from it.
	runs    int
	store   tune.Entries
	key     tune.Key
	keep    bool
	resumed bool
	placed  bool
}

// SeamTuneMargin is how much faster a challenger must be to be adopted. It is
// larger than a kernel tuner's because acting on the answer costs a migration, and
// a placement must not flap between two nearly-equal answers.
const SeamTuneMargin = 1.05

func (s *Instance) initSeamTuner() {
	if s.ld == nil || s.gpuLayers <= s.lo {
		return
	}
	full := s.gpuLayers
	cands := []int{full}
	for _, d := range []int{2, 4} {
		if n := full / d; n > 0 && n != cands[len(cands)-1] {
			cands = append(cands, n)
		}
	}
	cands = append(cands, 0)
	s.seam = &seamTuner{
		on:      true,
		cands:   cands,
		best:    full,
		chal:    cands[1],
		warmup:  s.opt.seamWarmup,
		perRun:  s.opt.seamRun,
		rounds:  s.opt.seamRounds,
		verbose: s.opt.seamVerbose,
	}
	s.seam.key, s.seam.keep = s.seamKey(full)
	s.seam.store = s.opt.tune.Entries()
	s.seam.resume()
}

// resume settles the tuner on the tune store's answer, where it holds one.
func (t *seamTuner) resume() {
	if t.keep && tune.Resume(t.store, t.key, t) {
		t.resumed = true
		t.why = "the tune store's answer"
	}
}

// seamRev is the seam tuner's revision in the tune store.
const seamRev = 1

// tuneKeyed is a device that keys its cards' answers in the tune store
// (gpu.GPU.TuneKey): the device SetDeviceLayers was handed, since the
// session view Attach makes of it keys nothing.
type tuneKeyed interface {
	TuneKey(i int, tuner string, rev int, shape string) (tune.Key, bool)
}

// seamKey is the seam tuner's answer's key in the tune store: the
// instance's first card, its driver, the CPU beside it, the model's shape
// and the blocks the card took; false where the store or either device is
// not known.
func (s *Instance) seamKey(full int) (tune.Key, bool) {
	tk, ok := s.device.(tuneKeyed)
	if s.opt.seamPeer == "" || !ok {
		return tune.Key{}, false
	}
	return tk.TuneKey(0, "seam", seamRev, tune.ModelShape(s.m.Container)+"|blocks="+strconv.Itoa(full)+"|"+s.opt.seamPeer)
}

// The seam tuner as a tune.Search over its candidates: the store resumes
// and keeps its answer. A run is the engine's, its rate in tokens a second.
func (t *seamTuner) Setting() int            { return t.armWant() }
func (t *seamTuner) Observe(seconds float64) { t.observe(nil, 1/seconds) }
func (t *seamTuner) Settled() bool           { return t.settled }
func (t *seamTuner) Best() int               { return t.best }

// Settle ends the search at candidate v, false where v is not one.
func (t *seamTuner) Settle(v int) bool {
	if !slices.Contains(t.cands, v) {
		return false
	}
	t.best, t.settled = v, true
	return true
}

// SetSeamTuning turns automatic relocation on or off.
//
// Deciding takes about warmup + rounds*4*perRun tokens and four migrations.
// Off is the default and leaves the load-time placement as it is.
func (s *Instance) SetSeamTuning(on bool) {
	if !on {
		s.seam = nil
		return
	}
	// The tuner's seams leave blocks on the CPU: with the CPU unlisted there
	// is no seam to tune.
	if s.seam == nil && s.listed(routeLanes) {
		s.initSeamTuner()
	}
}

// SetSeamSchedule sets this session's seam tuner's ABBA shape, as
// WithSeamTuneSchedule does for every session of the model; a non-positive
// value keeps what the tuner has.
func (s *Instance) SetSeamSchedule(warmup, perRun, rounds int) {
	t := s.seam
	if t == nil {
		return
	}
	if warmup > 0 {
		t.warmup = warmup
	}
	if perRun > 0 {
		t.perRun = perRun
	}
	if rounds > 0 {
		t.rounds = rounds
	}
}

// SeamTuned reports the placement the tuner settled on, and whether it settled.
func (s *Instance) SeamTuned() (blocks int, settled bool) {
	if s.seam == nil {
		return s.gpuLayers, false
	}
	return s.seam.best, s.seam.settled
}

// SeamRuns is how many runs of tokens the seam tuner timed: none where it
// resumed the tune store's answer.
func (s *Instance) SeamRuns() int {
	if s.seam == nil {
		return 0
	}
	return s.seam.runs
}

// seamStep runs one token's worth of the tuner. Called once per token, after
// the token is complete.
func (s *Instance) seamStep() {
	s.histStep()
	t := s.seam
	if t != nil && t.resumed && !t.placed {
		// A resumed answer is put in force at the first token, as a settled
		// tuner's is.
		t.placed = true
		t.place(s, t.best)
		return
	}
	if t == nil || !t.on || t.settled {
		return
	}
	t.tok++
	if t.tok <= t.warmup {
		return
	}
	// The clock starts after the migration: counting it would bias every arm
	// switched to, on the same side of every switch, which ABBA cannot cancel.
	if !t.counting && !t.warming {
		if !t.place(s, t.armWant()) {
			// The card would not give us this arm; drop it and settle.
			t.finish(s, "the device refused the candidate placement", false)
			return
		}
		// A migrated placement starts cold -- pages to re-read, an expert
		// cache to refill -- so its first tokens are not its rate: on
		// Kimi-K3 one arm read 0.38 tok/s warm and 0.11 just after moving.
		t.warming, t.warmLeft = true, max(1, t.perRun/3)
	}
	if t.warming {
		if t.warmLeft--; t.warmLeft > 0 {
			return
		}
		// This token is the warm-up's last, so the clock starts after it.
		t.warming, t.counting = false, true
		t.runFrom, t.runN = time.Now(), 0
		return
	}
	t.runN++
	if t.runN < t.perRun {
		return
	}
	rate := float64(t.runN) / time.Since(t.runFrom).Seconds()
	t.runN, t.counting = 0, false
	t.runs++
	t.observe(s, rate)
}

// armWant is the placement this quad position measures: ABBA, so the incumbent
// is not always the earlier and cheaper arm.
func (t *seamTuner) armWant() int {
	if q := t.turn % 4; q == 0 || q == 3 {
		return t.best
	}
	return t.chal
}

func (t *seamTuner) observe(s *Instance, rate float64) {
	q := t.turn % 4
	t.quad[q] = rate
	if t.verbose {
		fmt.Fprintf(os.Stderr, "seam: %s -> %.2f tok/s\n", t.name(t.armWant()), rate)
	}
	t.turn++
	if q != 3 {
		return
	}
	if t.quad[0] > 0 && t.quad[1] > 0 && t.quad[2] > 0 && t.quad[3] > 0 {
		// Two ratios per quad, incumbent first in one and second in the other,
		// so drift that is linear across the four runs cancels.
		t.ratios = append(t.ratios, t.quad[1]/t.quad[0], t.quad[2]/t.quad[3])
	}
	if len(t.ratios) < t.rounds*2 {
		return
	}
	med, iqr := medianIQR(t.ratios)
	t.ratios = t.ratios[:0]
	// A dispersed measurement keeps what it has rather than guessing.
	if iqr/med > 0.10 {
		t.finish(s, fmt.Sprintf("IQR/median %.3f is too wide to decide", iqr/med), false)
		return
	}
	if med <= SeamTuneMargin {
		t.finish(s, fmt.Sprintf("%s is not %.0f%% better (%.3f)", t.name(t.chal), (SeamTuneMargin-1)*100, med), true)
		return
	}
	t.best = t.chal
	if n := t.next(t.chal); n >= 0 {
		t.chal = n
		return
	}
	t.finish(s, "no candidate left below the winner", true)
}

// next is the candidate after c, skipping the incumbent, or -1.
func (t *seamTuner) next(c int) int {
	for i, v := range t.cands {
		if v != c {
			continue
		}
		for _, w := range t.cands[i+1:] {
			if w != t.best {
				return w
			}
		}
	}
	return -1
}

// name says what candidate c is.
func (t *seamTuner) name(c int) string { return fmt.Sprintf("%d blocks", c) }

// place puts candidate c in force and reports whether the device gave it.
func (t *seamTuner) place(s *Instance, c int) bool { return s.SetGPULayers(c) == c }

// finish settles the tuner on its incumbent for why; decided says the
// measurement chose it, and only then is it kept in the tune store: a
// refused arm or a dispersed measurement is the next start's to tune again.
func (t *seamTuner) finish(s *Instance, why string, decided bool) {
	t.settled = true
	t.why = why
	if decided && t.keep {
		// A save that fails leaves the next start to tune again.
		tune.Keep(t.store, t.key, t)
	}
	if t.verbose {
		fmt.Fprintf(os.Stderr, "seam: settled on %s (%s)\n", t.name(t.best), why)
	}
	// nil only in the tuner's own gate, which drives observe without a model.
	if s != nil {
		t.place(s, t.best)
	}
}

func medianIQR(v []float64) (med, iqr float64) {
	c := append([]float64(nil), v...)
	sort.Float64s(c)
	at := func(f float64) float64 {
		i := int(f * float64(len(c)-1))
		return c[i]
	}
	return at(0.5), at(0.75) - at(0.25)
}
