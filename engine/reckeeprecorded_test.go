package engine

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
)

// TestAKeepingStepIsRecordedAndReplayed holds a card to recording the steps
// a speculation runs most. A verification's rows roll back on the card
// (nn.RecRowKeeper) by each linear block's keep form storing the block's
// state and window after every row of the step to the session's keep slots,
// a slot a row. Those slots belong to the session, so recordable refused a
// keeping step outright and every one of them issued its launches again --
// the recording lost on exactly the steps a hybrid speculates through. A
// keeping step is recorded like any other now, keyed by its session and its
// slots' allocation (graphKey.keep), so a recording bound to one allocation
// is never replayed against another.
//
// The count is the check, and it has to be the KEEPING steps' count. The
// tier's total replays cannot show this: every other step of the same
// session -- the draft's, the prefill's -- replays either way, and a first
// draft of this gate asserted that total and passed against the violation
// with 194 replays where the fix reads 258, the difference being exactly
// one step a round (RULE 10: a gate that passes against the violation
// proves nothing). Stats.KeptReplays counts the replays of a step keeping
// its rows alone, so it is 0 whenever the tier refuses to record one.
// Beside it the tokens are held to the plain greedy decode on the same
// card, because a recording that replayed the wrong slots would be fast and
// wrong, and a fast wrong answer is what this keying exists to prevent.
//
// It runs the hybrid models alone -- a model that keeps no rows arms no
// slots and would pass by vacancy -- and fails rather than skips when no
// model and device pair ran (RULE 10).
func TestAKeepingStepIsRecordedAndReplayed(t *testing.T) {
	n := specTokens()
	specs := testdevices.Specs("cuda:0", "vulkan:0", "metal")
	ran := 0
	for name, path := range specModels(t) {
		t.Run(name, func(t *testing.T) {
			m, openOpts := openSpecModel(t, path, WithKVF16(false))
			defer m.Close()
			if !m.Cfg.Hybrid() {
				t.Skipf("%s keeps no rows: a rollback of positions arms no keep slots", name)
			}
			for _, spec := range specs {
				t.Run(spec, func(t *testing.T) {
					g, err := openGPU(t, append([]gpu.Option{gpu.WithDevices(spec),
						gpu.WithDeviceTune(gpu.TuneOff)}, testTierOpts(t)...)...)
					if err != nil || g == nil {
						noDevice(t, spec, err)
					}
					defer g.Close()
					prompt := m.Vocab.Encode(specPrompts()[0], true)
					want := plainGreedy(t, m, prompt, n, g, openOpts...)

					before := g.Stats()
					oracle := oracleFor(name, want)
					got, st, onDev := specGreedyDev(t, m, openOpts, prompt, n, g, oracle,
						WithSpecDraft(3), WithSpecRollback(SpecRollbackRows))
					after := g.Stats()
					replays, kept := after.Replays-before.Replays, after.KeptReplays-before.KeptReplays
					ran++

					t.Logf("%s on %s: %d replay(s) of a keeping step of %d replays in all, across %d round(s), "+
						"%d drafted, %d accepted, every block on the card: %v",
						name, spec, kept, replays, st.Rounds, st.Drafted, st.Accepted, onDev)
					if st.Rounds == 0 {
						t.Fatalf("%s on %s: the speculation ran no round, so no step kept its rows", name, spec)
					}
					specRan(t, name+" on "+spec, draftsAgree(name, oracle), st.Drafted, st.Accepted)
					if !slices.Equal(got, want) {
						t.Errorf("%s on %s: the rows rollback answers %v against the plain decode's %v", name, spec, got, want)
					}
					if kept == 0 {
						t.Errorf("%s on %s: %d round(s) of a verification keeping its rows replayed no keeping step "+
							"of %d replays in all: a keeping step the tier will not record issues its launches again",
							name, spec, st.Rounds, replays)
					}
				})
			}
		})
	}
	if ran == 0 {
		nothingRan(t, "no hybrid model ran on any device: the gate held nothing")
	}
}
