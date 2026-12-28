package engine

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestAHistoryOutgrowsItsCard: a model alone on a card answers a
// conversation whose history outgrows the card halfway through it -- the
// budget lowered, mid-answer, to what the card then holds -- and nothing
// else on the card can give way. Each choice of what makes the room
// (WithHistoryRoom) makes it once and keeps it: once the instance settled,
// no block comes back to the card to leave it again, under blocks no page of
// history is left in host memory, and under history in host memory no more
// blocks move. The answer is the CPU's token for token, past a near tie
// (RULE 11c). HistoryMeasured times both and settles on one. With an ample
// budget nothing moves at all.
//
// VIOLATION SIGNATURE. The code before: an ask for history room sent the
// history home whatever the choice (blocks: "N page(s) of history went to
// host memory"), and a block came back by sending the history it gave way
// to home ("N block(s) came back after the instance settled").
func TestAHistoryOutgrowsItsCard(t *testing.T) {
	const n, mid, maxSeq = 112, 24, 1024
	m, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	prompt := m.Vocab.Encode(strings.Repeat("The clerk counted barrels of salt on the upper floor while the rain fell. ", 8), true)[:100]
	cpu := testInstance(t, m, maxSeq)
	want, margins, err := answerInSession(cpu, prompt, n, "alone", nil)
	cpu.Close()
	if err != nil {
		t.Fatal(err)
	}
	spec := testdevices.One("cuda:0")
	for _, arm := range []struct {
		name string
		h    HistoryRoom
	}{{"measured", HistoryMeasured}, {"cpu", HistoryToCPU}, {"home", HistoryHome}, {"ample", HistoryMeasured}} {
		for _, way := range []string{"alone", "stepped"} {
			t.Run(arm.name+"/"+way, func(t *testing.T) {
				// No step width: the rows' walks it forms are optional parts
				// the card gives back before any history moves, and their
				// room would take the history's next page.
				g, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff), noStepWidth(), gpu.WithConfig(func(c *gpu.Config) {
					c.KVPage = 64 // a page every 64 positions: the history grows several times
				}))
				if err != nil || g == nil {
					noDevice(t, spec, err)
				}
				defer g.Close()
				in := testInstance(t, m, maxSeq, WithHistoryRoom(arm.h))
				defer in.Close()
				if err := in.SetDevice(g); err != nil {
					t.Fatal(err)
				}
				if in.devCount() != m.Cfg.NLayer {
					t.Fatalf("%d of %d blocks on a card with room: %s", in.devCount(), m.Cfg.NLayer, g.Err())
				}
				var log []outgrowStep
				squeeze := func(step int) {
					if arm.name == "ample" || step != mid {
						return
					}
					// What the card holds once its pools give their free
					// pages back, and no more: the history's next page has
					// no room.
					st := g.Stats()
					if _, err := g.SetBudget(st.BudgetUsed); err != nil {
						t.Fatal(err)
					}
					st = g.Stats()
					if _, err := g.SetBudget(st.BudgetUsed + st.Slack); err != nil {
						t.Fatal(err)
					}
				}
				got, err := outgrowAnswer(in, prompt, n, way, squeeze, func() {
					st := g.Stats()
					_, settled := in.HistoryRoomChoice()
					log = append(log, outgrowStep{in.Relocations(), in.Reclaims(), st.KVEvictions, st.KVHomePages, settled})
				})
				checkAnswer(t, g, in, got, want, margins, err)
				end := log[len(log)-1]
				choice, settled := in.HistoryRoomChoice()
				blocks, home := in.HistoryRoomTimes()
				t.Logf("choice %v settled %v (%s), steps timed %v under blocks and %v under history at home; %d page(s) home now",
					choice, settled, in.HistoryRoomWhy(), blocks, home, end.home)
				if arm.name == "ample" {
					if end.relocs != 0 || end.evicts != 0 || settled {
						t.Fatalf("an ample card moved: %d block(s) to the CPU, %d page(s) home, settled %v", end.relocs, end.evicts, settled)
					}
					return
				}
				at := outgrowSettled(log, arm.h)
				switch {
				case at < 0 && end.relocs+end.evicts > 0:
					t.Fatalf("%d block(s) moved and %d page(s) went home, and the instance never settled on a choice", end.relocs, end.evicts)
				case at < 0:
					t.Fatalf("the history never outgrew the card (%+v): the gate proved nothing", end)
				}
				if arm.h == HistoryMeasured && (blocks == 0 || home == 0) {
					t.Fatalf("settled on %v having timed %v under blocks and %v at home: the measurement did not run both", choice, blocks, home)
				}
				s := log[at]
				t.Logf("settled at step %d of %d: %+v; at the end %+v", at, len(log), s, end)
				switch {
				case end.reclaims != s.reclaims:
					t.Fatalf("%d block(s) came back after the instance settled at step %d: the room churns", end.reclaims-s.reclaims, at)
				case choice == HistoryToCPU && end.evicts != s.evicts:
					t.Fatalf("%d page(s) of history went to host memory after the instance settled on blocks", end.evicts-s.evicts)
				case choice == HistoryToCPU && end.home != 0:
					t.Fatalf("%d page(s) of history are in host memory under blocks", end.home)
				case choice == HistoryHome && end.relocs != s.relocs:
					t.Fatalf("%d block(s) went to the CPU after the instance settled on history in host memory", end.relocs-s.relocs)
				}
			})
		}
	}
}

// outgrowStep is what the instance and its card had moved after a step.
type outgrowStep struct {
	relocs, reclaims, evicts, home int
	settled                        bool
}

// outgrowSettled is the first step after which the instance had settled
// on its choice: the first that moved anything, or, measured, the first
// after the measurement; -1 where nothing moved.
func outgrowSettled(log []outgrowStep, h HistoryRoom) int {
	for i, s := range log {
		if h == HistoryMeasured && s.settled || h != HistoryMeasured && s.relocs+s.evicts > 0 {
			return i
		}
	}
	return -1
}

// outgrowAnswer is n greedy tokens after prompt from the instance's own
// session: each token stepped alone (Forward) or through StepRuns, as way
// says; squeeze is told each step's index before it and step runs after it.
func outgrowAnswer(in *Instance, prompt []int32, n int, way string, squeeze func(int), step func()) ([]int32, error) {
	lg, err := in.Prefill(prompt)
	if err != nil {
		return nil, err
	}
	var ids []int32
	for i := range n {
		tok := argmaxID(lg)
		ids = append(ids, tok)
		squeeze(i)
		if way == "alone" {
			lg, err = in.Forward(tok)
		} else {
			var out [][]float32
			out, err = StepRuns([]Run{{Instance: in, Tokens: []int32{tok}, Logits: true}})
			if err == nil {
				lg = out[0]
			}
		}
		if err != nil {
			return ids, err
		}
		step()
	}
	return ids, nil
}
