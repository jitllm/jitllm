//go:build jitllmfault

package engine

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestAHistoryComesHomeFromAFullCard demotes an instance whose two sessions
// each wrote their binary16 history on the card, as the server demotes a
// model for another: the instance's own session bound, every block sent to
// the CPU (SetDevice(nil)), each session's history coming home after the
// blocks (settleHist). Each session's history and its next token on the CPU
// must be what they are when the card has room, the card holding nothing of
// the model once its sessions and instance close.
//
// full: the card has no byte left (SetRoomFault "full"). A move off the card
// reads through what the placement made: the history comes home, every
// allocation it asks for refused. The violation is the code before: the page
// conversion was staged at its first run, which on a card the history was
// written on is the read back, and the history stayed on the card.
//
// nohome: the read back fails (SetPagedFault "nohome"). The demotion must
// say so (ErrNotHome) and keep the device, whose release would give back
// every session's history on it; once the read back works again Settle
// brings each history home. The violation is the code before: the failure
// was swallowed, the device let go and the history with it.
func TestAHistoryComesHomeFromAFullCard(t *testing.T) {
	for _, name := range []string{"synth-glm4.gguf", "synth-falconh1.gguf"} {
		t.Run(name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(name))
			want := homeFromACard(t, path, "")
			for _, fault := range []string{"full", "nohome"} {
				t.Run(fault, func(t *testing.T) {
					got := homeFromACard(t, path, fault)
					for i := range want.hist {
						if len(got.hist[i]) != len(want.hist[i]) {
							t.Fatalf("session %d: %d histories came home, %d with room", i, len(got.hist[i]), len(want.hist[i]))
						}
						for j := range want.hist[i] {
							if !slices.Equal(got.hist[i][j], want.hist[i][j]) {
								t.Fatalf("session %d: block %d's %s came home other than with room on the card",
									i, j/2, [2]string{"keys", "values"}[j%2])
							}
						}
						if !slices.Equal(got.next[i], want.next[i]) {
							e, worst := nmseOf(got.next[i], want.next[i])
							t.Fatalf("session %d: the next token's logits on the CPU are NMSE %.3g (worst %.3g) from the run with room", i, e, worst)
						}
					}
				})
			}
		})
	}
}

// homeRun is what homeFromACard brought home: each session's histories, and
// its next token's logits on the CPU.
type homeRun struct {
	hist [2][][]float32
	next [2][]float32
}

// homeFromACard prefills two sessions on a card, arms fault, demotes their
// instance and settles each session, and returns what came home.
func homeFromACard(t *testing.T, path, fault string) homeRun {
	t.Helper()
	var f gpu.Faults
	// Pages of 64 positions: each history is several, which a read back
	// widens in one buffer where the card has room for it.
	g, err := openGPU(t, gpu.WithDeviceTune(gpu.TuneOff), gpu.WithFaults(&f),
		gpu.WithConfig(func(c *gpu.Config) { c.KVPage = 64 }))
	if err != nil || g == nil {
		noDevice(t, "device", err)
	}
	defer g.Close()
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	const maxSeq = 512
	in := testInstance(t, m, maxSeq, WithKVF16(true))
	if err := in.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if in.GPULayers() != m.Cfg.NLayer {
		t.Fatalf("%d of %d blocks on the card: %s", in.GPULayers(), m.Cfg.NLayer, g.Err())
	}
	pool := NewPool()
	if err := pool.Serve(in, 0); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	prompts := [2]string{strings.Repeat("The capital of France is Paris, on the Seine. ", 16),
		strings.Repeat("Water boils at a hundred degrees at sea level. ", 16)}
	var ss [2]*Session
	for i := range ss {
		s, err := pool.NewSession(maxSeq)
		if err != nil {
			t.Fatal(err)
		}
		ss[i] = s
		if err := s.Run(ctx, PhasePrefill, func(in *Instance) error {
			_, err := in.Prefill(m.Vocab.Encode(prompts[i], true))
			return err
		}); err != nil {
			t.Fatal(err)
		}
		if s.Pos() <= 2*64 {
			t.Fatalf("session %d holds %d positions: not the several pages the gate reads back", i, s.Pos())
		}
	}
	// The blocks a session's history is on the card for.
	onCard := func(s *Session) (n int) {
		in.With(func(*Instance) {
			for _, r := range s.held {
				if r.route == routeView {
					n++
				}
			}
		})
		return n
	}
	switch fault {
	case "full":
		f.SetRoomFault("full")
	case "nohome":
		f.SetPagedFault("nohome")
	}
	if perr := in.Place(func(in *Instance) { err = in.SetDevice(nil) }); perr != nil {
		err = perr
	}
	switch {
	case fault == "nohome" && !errors.Is(err, ErrNotHome):
		t.Fatalf("the demotion read no history home and reported %v: the sessions' histories stay on the card unsaid", err)
	case fault == "nohome":
		t.Logf("the demotion with no read back: %v", err)
		if serr := in.Settle(ss[0]); !errors.Is(serr, ErrNotHome) {
			t.Fatalf("Settle with no read back reported %v", serr)
		}
		f.SetPagedFault("")
	case err != nil:
		t.Fatalf("the demotion: %v", err)
	}
	for i, s := range ss {
		if err := in.Settle(s); err != nil {
			t.Fatalf("settling session %d: %v", i, err)
		}
		if n := onCard(s); n != 0 {
			t.Fatalf("session %d keeps %d block(s) of history on the card after the demotion and Settle", i, n)
		}
	}
	if fault == "full" {
		t.Logf("the full card refused %d allocation(s) while the histories came home", f.AllocsRefused())
		if f.AllocsRefused() == 0 {
			t.Fatal("the full card refused no allocation: the histories came home through no read that asked for one")
		}
		f.SetRoomFault("")
	}
	var run homeRun
	for i, s := range ss {
		in.As(s, func(st *Instance) { run.hist[i], _ = histories(t, st) })
		if err := s.Run(ctx, PhaseGenerate, func(in *Instance) error {
			lg, err := in.Forward(m.Vocab.Encode(" the", false)[0])
			run.next[i] = slices.Clone(lg)
			return err
		}); err != nil {
			t.Fatal(err)
		}
		s.Close()
	}
	if err := pool.Unserve(in); err != nil {
		t.Fatal(err)
	}
	in.Close()
	if st := g.Stats(); st.Allocated != 0 {
		t.Fatalf("the card holds %d bytes by the backend's count once the model's sessions and instance closed", st.Allocated)
	}
	return run
}
