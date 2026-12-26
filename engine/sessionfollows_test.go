package engine

import (
	"context"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestALeasedSessionFollowsItsInstanceBetweenCards is the per-phase lease over
// ONE tier of two cards: an instance placing every block on the first card,
// served for the prompt, and one placing them on the second, served for the
// generation, with a single session leasing each in turn. The history is the
// session's and goes where the instance it leases runs the blocks -- it is on
// the first card while the prompt runs and on the second once the generation's
// lease has it, the card it left keeping no page of it -- and its logits are
// those of one instance on the second card throughout, teacher-forced: bit for
// bit between two cards running the same kernels, and inside the
// reduction-order band between two backends (RULE 11c).
//
// The violation arm is a session that records a ROUTE per block (on a device,
// or on the CPU) rather than the card holding it: the two placements then look
// alike to comeBack, every block is skipped, and the session decodes on the
// prompt instance's card while the one it leases stands idle.
//
// Neither gate beside it covers this. TestSessionMovesBetweenInstances opens
// two tiers, which attachTier moves the history between, and
// TestASessionStepsOnEitherInstanceOfOnePlacement is scoped to instances of
// one placement, where every block is on the same card for both.
func TestALeasedSessionFollowsItsInstanceBetweenCards(t *testing.T) {
	for _, name := range append([]string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf"}, relocModels()...) {
		path := jlmOf(t, testmodels.Path(name))
		t.Run(name, func(t *testing.T) { aLeasedSessionFollowsItsInstance(t, path) })
	}
}

func aLeasedSessionFollowsItsInstance(t *testing.T, path string) {
	a, b := moveDevices(t)
	g, err := openGPU(t, gpu.WithDevices(a+","+b), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, a+","+b, err)
	}
	defer g.Close()
	distinctCards(t, g)
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	prompt := m.Vocab.Encode("The capital of France is a city that", true)
	const gen = 8
	seq := len(prompt) + gen + 1
	// kvOn is the attention history the named card holds.
	kvOn := func(name string) uint64 {
		st, hw := g.DevStats(), g.Hardware()
		for i := range hw {
			if hw[i].Ref == name && i < len(st) {
				return st[i].KVBytes
			}
		}
		t.Fatalf("%s is not one of this tier's devices: %+v", name, hw)
		return 0
	}
	on := func(card string) *Instance {
		t.Helper()
		in := testInstance(t, m, seq, WithPlacement(Placement{Rest: &Place{On: card}, Head: &Place{On: card}}))
		if err := in.SetDevice(g); err != nil {
			in.Close()
			t.Fatal(err)
		}
		if len(in.placedOn(card)) == 0 {
			in.Close()
			t.Skipf("%s took no block of this model: %s", card, g.Err())
		}
		return in
	}
	// The control: one instance on the generating card, prompt and tokens.
	var want [][]float32
	var toks []int32
	ctl := on(b)
	lg, err := ctl.Prefill(prompt)
	for j := 0; err == nil && j < gen; j++ {
		want = append(want, slices.Clone(lg))
		toks = append(toks, Greedy(lg))
		lg, err = ctl.Forward(toks[j])
	}
	ctl.Close()
	if err != nil {
		t.Fatal(err)
	}
	pa, pb := on(a), on(b)
	defer pa.Close()
	defer pb.Close()
	pool := NewPool()
	if err := pool.Serve(pa, 0, PhasePrefill); err != nil {
		t.Fatal(err)
	}
	if err := pool.Serve(pb, 0, PhaseGenerate); err != nil {
		t.Fatal(err)
	}
	sess, err := pool.NewSession(seq)
	if err != nil {
		t.Fatal(err)
	}
	defer sess.Close()
	// heldOn fails every placed block of in whose history the session's own
	// view of the tier does not hold on the named card.
	heldOn := func(in *Instance, card, what string) {
		t.Helper()
		nd, ok := sess.ld.(device.Named)
		if !ok {
			t.Fatal("the session's view of the tier names no device")
		}
		n := 0
		for li := in.lo; li < in.hi; li++ {
			if !in.devAt(li) {
				continue
			}
			n++
			if at, _ := nd.DeviceOf(li); at != card {
				t.Fatalf("%s: the session's block %d is on %q, not on %s where the instance it leases runs it",
					what, li, at, card)
			}
		}
		if n == 0 {
			t.Fatalf("%s: the instance places no block on a card", what)
		}
	}
	ctx := context.Background()
	var got [][]float32
	if err := sess.Run(ctx, PhasePrefill, func(in *Instance) error {
		if in != pa {
			t.Errorf("the prompt leased another instance than the one served for it")
		}
		if lg, err = in.Prefill(prompt); err != nil {
			return err
		}
		heldOn(in, a, "the prompt's lease")
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	kvA := kvOn(a)
	if err := sess.Run(ctx, PhaseGenerate, func(in *Instance) error {
		if in != pb {
			t.Errorf("the generation leased another instance than the one served for it")
		}
		heldOn(in, b, "the generation's lease")
		for j := range gen {
			got = append(got, slices.Clone(lg))
			if lg, err = in.Forward(toks[j]); err != nil {
				return err
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	kvA2, kvB2 := kvOn(a), kvOn(b)
	if kvA > 0 && kvA2 >= kvA {
		t.Errorf("%s holds %d KV bytes after the session left it, %d while it ran there: the card it left keeps its pages",
			a, kvA2, kvA)
	}
	// Two cards running one backend's kernels answer bit for bit; two
	// backends' reduction orders put the logits in the band (RULE 11c).
	same := strings.SplitN(a, ":", 2)[0] == strings.SplitN(b, ":", 2)[0]
	var band float64
	for j := range want {
		var worst float64
		for k, v := range want[j] {
			worst = max(worst, math.Abs(float64(v-got[j][k])))
		}
		band = max(band, worst)
		switch {
		case math.IsNaN(worst):
			t.Fatalf("token %d: a non-finite logit", j)
		case same && worst != 0:
			t.Fatalf("token %d differs from the one-instance control by %g", j, worst)
		case worst > 2.5:
			t.Fatalf("token %d: %g from the one-instance control, outside the band", j, worst)
		}
		if tok := Greedy(got[j]); tok != toks[j] {
			t.Fatalf("token %d is %d, the control's %d", j, tok, toks[j])
		}
	}
	t.Logf("%d tokens equal after the session followed its instance from %s to %s; largest logit difference %g; history %d -> %d KV bytes on %s, %d on %s",
		gen, a, b, band, kvA, kvA2, a, kvB2, b)
}
