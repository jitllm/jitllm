package engine

import (
	"context"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/nn"
)

// TestRecurrentStateIsHeldOnce: on a card, a served session's recurrent state
// is the card's alone, and there is one of it. The instance's own session,
// which places the blocks and never runs, holds none; the request's session
// takes the pool's slot as the pool zeroed it, so no byte is zeroed twice; and
// neither keeps a copy on the host. The own session, run afterwards, takes its
// state then and answers as the request did.
func TestRecurrentStateIsHeldOnce(t *testing.T) {
	m, opts := openStepHybrid(t)
	defer m.Close()
	prompt := m.Vocab.Encode("The capital of France is", true)
	const steps = 4
	decode := func(t *testing.T, in *Instance) (out [][]float32) {
		t.Helper()
		lg, err := in.Prefill(prompt)
		if err != nil {
			t.Fatal(err)
		}
		for range steps {
			if lg, err = in.Forward(Greedy(lg)); err != nil {
				t.Fatal(err)
			}
			out = append(out, slices.Clone(lg))
		}
		return out
	}
	mirrored := func(t *testing.T, who string, in *Instance, s *Session) {
		t.Helper()
		for li := range m.Cfg.NLayer {
			if in.keepsRec(li) && s.kv.view.HoldsRec(li) {
				t.Errorf("the %s holds block %d's recurrent state on the host beside the card's", who, li)
				return
			}
		}
	}
	for _, dev := range stepDevices() {
		t.Run(dev, func(t *testing.T) {
			g := stepTier(t, m, dev, false)
			defer g.Close()
			in := testInstance(t, m, 32, opts...)
			defer in.Close()
			if err := in.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			if in.GPULayers() != m.Cfg.NLayer {
				t.Skipf("CARD TOO SMALL: %d of %d blocks -- this gate proved nothing here (%s)", in.GPULayers(), m.Cfg.NLayer, g.Err())
			}
			one := g.Stats()
			if one.RecBytes == 0 {
				t.Fatal("the placement holds no recurrent state: the gate measures nothing")
			}
			pool := NewPool()
			if err := pool.Serve(in, 0); err != nil {
				t.Fatal(err)
			}
			defer pool.Unserve(in)
			sess, err := pool.NewSession(32)
			if err != nil {
				t.Fatal(err)
			}
			var served [][]float32
			if err := sess.Run(context.Background(), PhasePrefill, func(in *Instance) error {
				served = decode(t, in)
				return nil
			}); err != nil {
				t.Fatal(err)
			}
			st := g.Stats()
			if st.RecBytes != one.RecBytes {
				t.Errorf("%d bytes of recurrent state on the card after one served request, one session's is %d", st.RecBytes, one.RecBytes)
			}
			if z := st.RecZeroBytes - one.RecZeroBytes; z != 0 {
				t.Errorf("the request zeroed %d bytes of state the pool had zeroed", z)
			}
			mirrored(t, "served session", in, sess)
			mirrored(t, "instance's own session", in, in.own)
			sess.Close()
			if now := g.Stats().RecBytes; now != one.RecBytes {
				t.Errorf("%d bytes of recurrent state once the request closed, want the pool's one slot, %d", now, one.RecBytes)
			}
			var own [][]float32
			if err := in.Place(func(in *Instance) { own = decode(t, in) }); err != nil {
				t.Fatal(err)
			}
			for i := range own {
				if !slices.Equal(own[i], served[i]) {
					t.Fatalf("token %d: the instance's own session answers differently from the served one", i)
				}
			}
			if n := g.Stats().BlockDeclines()[nn.DeclineNoRoom]; n != 0 {
				t.Errorf("%d block step(s) declined for room", n)
			}
		})
	}
}
