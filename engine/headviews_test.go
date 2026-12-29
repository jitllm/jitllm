package engine

import (
	"context"
	"math"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// TestTheProjectionLeavesItsCardForEverySession places every block and the
// projection on a card, has two sessions of a pool decode on it, then takes
// the projection off the card in a placement call: given back alone
// (HeadHome) and with the last block a move brings to the CPU (moveOffCards).
// Each session's view that ran the projection registered with the tier as
// running it, and a view that still runs it keeps the card's copy: the card
// must hold none of the projection's bytes once the instance projects on the
// CPU, and both sessions then decode their next token on the CPU, counting
// no projection on the card. The memory policy's pressure path gives the
// projection it placed back this way (server
// TestTheMemoryWatchFollowsAFreedCard).
//
// VIOLATION SIGNATURE: without releaseHeadViews in releaseHead the bound
// view lets the copy go and the sessions' views keep it: "the card holds N
// bytes of the projection".
func TestTheProjectionLeavesItsCardForEverySession(t *testing.T) {
	dev := stepDevices()[0]
	g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, dev, err)
	}
	defer g.Close()
	m, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	nl := m.Cfg.NLayer
	const ntok = 3
	prompt := m.Vocab.Encode("The capital of France is a city that", true)
	seq := len(prompt) + ntok + 2
	ctx := context.Background()

	arms := []struct {
		name string
		off  func(in *Instance) bool
	}{
		{"given back", func(in *Instance) bool { return in.HeadHome() }},
		{"with the last block", func(in *Instance) bool {
			mv, err := in.MoveBlocks(0, nl, nn.CPU)
			if err != nil {
				t.Fatalf("moving every block to the CPU: %v", err)
			}
			return mv.Head
		}},
	}
	for _, arm := range arms {
		t.Run(arm.name, func(t *testing.T) {
			in := testInstance(t, m, seq, WithPlacement(Placement{Rest: &Place{On: dev}}))
			defer in.Close()
			if err := in.SetDevice(g); err != nil {
				t.Fatal(err)
			}
			if n := len(in.placedOn(dev)); n != nl || !in.HeadOnDevice() {
				t.Skipf("%s took %d of %d blocks, the projection %v: %s", dev, n, nl, in.HeadOnDevice(), g.Err())
			}
			pool := NewPool()
			if err := pool.Serve(in, 0); err != nil {
				t.Fatal(err)
			}
			defer func() {
				if err := pool.Unserve(in); err != nil {
					t.Error(err)
				}
			}()
			var sess [2]*Session
			var logits [2][]float32
			for i := range sess {
				if sess[i], err = pool.NewSession(seq); err != nil {
					t.Fatal(err)
				}
				defer sess[i].Close()
				if err := sess[i].Run(ctx, PhasePrefill, func(in *Instance) error {
					logits[i], err = in.Prefill(prompt)
					return err
				}); err != nil {
					t.Fatal(err)
				}
			}
			decode := func(i int) {
				next := Greedy(logits[i])
				if err := sess[i].Run(ctx, PhaseGenerate, func(in *Instance) error {
					logits[i], err = in.Forward(next)
					return err
				}); err != nil {
					t.Fatalf("session %d: %v", i, err)
				}
				for _, v := range logits[i] {
					if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
						t.Fatalf("session %d: a non-finite logit", i)
					}
				}
			}
			before := g.DevStats()[0].Heads
			for range ntok {
				for i := range sess {
					decode(i)
				}
			}
			ran := g.DevStats()[0].Heads - before
			held := g.DevStats()[0].HeadBytes
			if ran < 2*ntok || held == 0 {
				t.Fatalf("two sessions decoded %d tokens and the card ran %d projections and holds %d bytes of it: the gate needs both on the card", 2*ntok, ran, held)
			}
			var moved bool
			if err := in.Place(func(in *Instance) { moved = arm.off(in) }); err != nil {
				t.Fatal(err)
			}
			left := g.DevStats()[0].HeadBytes
			t.Logf("%d projections on the card for two sessions; the projection off it (reported %v): %d bytes of it on the card, %d before", ran, moved, left, held)
			if !moved || in.HeadOnDevice() || left != 0 {
				t.Fatalf("the projection off the card (reported %v, on a device %v): the card holds %d bytes of the projection, %d before", moved, in.HeadOnDevice(), left, held)
			}
			before = g.DevStats()[0].Heads
			for i := range sess {
				decode(i)
			}
			if n := g.DevStats()[0].Heads - before; n != 0 {
				t.Fatalf("with the projection on the CPU the card ran %d projections", n)
			}
		})
	}
}

// TestTheSqueezeTakesTheProjectionHomeWithTheLastBlock places every block
// and the projection on a card, decodes, then has the step's relocation
// (relocateUntil) move every block home on a device that is not over its
// budget once they are gone -- a floor's squeeze that the blocks' weights
// answered. The projection the engine placed comes home with the last block,
// as a move of blocks takes it (MoveBlocks): the card must hold none of it,
// and the next token projects on the CPU.
//
// The room the projection gives back is the relocation's own: the next step
// reclaims nothing on it, and its token projects on the CPU.
//
// VIOLATION SIGNATURE: with the projection left to squeezeHeadHome, which
// runs only while the device is still over, the instance projects on the card
// with no block there: "the projection is on a device". Its room read as news
// brings the blocks and the projection straight back: "the card ran 1
// projections".
func TestTheSqueezeTakesTheProjectionHomeWithTheLastBlock(t *testing.T) {
	dev := stepDevices()[0]
	g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, dev, err)
	}
	defer g.Close()
	m, err := model.Open(jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	nl := m.Cfg.NLayer
	prompt := m.Vocab.Encode("The capital of France is a city that", true)
	in := testInstance(t, m, len(prompt)+8, WithPlacement(Placement{Rest: &Place{On: dev}}))
	defer in.Close()
	if err := in.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if n := len(in.placedOn(dev)); n != nl || !in.HeadOnDevice() {
		t.Skipf("%s took %d of %d blocks, the projection %v: %s", dev, n, nl, in.HeadOnDevice(), g.Err())
	}
	logits, err := in.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	if logits, err = in.Forward(Greedy(logits)); err != nil {
		t.Fatal(err)
	}
	held := g.DevStats()[0].HeadBytes
	if held == 0 {
		t.Fatal("the card holds none of the projection after a token on it: the gate needs it there")
	}
	in.SetRelocate(true)
	in.relocateUntil(in.pos, func() bool { return in.devCount() == 0 })
	left := g.DevStats()[0].HeadBytes
	t.Logf("the step's relocation moved %d blocks home; the projection on a device %v; %d bytes of it on the card, %d before", nl-in.devCount(), in.HeadOnDevice(), left, held)
	if in.devCount() != 0 {
		t.Fatalf("the relocation left %d blocks on the card", in.devCount())
	}
	if in.HeadOnDevice() || left != 0 {
		t.Fatalf("every block home through the step's relocation: the projection is on a device %v, the card holds %d bytes of it, %d before", in.HeadOnDevice(), left, held)
	}
	before := g.DevStats()[0].Heads
	if _, err := in.Forward(Greedy(logits)); err != nil {
		t.Fatal(err)
	}
	if n := g.DevStats()[0].Heads - before; n != 0 || in.devCount() != 0 {
		t.Fatalf("with every block and the projection home the next token put %d blocks back and the card ran %d projections", in.devCount(), n)
	}
}
