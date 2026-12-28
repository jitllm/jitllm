package engine

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestASecondSessionRunsOnAFullCard: a hybrid's instance on a card whose
// budget holds the blocks and one session's recurrent state, and nothing
// more, serves a second session: its turn runs, its blocks whose state the
// card cannot seat running for it on the CPU device, and its logits stand
// in the band one card holding every block stands at for that session
// alone, teacher-forced on the CPU's picks. The first session runs on
// after it, in its own band, and so does a second instance placed on the
// full card, its own session seated at its first run. Every block on the
// card, and a seam that leaves the top half on the CPU.
func TestASecondSessionRunsOnAFullCard(t *testing.T) {
	ran := 0
	for _, src := range []string{testmodels.Path("synth-qwen35-hybrid-mtp.gguf"), testmodels.Path("synth-granitehybrid.gguf"), testmodels.Path("qwen35/Qwen3.5-0.8B-Q4_K_M.gguf")} {
		t.Run(filepath.Base(src), func(t *testing.T) {
			path, ok := existingModel(src)
			if !ok {
				testmodels.Missing(t, "model not present: %s (nor its container)", src)
			}
			m, err := model.Open(jlmOf(t, path))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			for _, dev := range testdevices.Specs("cuda:0", "vulkan:0") {
				var squeezed uint64
				t.Run(dev+"/nocpu", func(t *testing.T) { squeezed = secondSessionWithNoCPU(t, m, dev, 0) })
				t.Run(dev+"/nocpu/seats", func(t *testing.T) {
					if squeezed == 0 {
						t.Fatal("the no-CPU arm squeezed no budget to open at")
					}
					secondSessionWithNoCPU(t, m, dev, squeezed)
				})
				for _, seam := range []int{m.Cfg.NLayer, m.Cfg.NLayer / 2} {
					name := dev
					if seam < m.Cfg.NLayer {
						name += "/seam"
					}
					t.Run(name, func(t *testing.T) {
						secondSessionOnAFullCard(t, m, dev, seam)
						ran++
					})
				}
			}
		})
	}
	if ran == 0 {
		t.Fatal("no arm ran: no model or no card")
	}
}

// secondSessionOnAFullCard is the gate on card dev, seam blocks placed.
func secondSessionOnAFullCard(t *testing.T, m *model.Model, dev string, seam int) {
	const maxSeq, ntok = 96, 8
	io := []Option{WithKVF16(false)}
	prompts := [][]int32{crossPrompt(m, 17, 1), crossPrompt(m, 23, 2)}
	var want [][][]float32
	var ids [][]int32
	var band [][]float64
	for _, p := range prompts {
		w, id := crossWant(t, m, io, p, ntok, maxSeq)
		want, ids = append(want, w), append(ids, id)
		band = append(band, crossBand(t, m, io, dev, p, id, w, maxSeq))
	}
	g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, dev, err)
	}
	defer g.Close()
	in := testInstance(t, m, maxSeq, io...)
	defer in.Close()
	if err := in.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if seam < m.Cfg.NLayer {
		in.SetGPULayers(seam)
	}
	placed := in.GPULayers()
	if placed != seam {
		t.Fatalf("%s took %d blocks of the %d asked: %s", dev, placed, seam, g.Err())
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
	ctx := context.Background()
	sess := make([]*Session, 2)
	for i := range sess {
		if sess[i], err = pool.NewSession(maxSeq); err != nil {
			t.Fatal(err)
		}
		defer sess[i].Close()
	}
	step := func(i int) []float64 {
		t.Helper()
		var got []float64
		if err := sess[i].Run(ctx, PhaseGenerate, func(in *Instance) error {
			lg, err := in.Prefill(prompts[i])
			if err != nil {
				return err
			}
			nm, _ := nmse32(want[i][0], lg)
			got = append(got, nm)
			for j := range ntok {
				if lg, err = in.Forward(ids[i][j]); err != nil {
					return err
				}
				nm, _ := nmse32(want[i][j+1], lg)
				got = append(got, nm)
			}
			return nil
		}); err != nil {
			t.Fatalf("session %d: %v (%s)", i, err, g.Err())
		}
		return got
	}
	first := step(0)
	// Squeezed as TestAFullCardSeatsASession squeezes: the rows' walks and
	// the pools' free pages go, then the budget is what the card holds.
	st := g.Stats()
	if _, err := g.SetBudget(st.BudgetUsed - st.OptionalBytes + st.Slack - 1); err != nil {
		t.Fatal(err)
	}
	shrunk := g.Stats()
	if _, err := g.SetBudget(shrunk.BudgetUsed - shrunk.OptionalBytes + shrunk.Slack); err != nil {
		t.Fatal(err)
	}
	st = g.Stats()
	if st.PageOuts != 0 {
		t.Fatalf("the squeeze paged %d block(s) out: the arm is not the card it states", st.PageOuts)
	}
	declines := st.SessionDeclines
	second := step(1)
	after := g.Stats()
	t.Logf("%s: %d blocks placed, %d on the card after the second session; %d seat(s) declined; relocations %d",
		dev, placed, in.GPULayers(), after.SessionDeclines-declines, in.Relocations())
	if after.SessionDeclines == declines && in.GPULayers() == placed {
		t.Fatalf("the card seated the second session's state at a budget holding only the first's: the gate squeezed nothing")
	}
	inBand := func(i int, got []float64) {
		t.Helper()
		for j := range got {
			if got[j] > max(3*band[i][j], 1e-6) {
				t.Fatalf("session %d, step %d: NMSE %.2e from the CPU's, one card alone %.2e (%.2e)", i, j, got[j], band[i][j], got)
			}
		}
		t.Logf("session %d: NMSE from the CPU's %.2e; one card alone %.2e", i, got, band[i])
	}
	inBand(0, first)
	inBand(1, second)
	// The first session runs on beside the second's history.
	if err := sess[0].Run(ctx, PhaseGenerate, func(in *Instance) error {
		_, err := in.Forward(ids[0][0])
		return err
	}); err != nil {
		t.Fatalf("the first session after the second: %v (%s)", err, g.Err())
	}
	// A second instance on the full card: its own session takes its seats
	// at its first run, where the card has none, and runs in its band.
	in2 := testInstance(t, m, maxSeq, io...)
	defer in2.Close()
	if err := in2.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if seam < m.Cfg.NLayer {
		in2.SetGPULayers(seam)
	}
	placed2 := in2.GPULayers()
	was := g.Stats().SessionDeclines
	inBand(1, crossRunSteps(t, in2, prompts[1], ids[1], want[1], false, nil))
	t.Logf("a second instance: %d blocks placed, %d on the card after its run; %d seat(s) declined; relocations %d",
		placed2, in2.GPULayers(), g.Stats().SessionDeclines-was, in2.Relocations())
}

// secondSessionWithNoCPU is the gate on an instance listing card dev alone
// (WithDevices without the CPU): no block can move off the full card, so
// the second session's turn fails, naming the setting that reserves its
// seat. It returns the budget the card was squeezed to. With budget set,
// the card is opened at that budget with a seat reserved for a second
// session (gpu.Config.Sessions) and no squeeze: the second session runs.
func secondSessionWithNoCPU(t *testing.T, m *model.Model, dev string, budget uint64) uint64 {
	const maxSeq = 96
	spec, seats := dev, 0
	if budget > 0 {
		spec, seats = fmt.Sprintf("%s=%d", dev, budget), 2
	}
	g, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff),
		gpu.WithConfig(func(c *gpu.Config) { c.Sessions = seats }))
	if err != nil || g == nil {
		noDevice(t, dev, err)
	}
	defer g.Close()
	in := testInstance(t, m, maxSeq, WithKVF16(false), WithDevices(dev))
	defer in.Close()
	if err := in.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if in.GPULayers() != m.Cfg.NLayer {
		t.Fatalf("%s took %d of %d blocks: %s", dev, in.GPULayers(), m.Cfg.NLayer, g.Err())
	}
	placed := g.Stats()
	t.Logf("placed: %d bytes used, %d of recurrent pools, slack %d, optional %d", placed.BudgetUsed, placed.RecBytes, placed.Slack, placed.OptionalBytes)
	pool := NewPool()
	if err := pool.Serve(in, 0); err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := pool.Unserve(in); err != nil {
			t.Error(err)
		}
	}()
	ctx := context.Background()
	turn := func(salt int) error {
		s, err := pool.NewSession(maxSeq)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		return s.Run(ctx, PhaseGenerate, func(in *Instance) error {
			lg, err := in.Prefill(crossPrompt(m, 17, salt))
			if err == nil {
				_, err = in.Forward(Greedy(lg))
			}
			return err
		})
	}
	first, err := pool.NewSession(maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	defer first.Close()
	if err := first.Run(ctx, PhaseGenerate, func(in *Instance) error {
		_, err := in.Prefill(crossPrompt(m, 17, 1))
		return err
	}); err != nil {
		t.Fatalf("the first session: %v (%s)", err, g.Err())
	}
	if seats > 1 {
		st := g.Stats()
		t.Logf("opened at %d bytes with %d seats: %d used, %d of recurrent pools, %d page-out(s)", budget, seats, st.BudgetUsed, st.RecBytes, st.PageOuts)
		if err := turn(2); err != nil {
			t.Fatalf("a second session with a seat reserved for it at the load: %v", err)
		}
		return budget
	}
	st := g.Stats()
	if _, err := g.SetBudget(st.BudgetUsed - st.OptionalBytes + st.Slack - 1); err != nil {
		t.Fatal(err)
	}
	shrunk := g.Stats()
	squeezed := shrunk.BudgetUsed - shrunk.OptionalBytes + shrunk.Slack
	if _, err := g.SetBudget(squeezed); err != nil {
		t.Fatal(err)
	}
	switch err := turn(2); {
	case err == nil:
		t.Fatal("a second session ran on a full card no block can leave: the gate squeezed nothing")
	case !strings.Contains(err.Error(), "LoadOptions.Sessions") || !strings.Contains(err.Error(), "gpu.Config.Sessions"):
		t.Fatalf("the refusal names no setting that reserves a seat: %v", err)
	default:
		t.Logf("refused as required: %v", err)
	}
	// The seats arm opens at the budget the card held with one session, and
	// the second session's seat beside it.
	return squeezed + 2*shrunk.RecBytes
}
