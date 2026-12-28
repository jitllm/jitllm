package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/model"
)

// TestGatheredSideInputsReachTheOtherDevice: a card that gathers a decode
// row's input rows writes the row's side inputs -- its per-layer embedding
// inputs -- on the card alone, and a block after the gathering call reads
// them from the host, so the card must read them back. A call over several
// scratch sets is one chained submission whose gather is a segment of its
// own, not its last (chain.go), and reading the last segment's buffer left
// the host holding whatever it held before: the prompt's answer was right
// and every token after it ran the blocks past the chain on stale side
// inputs.
//
// The lower blocks and the projection go on the card and the rest on the
// CPU device; on two cards the rest go on the second. Every token is held
// to the CPU's logits inside three times the band one card holding every
// block stands at, with the CPU's greedy pick, and the side inputs the host
// holds are the CPU's row for row.
//
// The path is asserted, not assumed (RULE 10): the side inputs come back
// once a token (Stats.SideInputReads), no row is gathered in a submission of
// its own (Stats.EmbedReadBacks, which is how a projection on another card
// than block 0's takes its rows, and which reads them back already), and the
// call chains its scratch sets -- otherwise the gate ran another path and
// proved nothing.
func TestGatheredSideInputsReachTheOtherDevice(t *testing.T) {
	m, _, io := openGemma4(t, "synth-gemma4-e")
	defer m.Close()
	if m.Cfg.SideWidth() == 0 {
		t.Fatal("synth-gemma4-e states no side inputs: the gate selected the wrong model")
	}
	for _, dev := range testdevices.Specs("cuda:0", "vulkan:0") {
		t.Run(dev, func(t *testing.T) { sideInputsReachTheOtherDevice(t, m, io, dev, device.CPU) })
	}
	for _, p := range historyCopyPairs(t) {
		t.Run(p[0]+","+p[1], func(t *testing.T) { sideInputsReachTheOtherDevice(t, m, io, p[0], p[1]) })
	}
}

// sideInputsReachTheOtherDevice runs m with its blocks below the cut and its
// projection on card dev and the rest on upper (device.CPU for the CPU device).
func sideInputsReachTheOtherDevice(t *testing.T, m *model.Model, io []Option, dev, upper string) {
	nl := m.Cfg.NLayer
	_, cut := historyCut(t, m)
	const n, ntok = 64, 6
	prompt := crossPrompt(m, n, 0)
	maxSeq := n + ntok + 4

	// The CPU's logits, its greedy picks and the side inputs it holds for
	// each token.
	cpu := testInstance(t, m, maxSeq, io...)
	lg, err := cpu.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	if !cpu.inputsSide() {
		cpu.Close()
		t.Fatal("the input rows of this model write no side inputs: the gate proved nothing")
	}
	want := [][]float32{append([]float32(nil), lg...)}
	var ids []int32
	var wantSide [][]float32
	for range ntok {
		ids = append(ids, Greedy(lg))
		if lg, err = cpu.Forward(ids[len(ids)-1]); err != nil {
			t.Fatal(err)
		}
		want = append(want, append([]float32(nil), lg...))
		wantSide = append(wantSide, append([]float32(nil), cpu.ple...))
	}
	cpu.Close()

	band := crossBand(t, m, io, dev, prompt, ids, want, maxSeq)

	g, err := openGPU(t, gpu.WithDevices(devList(dev, upper)), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, dev, err)
	}
	defer g.Close()
	if upper != device.CPU {
		distinctCards(t, g)
	}
	st := testInstance(t, m, maxSeq, append(append([]Option(nil), io...),
		WithPlacement(Placement{Blocks: upperBlocks(nl, cut, upper),
			Rest: &Place{On: dev}, Head: &Place{On: dev}, Strict: true}))...)
	defer st.Close()
	if err := st.SetDevice(g); err != nil {
		t.Fatalf("blocks [0,%d) and the projection on %s and [%d,%d) on %s: %v (%s)", cut, dev, cut, nl, upper, err, g.Err())
	}
	headOn(t, st, dev)
	for li := range nl {
		to := dev
		if li >= cut {
			to = upper
		}
		want := to
		if want == device.CPU {
			want = ""
		}
		if at, _ := st.DeviceOf(li); at != want {
			t.Fatalf("block %d is on %q where it was put on %s: %s", li, at, to, crossWhere(st, nl))
		}
	}

	// The prompt stands apart: its rows are gathered too, and the defect
	// showed from the first token after it.
	if _, err := st.Prefill(prompt); err != nil {
		t.Fatal(err)
	}
	s0 := g.Stats()
	var worst float64
	for i, id := range ids {
		lg, err := st.Forward(id)
		if err != nil {
			t.Fatalf("token %d: %v", i, err)
		}
		e, _ := nmseOf(lg, want[i+1])
		worst = max(worst, e)
		if bound := max(3*band[i+1], 1e-6); e > bound {
			t.Errorf("token %d: NMSE %.3e from the CPU's, above %.3e (one card's %.3e)", i, e, bound, band[i+1])
		}
		if Greedy(lg) != Greedy(want[i+1]) {
			t.Errorf("token %d: greedy %d, the CPU's %d (NMSE %.3e)", i, Greedy(lg), Greedy(want[i+1]), e)
		}
		if se, _ := nmseOf(st.ple, wantSide[i]); !(se <= 1e-8) {
			t.Errorf("token %d: the side inputs the host holds are %.3e from the CPU's: the card gathered them and kept them", i, se)
		}
	}
	s := g.Stats()
	switch {
	case s.SideInputReads-s0.SideInputReads < ntok:
		t.Fatalf("the gather's side inputs came back for %d of %d tokens: the gate proved nothing", s.SideInputReads-s0.SideInputReads, ntok)
	case s.EmbedReadBacks != s0.EmbedReadBacks:
		t.Fatalf("%d row(s) were gathered in a submission of their own: the gather did not ride the call and the gate proved nothing",
			s.EmbedReadBacks-s0.EmbedReadBacks)
	case s.Chains == s0.Chains:
		t.Fatalf("no call chained its scratch sets: the gather was its submission's last segment and the gate proved nothing")
	}
	formedAtPlacement(t, g)
	t.Logf("blocks [0,%d) and the projection on %s, [%d,%d) on %s: worst NMSE %.3e from the CPU's (one card's %.3e); "+
		"%d side inputs read back over %d chained submissions", cut, dev, cut, nl, upper, worst, band[len(band)-1],
		s.SideInputReads-s0.SideInputReads, s.Chains-s0.Chains)
}

// devList is the tier's devices: both cards, or the one beside the CPU.
func devList(dev, upper string) string {
	if upper == device.CPU {
		return dev
	}
	return dev + "," + upper
}

// upperBlocks places blocks [cut, nl) on upper.
func upperBlocks(nl, cut int, upper string) map[int]Place {
	up := map[int]Place{}
	for li := cut; li < nl; li++ {
		up[li] = Place{On: upper}
	}
	return up
}
