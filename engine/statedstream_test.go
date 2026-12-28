package engine

import (
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestAStatedStreamPlacementLandsAsStated: the report's mixed placement,
// -devices CARD,cpu -placement 'K-N=CARD~': the last blocks streamed through
// the card, the rest left to the engine. The card is budgeted to hold the
// first quarter of the rest resident, as that placement charges it, and four
// of the widest streamed block beside them for the slots. Under that budget
// every streamed block lands on the card, none is declined, the engine's own
// blocks take what room the streamed ones leave and the rest run on the CPU,
// and a prompt and tokens run on it.
//
// It runs a dense model and gpt-oss-20b, the mixture of the report, whose
// blocks 17-23 were streamed there.
//
// VIOLATION SIGNATURE. Offering the engine's blocks first fills the card
// with resident blocks before a streamed one is offered: "cuda:0 declined
// block 17, which the placement names; the engine placed it instead", 4 of
// 24 blocks on the card on the report's 2 GiB.
func TestAStatedStreamPlacementLandsAsStated(t *testing.T) {
	for _, name := range []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "gpt-oss-20b-MXFP4.gguf"} {
		t.Run(name, func(t *testing.T) {
			path := jlmOf(t, testmodels.Path(name))
			for _, spec := range testdevices.Specs("cuda:0") {
				t.Run(spec, func(t *testing.T) { statedStreamPlacement(t, path, spec) })
			}
		})
	}
}

func statedStreamPlacement(t *testing.T, path, spec string) {
	card := device.Name(spec)
	probe, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	nl := probe.Cfg.NLayer
	// The report's shape: the last 7 of 24 streamed, a quarter of the rest
	// resident.
	first := nl - nl*7/24
	resident := first / 4
	var widest uint64
	for li := first; li < nl; li++ {
		n, _ := probe.BlockBytes(li)
		widest = max(widest, n)
	}
	probe.Close()
	cpu := &Place{On: device.CPU}
	attach := func(t *testing.T, budget uint64, pl Placement) (*model.Model, *Instance, *gpu.GPU, error) {
		t.Helper()
		ds := spec
		if budget > 0 {
			ds += "=" + strconv.FormatUint(budget, 10)
		}
		g, err := openGPU(t, gpu.WithDevices(ds), gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil || g == nil {
			noDevice(t, ds, err)
		}
		m, err := model.Open(path)
		if err != nil {
			g.Close()
			t.Fatal(err)
		}
		st := testInstance(t, m, 128, WithKVF16(false), WithDevices(spec, device.CPU), WithPlacement(pl))
		err = st.SetDevice(g)
		t.Cleanup(func() { st.Close(); g.Close(); m.Close() })
		return m, st, g, err
	}
	used := func(t *testing.T, pl Placement) uint64 {
		t.Helper()
		_, st, g, err := attach(t, 0, pl)
		if err != nil {
			t.Fatal(err)
		}
		u := g.Budgets()[0].Used
		t.Logf("%d block(s) on %s charge %d bytes", st.devCount(), card, u)
		return u
	}
	named := func(lo, hi int, p Place) map[int]Place {
		bs := map[int]Place{}
		for li := lo; li < hi; li++ {
			bs[li] = p
		}
		return bs
	}
	// What the card charges with the first blocks resident, and room for
	// the streamed blocks' slots beside them: a slot is a block's page, and
	// a card streams through no more than four.
	res := used(t, Placement{Blocks: named(0, resident, Place{On: card}), Rest: cpu, Head: cpu})
	budget := res + 4*widest
	t.Logf("budget %d: %d resident block(s) charge %d, the widest streamed block is %d", budget, resident, res, widest)

	m, st, g, err := attach(t, budget, Placement{Blocks: named(first, nl, Place{On: card, Stream: true}), Head: cpu})
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range st.DeviceDeclines() {
		if strings.Contains(d.Why, "which the placement names") {
			t.Errorf("%d block(s): %s", d.Blocks, d.Why)
		}
	}
	var where []string
	onCard := 0
	for li := 0; li < nl; li++ {
		at := st.WhereIs(li)
		if at == card {
			onCard++
		}
		if li >= first && at != card {
			t.Errorf("block %d, which the placement streams through %s, runs on %s", li, card, at)
		}
		where = append(where, strconv.Itoa(li)+"@"+at)
	}
	if t.Failed() {
		t.Fatalf("under %d bytes: %v; %s", budget, where, g.Err())
	}
	if onCard < nl-first+resident {
		t.Errorf("%d block(s) on %s, where the budget holds the %d streamed and %d resident: %v",
			onCard, card, nl-first, resident, where)
	}
	ps := g.Stats()
	logits, err := st.Prefill(m.Vocab.Encode("The capital of France is a city that", true))
	if err != nil {
		t.Fatal(err)
	}
	for range 4 {
		if logits, err = st.Forward(Greedy(logits)); err != nil {
			t.Fatal(err)
		}
	}
	for _, v := range logits {
		if v != v {
			t.Fatalf("a NaN logit after the prompt and 4 tokens on the stated placement")
		}
	}
	t.Logf("under %d bytes: %d of %d blocks on %s, %d page-ins over the run: %v",
		budget, onCard, nl, card, g.Stats().PageIns-ps.PageIns, where)
}
