package engine

import (
	"math"
	"os"
	"strconv"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestInputRowsAFullHeadCardCannotGather places blocks 0-2 on one card, the
// head and the blocks after them on a second, which gathers a chunk's input
// rows into buffers of its own (GPU.embedRows), and the last block on the CPU.
// The rows' buffers are taken at the head's placement, beside its tables: the
// head is placed with them or refused for its own room, and no step charges
// the cards' scratch for them. So the second card, capped at what the
// placement with room holds plus a MiB, gathers every chunk's rows itself,
// none declined for room at a step, and answers within three times the band
// the placement with room shows. The bug this gate was
// written for answered for rows nothing wrote: the first chunk ran on zeros,
// every history page of the second card's blocks zero, NMSE 1.46 against the
// host.
//
// VIOLATION SIGNATURE. Rows' buffers taken at the first call instead, as
// they were before placement took them, grow the scratch the placement with
// room charged by the rows' bytes at that call.
func TestInputRowsAFullHeadCardCannotGather(t *testing.T) {
	p := jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.jlm"))
	if _, err := os.Stat(p); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", err)
	}
	m, err := model.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	var prompt []int32
	for len(prompt) < 1100 {
		prompt = append(prompt, m.Vocab.Encode("The capital of France is Paris. Water boils at 100 degrees. ", false)...)
	}
	host := testInstance(t, m, len(prompt)+2)
	want, err := host.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	want = append([]float32(nil), want...)
	host.Close()
	second := testdevices.Within([]string{"cuda:1", "vulkan:1"})
	if len(second) == 0 {
		noDevice(t, "second device", nil)
	}
	testdevices.Require(t, "cuda:0", second[0])
	placement := func() Placement {
		place := Placement{Blocks: map[int]Place{}, Head: &Place{On: second[0]}, Strict: true}
		for li := 0; li < m.Cfg.NLayer; li++ {
			place.Blocks[li] = Place{On: second[0]}
			if li < 3 {
				place.Blocks[li] = Place{On: "cuda:0"}
			}
		}
		place.Blocks[m.Cfg.NLayer-1] = Place{On: device.CPU}
		return place
	}
	open := func(limit uint64) *gpu.GPU {
		spec := "cuda:0," + second[0]
		if limit > 0 {
			spec += "=" + strconv.FormatUint(limit, 10)
		}
		g, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil || g == nil {
			noDevice(t, spec, err)
		}
		return g
	}
	// The placement with room: its rows gathered on the card, and the band.
	probe := open(0)
	pi, err := NewInstance(m, len(prompt)+2, WithPlacement(placement()))
	if err != nil {
		t.Fatal(err)
	}
	if err := pi.SetDevice(probe); err != nil {
		t.Fatal(err)
	}
	held, placed := probe.Budgets()[1].Used, probe.Stats().ScratchBytes
	free, err := pi.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	if grown := probe.Stats().ScratchBytes; grown != placed {
		t.Errorf("the cards' scratch went from %d bytes at placement to %d at the prefill: a step took buffers the placement did not", placed, grown)
	}
	band, _ := nmseOf(free, want)
	served, declined := pi.Account(second[0]).Steps.Of(device.ComposedEmbed | device.PromptEmbed)
	pi.Close()
	probe.Close()
	if served == 0 || declined[device.DeclineNoRoom] > 0 {
		t.Fatalf("with room %s gathered %d chunk(s)' input rows and declined %d for room: the arm the cap is cut from is not the card's rows",
			second[0], served, declined[device.DeclineNoRoom])
	}
	limit := held + 1<<20
	g := open(limit)
	defer g.Close()
	in, err := NewInstance(m, len(prompt)+2, WithPlacement(placement()))
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	in.SetRelocate(false)
	if err := in.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	got, err := in.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	served, declined = in.Account(second[0]).Steps.Of(device.ComposedEmbed | device.PromptEmbed)
	if served == 0 || declined[device.DeclineNoRoom] > 0 {
		t.Errorf("under %d bytes (%d held with room) %s gathered %d chunk(s)' input rows and declined %d for room at a step: "+
			"the rows' buffers are placement's, taken with the head or refusing it", limit, held, second[0], served, declined[device.DeclineNoRoom])
	}
	nm, _ := nmseOf(got, want)
	t.Logf("NMSE %.3e against the host, the placement with room %.3e; greedy %d vs %d", nm, band, Greedy(got), Greedy(want))
	if math.IsNaN(nm) || nm > 3*band {
		t.Errorf("NMSE %.3e against the host, past three times the placement with room's %.3e: the chunks ran on rows nothing wrote", nm, band)
	}
}
