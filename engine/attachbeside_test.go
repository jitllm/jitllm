package engine

import (
	"errors"
	"math"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestAttachPlacesAsSetDeviceDoes: an instance given its card at
// construction (WithAttach), the CPU not listed, composes the CPU's parts
// beside the card's opening and placement and ends as one placed after
// NewInstance (SetDevice): every block and the output projection on the card,
// the parts on the CPU, the opener called once, the same greedy tokens and
// logits at every step, and nothing composed on the CPU or the card at a step.
//
// VIOLATION SIGNATURE. An opener that fails fails NewInstance with its error;
// one that never left the parts forming would leave the instance with no
// head, which the greedy comparison, run on it, must fail.
func TestAttachPlacesAsSetDeviceDoes(t *testing.T) {
	path := jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf"))
	for _, spec := range testdevices.Specs("cuda:0") {
		t.Run(spec, func(t *testing.T) { attachPlacesAsSetDeviceDoes(t, path, spec) })
	}
}

func attachPlacesAsSetDeviceDoes(t *testing.T, path, spec string) {
	const ntok = 8
	card := gpu.DeviceName(spec)
	open := func(t *testing.T) (*model.Model, *gpu.GPU) {
		t.Helper()
		g, err := openGPU(t, gpu.WithDevices(spec), gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil || g == nil {
			noDevice(t, spec, err)
		}
		m, err := model.Open(path)
		if err != nil {
			g.Close()
			t.Fatal(err)
		}
		t.Cleanup(func() { g.Close(); m.Close() })
		return m, g
	}
	run := func(t *testing.T, m *model.Model, st *Instance) ([]int32, [][]float32) {
		t.Helper()
		for li := st.lo; li < st.hi; li++ {
			if at := st.WhereIs(li); at != card {
				t.Fatalf("block %d is on %s, not %s", li, at, card)
			}
		}
		if !st.HeadOnDevice() {
			t.Fatalf("the output projection is not on %s", card)
		}
		asks := map[string]int64{device.CPU: st.Account(device.CPU).Asks, card: st.Account(card).Asks}
		logits, err := st.Prefill(m.Vocab.Encode("The capital of France is a city that", true))
		if err != nil {
			t.Fatal(err)
		}
		var toks []int32
		var lg [][]float32
		for range ntok {
			lg = append(lg, append([]float32(nil), logits...))
			next := Greedy(logits)
			toks = append(toks, next)
			if logits, err = st.Forward(next); err != nil {
				t.Fatal(err)
			}
		}
		for dev, n := range asks {
			if a := st.Account(dev).Asks; a != n {
				t.Errorf("%s: %d form(s) asked at a step: a step composes nothing", dev, a-n)
			}
		}
		return toks, lg
	}
	opts := []Option{WithKVF16(false), WithDevices(spec)}

	m, g := open(t)
	ctl := testInstance(t, m, 64, opts...)
	if err := ctl.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	want, wantLg := run(t, m, ctl)
	ctl.Close()

	m, g = open(t)
	calls := 0
	opener := func() (device.Layer, error) {
		calls++
		return g, nil
	}
	st := testInstance(t, m, 64, append(opts, WithAttach(opener, -1))...)
	t.Cleanup(func() { st.Close() })
	if calls != 1 {
		t.Fatalf("the opener was called %d time(s), want 1", calls)
	}
	if st.heads == nil {
		t.Fatal("the instance placed no head on the CPU")
	}
	got, gotLg := run(t, m, st)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("step %d: token %d attached at construction, %d attached after", i, got[i], want[i])
		}
		d := 0.0
		for j := range wantLg[i] {
			d = max(d, math.Abs(float64(gotLg[i][j]-wantLg[i][j])))
		}
		if d > 1e-3 {
			t.Errorf("step %d: the logits differ by %.3g", i, d)
		}
	}

	m, _ = open(t)
	refused := errors.New("the card did not come up")
	if bad, err := NewInstance(m, 64, append(opts, WithAttach(func() (device.Layer, error) { return nil, refused }, -1))...); !errors.Is(err, refused) {
		if bad != nil {
			bad.Close()
		}
		t.Fatalf("an opener that failed: NewInstance gave %v, want its error", err)
	}
}
