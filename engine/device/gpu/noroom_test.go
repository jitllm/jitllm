package gpu

import (
	"errors"
	"fmt"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/backend/cuda"
)

// TestAutoOnAFullCardSaysNoRoom: auto that opens nothing says why. A card
// CUDA counts whose context the driver refused for memory is full
// (ErrNoRoom), which the server's memory policy opens again once the card
// has room; a host with no CUDA, or a card refused for another reason, has
// no backend, and nothing is tried again.
//
// VIOLATION SIGNATURE. Every refusal read as full fails not-memory (a host
// whose driver fails would be tried forever); none read as full fails full.
func TestAutoOnAFullCardSaysNoRoom(t *testing.T) {
	oom := fmt.Errorf("cuda: cuCtxCreate: out of memory: %w", cuda.ErrOutOfMemory)
	for _, tc := range []struct {
		name  string
		count error
		open  error
		full  bool
	}{
		{"full", nil, oom, true},
		{"no-cuda", errors.New("fake: no libcuda"), oom, false},
		{"not-memory", nil, errors.New("cuda: cuCtxCreate: unknown error"), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, b := fakeHost(t)
			b.cudaCount = func() (int, error) { return 1, tc.count }
			opens := 0
			b.openCUDA = func(int, backend.Opts) (backend.Device, error) {
				opens++
				return nil, tc.open
			}
			b.openEach = func(backend.Opts) []backend.Device { return nil }
			es, err := ParseDevices("auto")
			if err != nil {
				t.Fatal(err)
			}
			devs, _, _, _, err := openEntries(es, openOpts{spec: "auto", kb: knobs{tune: TuneOff}, back: b})
			if len(devs) != 0 || err == nil {
				t.Fatalf("auto with no device that opens: %d devices, %v", len(devs), err)
			}
			if got := errors.Is(err, ErrNoRoom); got != tc.full {
				t.Fatalf("%v: full %v, want %v", err, got, tc.full)
			}
			if tc.count == nil && opens != 1 {
				t.Fatalf("CUDA counted a card and auto asked it %d times why it did not open, want once", opens)
			}
			t.Logf("%s: %v", tc.name, err)
		})
	}
}
