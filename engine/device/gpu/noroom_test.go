package gpu

import (
	"errors"
	"fmt"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/backend/cuda"
)

// TestAutoOnAFullCardSaysNoRoom: auto that opens nothing says why, from the
// refusals of its own open. A card CUDA counts whose context the driver
// refused for memory is full (ErrNoRoom), which the server's memory policy
// opens again once the card has room; a host with no CUDA, or a card
// refused for another reason, has no backend, and nothing is tried again.
// Each card is asked once: the policy's try is one open, not two.
//
// VIOLATION SIGNATURE. Every refusal read as full fails not-memory (a host
// whose driver fails would be tried forever); none read as full fails full.
// Opening the card again to read why it refused: "asked it 2 times".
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
			b.openEach = func(o backend.Opts) ([]backend.Device, []error) {
				if _, err := b.cudaCount(); err != nil {
					return nil, []error{err}
				}
				_, err := b.openCUDA(0, o)
				return nil, []error{err}
			}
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
			want := 0
			if tc.count == nil {
				want = 1
			}
			if opens != want {
				t.Fatalf("auto asked the card %d times, want %d", opens, want)
			}
			t.Logf("%s: %v", tc.name, err)
		})
	}
}
