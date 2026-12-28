package main

import (
	"io"
	"os"
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
)

// runAccount is run's account of the prompt and the decode it times, under
// JITLLM_ACCOUNT=1: the per-token lines speed prints for its timed rounds,
// read from the card's counters around the run's own prompt and decode, so a
// row's run says where its token went without a second harness.
type runAccount struct {
	g      *gpu.GPU
	ctr    *backend.Counters
	p0, d0 gpu.Stats
	dc0    backend.DriverCalls
}

// newRunAccount arms the kernel clock under JITLLM_CUDA_KERNEL_TIMING=1
// before the warm-ups, so the decode graphs they capture carry its events; it
// is nil, and every method a no-op, without JITLLM_ACCOUNT=1 or a card.
func newRunAccount(dev device.Card) *runAccount {
	g, ok := dev.(*gpu.GPU)
	if !ok || os.Getenv("JITLLM_ACCOUNT") != "1" {
		return nil
	}
	ctr := g.Counters()
	ctr.SetCUDAKernelTiming(os.Getenv("JITLLM_CUDA_KERNEL_TIMING") == "1")
	return &runAccount{g: g, ctr: ctr}
}

// promptStarts starts the account at the timed prompt, dropping what the
// warm-ups' kernels recorded.
func (a *runAccount) promptStarts() {
	if a == nil {
		return
	}
	a.p0 = a.g.Stats()
	a.ctr.CUDAKernelTimes()
}

// decodeStarts marks the end of the prompt and the start of the decode, and
// prints the prompt's kernel times (JITLLM_CUDA_KERNEL_TIMING=1) so the
// decode's are its own.
func (a *runAccount) decodeStarts(w io.Writer, rows int, prefill time.Duration) {
	if a == nil {
		return
	}
	a.d0 = a.g.Stats()
	printPromptStreams(w, a.d0, a.p0, rows, prefill)
	printKernelTimes(w, a.ctr, "prompt", 1)
	a.dc0 = a.ctr.DriverCalls()
}

// decodeEnds prints the decode's per-token account over its n tokens.
func (a *runAccount) decodeEnds(w io.Writer, n int, decode time.Duration) {
	if a == nil || n == 0 {
		return
	}
	now := a.g.Stats()
	printHostPerToken(w, now, a.d0, a.ctr.DriverCalls(), a.dc0, n)
	printTokenAccount(w, a.d0, now, n, decode)
	printKernelTimes(w, a.ctr, "token", n)
}
