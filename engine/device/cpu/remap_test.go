//go:build amd64 || arm64

package cpu

import (
	"testing"
	"unsafe"
)

// TestRemappedCodeRunsItsOwnInstructions maps a kernel, runs it and frees it,
// again and again, each time a different kernel of the same length, which the
// system tends to place where the last one was. arm64 caches instructions apart
// from data, so a kernel run without making its bytes visible to instruction
// fetch can run the freed kernel's instructions instead. A system that cleans
// a fresh page itself passes this without that maintenance too, so it holds
// the shipped path to its result rather than proving the flush.
func TestRemappedCodeRunsItsOwnInstructions(t *testing.T) {
	stale, reused := remapRounds(t, 4096, func(code []byte) (*byte, func() error, error) {
		c, err := mapExec(code)
		if err != nil {
			return nil, nil, err
		}
		return c.entry, c.Close, nil
	})
	if stale > 0 {
		t.Fatalf("%d of 4096 kernels stored another kernel's value", stale)
	}
	if reused == 0 {
		t.Fatal("no kernel was mapped where a freed one had been, so this run exercised nothing")
	}
	t.Logf("%d of 4096 kernels were mapped at the address of the one freed before them", reused)
}

// remapRounds maps n kernels one after another with mapFn, each storing its
// round, runs each and frees it, and counts the kernels that stored a value
// other than their own and those mapped at the previous kernel's address.
func remapRounds(t *testing.T, n int, mapFn func([]byte) (*byte, func() error, error)) (stale, reused int) {
	var out uint64
	args := Args{Scr: (*byte)(unsafe.Pointer(&out))}
	var last *byte
	for i := range n {
		v := uint32(0x5a5a0000) ^ uint32(i)
		entry, free, err := mapFn(storeConstCode(t, v))
		if err != nil {
			t.Fatal(err)
		}
		if entry == last {
			reused++
		}
		last = entry
		out = 0
		callKernel(entry, &args)
		if uint32(out) != v {
			stale++
		}
		if err := free(); err != nil {
			t.Fatal(err)
		}
	}
	return stale, reused
}
