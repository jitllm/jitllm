package cpu

import (
	"slices"
	"testing"
)

// TestUnusedNamesWhatNoKernelUses: the AVX-512 bits reach the hardware report
// through Unused and nowhere else, and on a host without them both the probe
// and the report are empty -- so the lines an owner of such a part would read
// are never executed by TestFeaturesAgreeWithTheKernel on this box. They are
// executed here, from a feature set built by hand.
//
// VIOLATION SIGNATURE. A set that names the subsets it does not have, drops
// one it does, or claims the OS saves ZMM state when XCR0 says otherwise:
// each case below differs from its neighbour by one bit.
func TestUnusedNamesWhatNoKernelUses(t *testing.T) {
	for _, c := range []struct {
		name string
		f    Features
		want []string
	}{
		{"nothing of it", Features{AVX2: true, FMA: true, F16C: true, OSAVX: true}, nil},
		{"the four subsets and the OS", Features{
			AVX512F: true, AVX512DQ: true, AVX512BW: true, AVX512VL: true, OSAVX512: true,
		}, []string{"avx512f", "avx512dq", "avx512bw", "avx512vl"}},
		{"with the EVEX vnni", Features{
			AVX512F: true, AVX512DQ: true, AVX512BW: true, AVX512VL: true,
			AVX512VNNI: true, OSAVX512: true,
		}, []string{"avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512-vnni"}},
		// Skylake-SP: the subsets without either VNNI.
		{"no vnni", Features{
			AVX512F: true, AVX512DQ: true, AVX512BW: true, AVX512VL: true, OSAVX512: true,
		}, []string{"avx512f", "avx512dq", "avx512bw", "avx512vl"}},
		// noxsave, or a hypervisor that masks the state: the units are there
		// and the first EVEX instruction would fault.
		{"the units, no OS state", Features{
			AVX512F: true, AVX512DQ: true, AVX512BW: true, AVX512VL: true,
		}, []string{"avx512f", "avx512dq", "avx512bw", "avx512vl", "no os state"}},
		{"one subset alone", Features{AVX512F: true, OSAVX512: true}, []string{"avx512f"}},
		// The EVEX VNNI on a part whose state the OS does not save.
		{"evex vnni alone, no OS state", Features{AVX512VNNI: true}, []string{"avx512-vnni", "no os state"}},
	} {
		if got := c.f.Unused(); !slices.Equal(got, c.want) {
			t.Errorf("%s: Unused() = %v, want %v", c.name, got, c.want)
		}
	}
}
