package cpu

import (
	"unsafe"

	"github.com/jitllm/jitllm/composer/x86"
)

// Features is what this CPU can execute, probed once and asked by the emitters.
//
// There is no option, environment variable or build tag for any of it: an
// engine that has to be told its host's capabilities is wrong by default on
// every unconfigured machine. The probe is cheap (CPUID, once per process), so
// it is not cached to disk; what is cached is the expensive decision (pack
// width, split), keyed on the bytes EmitNative produces, which moves when the
// capability set moves. See .notes/design/inferred-kernels.md.
type Features struct {
	// The SSE family, all from CPUID leaf 1 (SSE2 is EDX bit 26; the rest are
	// ECX). They are what the SSE tier is built on (tier.go): SSSE3 carries
	// PMADDUBSW, PSHUFB and PSIGNB, SSE4.1 carries PMOVZX/PMOVSX. SSE2 is part
	// of x86-64 itself and is probed anyway, so a hypervisor that masks it is a
	// named refusal rather than an assumption.
	//
	// They need no OS half: long mode cannot run without the OS managing XMM
	// state, so there is no XCR0 question for a 128-bit register.
	SSE2   bool
	SSE3   bool
	SSSE3  bool
	SSE41  bool
	SSE42  bool
	POPCNT bool

	AVX2 bool
	FMA  bool
	F16C bool
	// BMI2 carries SHRX/SHLX, shifts by a register that is not CL.
	BMI2 bool

	// AVXVNNI is the VEX-encoded VPDPBUSD every quantized kernel emits:
	// one instruction for a four-byte int8 dot product. Alder Lake and Zen 4
	// have it; Skylake-SP, Haswell and everything older do not.
	AVXVNNI bool

	// AVX512VNNI is the same operation EVEX-encoded, a different instruction on
	// a different generation. A part can have one, both or neither (Alder Lake
	// has AVX-VNNI and no AVX-512; Skylake-SP has AVX-512 and neither VNNI), so
	// each is asked separately.
	AVX512VNNI bool

	AVX512F  bool
	AVX512BW bool
	AVX512DQ bool
	AVX512VL bool

	// OSAVX and OSAVX512 are the operating system's half of the answer, read
	// from XCR0: the OS saves the state across a context switch. Without it
	// (noxsave, an old hypervisor) the CPUID bit is set and the first
	// instruction raises #UD. UsableAVX2 requires OSAVX, and OSAVX512 is
	// what Unused states about a part no emitter here reaches.
	OSAVX    bool
	OSAVX512 bool
	// DotProd is arm64's FEAT_DotProd: never set on an x86.
	DotProd bool
}

// UsableAVX2 is AVX2 plus the OS saving YMM state.
func (f Features) UsableAVX2() bool { return f.OSAVX && f.AVX2 }

// Probe is this CPU's capability set, probed when asked: a CPU device states
// its own through its Target (Target.Features).
func Probe() Features { return probeFeatures() }

// withoutDotProd has nothing to take away on amd64, which runs no A64 code.
func withoutDotProd(*Features) {}

// tierOfCPU is the instruction-set tier f runs: TierAVX2 when AVX2, FMA and
// F16C are usable, TierSSE when the SSE floor holds instead, and TierNone
// below that. See tier.go.
func tierOfCPU(f Features) Tier { return tierOf(f) }

// cpuid runs the composer's CPUID read (x86.CPUIDRead) and returns EAX, EBX,
// ECX, EDX. It is generated at run time, as every kernel is, which reads
// CPUID with no dependency and no assembly of this package's own: every
// amd64 OS answers it alike, where the OS's own report of the features is
// partial on some (Windows names neither AVX-VNNI nor, before 10 2004, the
// SSE4 and AVX levels).
func cpuid(leaf, sub int32) (eax, ebx, ecx, edx uint32, ok bool) {
	code, err := mapProbe(x86.CPUIDRead(leaf, sub))
	if err != nil {
		return 0, 0, 0, 0, false
	}
	defer code.Close()
	var out [8]uint64
	args := Args{Out: (*float32)(unsafe.Pointer(&out[0]))}
	code.Call(&args)
	return uint32(out[0]), uint32(out[1]), uint32(out[2]), uint32(out[3]), true
}

// mapProbe maps a probe's code, or passes on the error emitting it met.
func mapProbe(b []byte, err error) (*Code, error) {
	if err != nil {
		return nil, err
	}
	return mapExec(b)
}

func probeFeatures() Features {
	var features Features
	max, _, _, _, ok := cpuid(0, 0)
	if !ok || max < 1 {
		return features
	}
	// Leaf 1 ECX: OSXSAVE bit 27, AVX 28, FMA 12, F16C 29.
	_, _, ecx1, edx1, ok := cpuid(1, 0)
	if !ok {
		return features
	}
	// Leaf 1 EDX bit 26 SSE2; ECX bit 0 SSE3 (/proc/cpuinfo's "pni"), 9 SSSE3,
	// 19 SSE4.1, 20 SSE4.2, 23 POPCNT.
	features.SSE2 = edx1&(1<<26) != 0
	features.SSE3 = ecx1&(1<<0) != 0
	features.SSSE3 = ecx1&(1<<9) != 0
	features.SSE41 = ecx1&(1<<19) != 0
	features.SSE42 = ecx1&(1<<20) != 0
	features.POPCNT = ecx1&(1<<23) != 0
	features.FMA = ecx1&(1<<12) != 0
	features.F16C = ecx1&(1<<29) != 0
	osxsave := ecx1&(1<<27) != 0
	avx := ecx1&(1<<28) != 0

	// XGETBV is only legal when OSXSAVE is set; otherwise it raises #UD.
	if osxsave {
		if code, err := mapProbe(x86.XCR0Read()); err == nil {
			var out [2]uint64
			args := Args{Out: (*float32)(unsafe.Pointer(&out[0]))}
			code.Call(&args)
			code.Close()
			x := uint32(out[0])
			// XCR0 bit 1 SSE, 2 YMM_Hi128; 5 opmask, 6 ZMM_Hi256, 7 Hi16_ZMM.
			features.OSAVX = avx && x&0x6 == 0x6
			features.OSAVX512 = features.OSAVX && x&0xE0 == 0xE0
		}
	}

	if max >= 7 {
		// Leaf 7.0 EBX: AVX2 5, AVX512F 16, AVX512DQ 17, AVX512BW 30,
		// AVX512VL 31. ECX: AVX512VNNI 11.
		_, ebx7, ecx7, _, ok := cpuid(7, 0)
		if ok {
			features.AVX2 = ebx7&(1<<5) != 0
			features.BMI2 = ebx7&(1<<8) != 0
			features.AVX512F = ebx7&(1<<16) != 0
			features.AVX512DQ = ebx7&(1<<17) != 0
			features.AVX512BW = ebx7&(1<<30) != 0
			features.AVX512VL = ebx7&(1<<31) != 0
			features.AVX512VNNI = ecx7&(1<<11) != 0
		}
		// Leaf 7.1 EAX bit 4: AVX-VNNI, the VEX encoding.
		if eax71, _, _, _, ok := cpuid(7, 1); ok {
			features.AVXVNNI = eax71&(1<<4) != 0
		}
	}

	return features
}

// lowerTo clears what a host of tier t would not have (AtTier). It can only
// take capabilities AWAY -- a host cannot be made to execute an instruction
// it lacks -- so TierAVX2 (the top) clears nothing.
func lowerTo(f *Features, t Tier) {
	if t >= TierAVX2 {
		return
	}
	// Below the AVX2 tier: no VEX-encoded unit of any kind is usable.
	f.AVX2, f.FMA, f.F16C, f.BMI2 = false, false, false, false
	f.AVXVNNI, f.AVX512VNNI = false, false
	f.AVX512F, f.AVX512BW, f.AVX512DQ, f.AVX512VL = false, false, false, false
	f.OSAVX, f.OSAVX512 = false, false
	if t >= TierSSE {
		return
	}
	// Below the SSE floor: the two extensions the SSE tier assumes, and the
	// one above them, so the refuse-by-name path can be exercised.
	f.SSSE3, f.SSE41, f.SSE42 = false, false, false
}

// threadCode is the level-1 instruction cache's bytes over the hardware
// threads sharing it, as CPUID's deterministic cache parameters state them
// (leaf 4, AMD's 0x8000001D): 0 where neither describes one.
func threadCode() int {
	top, _, _, _, ok := cpuid(0, 0)
	if !ok {
		return 0
	}
	if top >= 4 {
		if n := codeCacheOf(4); n > 0 {
			return n
		}
	}
	const amdCaches = 0x8000001D
	ext, _, _, _, ok := cpuid(int32(-1<<31), 0)
	if !ok || uint32(ext) < amdCaches {
		return 0
	}
	leaf := uint32(amdCaches)
	return codeCacheOf(int32(leaf))
}

// codeCacheOf walks leaf's cache descriptors for the level-1 instruction
// cache: its ways, partitions, line bytes and sets multiplied, over the
// threads sharing it.
func codeCacheOf(leaf int32) int {
	for sub := int32(0); sub < 16; sub++ {
		eax, ebx, ecx, _, ok := cpuid(leaf, sub)
		if !ok || eax&0x1f == 0 {
			return 0
		}
		if eax&0x1f != 2 || eax>>5&7 != 1 {
			continue
		}
		size := int(ebx>>22+1) * int(ebx>>12&0x3ff+1) * int(ebx&0xfff+1) * int(ecx+1)
		return size / int(eax>>14&0xfff+1)
	}
	return 0
}

// dataCache is the level-1 data cache as CPUID's deterministic cache
// parameters state it (leaf 4, AMD's 0x8000001D): its size over its ways,
// and its ways. Zero where neither describes one.
func dataCache() DataCache {
	top, _, _, _, ok := cpuid(0, 0)
	if !ok {
		return DataCache{}
	}
	if top >= 4 {
		if d := dataCacheOf(4); d.Ways > 0 {
			return d
		}
	}
	const amdCaches = 0x8000001D
	ext, _, _, _, ok := cpuid(int32(-1<<31), 0)
	if !ok || uint32(ext) < amdCaches {
		return DataCache{}
	}
	leaf := uint32(amdCaches)
	return dataCacheOf(int32(leaf))
}

// dataCacheOf walks leaf's cache descriptors for the level-1 data cache.
func dataCacheOf(leaf int32) DataCache {
	for sub := int32(0); sub < 16; sub++ {
		eax, ebx, ecx, _, ok := cpuid(leaf, sub)
		if !ok || eax&0x1f == 0 {
			return DataCache{}
		}
		if eax&0x1f != 1 || eax>>5&7 != 1 {
			continue
		}
		ways := int(ebx>>22 + 1)
		return DataCache{Set: int(ebx>>12&0x3ff+1) * int(ebx&0xfff+1) * int(ecx+1), Ways: ways}
	}
	return DataCache{}
}
