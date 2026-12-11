package composer

// What a backend's lowering of the IR does, by its API's name (backend.API).

// ExactDivOn reports whether ir.OpDiv is the IEEE quotient on the backend of
// api: PTX's div.rn is. SPIR-V's OpFDiv is allowed 2.5 ulp, and Metal's
// division is the library's math mode's.
func ExactDivOn(api string) bool { return api == "ptx" }

// ExactArithOn reports whether a backend's lowering rounds every float
// operation alone (PTX's .rn arithmetic), so two kernels computing a value
// by the same operations write its same bits. SPIR-V lowers an Fma as an
// unfused pair with no NoContraction decoration and MSL compiles with fast
// math, so a driver may contract one kernel's sums differently from
// another's.
func ExactArithOn(api string) bool { return api == "ptx" }

// HalfPairsOn reports whether a backend's lowering runs packed binary16
// arithmetic (ir.OpSubF16x2, ir.OpFmaF16x2): PTX's sub.rn.f16x2 and
// fma.rn.f16x2.
func HalfPairsOn(api string) bool { return api == "ptx" }

// BytePermOn reports whether a backend's lowering selects bytes by a
// word's selectors (ir.OpPerm): PTX's prmt.b32.
func BytePermOn(api string) bool { return api == "ptx" }

// VectorLoadsOn reports whether a backend's lowering reads several words of
// a buffer in one access (ir.OpLoadV): PTX's ld.global.v4.
func VectorLoadsOn(api string) bool { return api == "ptx" }

// RangeRegsOn is the registers a range lane holds beside its query values
// on the backend of api, 0 where its compiler's report was never read:
// ptxas's on sm_70, 211 at four heads of 32 values and 241 at five, neither
// spilling, while six spill. The report is not the values plus a constant
// (three heads of 32 read 177 to 243 by the key heads), so
// TestGroupedRangeKeepsItsRegisters holds every group the bound admits to
// no spill; a later compute capability takes the term ungated.
func RangeRegsOn(api string) int {
	if api == "ptx" {
		return 83
	}
	return 0
}
