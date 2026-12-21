package cuda

import (
	"strings"
	"testing"
	"unsafe"
)

// The compute capability is the one attribute with no safe default: Target is
// the PTX .target every kernel on this card compiles against, the input to the
// matrix-instruction decision (ptx.QuadPairTiles) and the device's Arch(). A
// substituted architecture hands a Volta card Ampere matrix forms and PTX its
// driver refuses, and hides a newer card's own forms behind an older target
// ptxas silently accepts. So an unreadable capability is a refusal naming the
// attributes, never a guess.
//
// These arms run with no card in the machine: the driver's entry points are Go
// functions, which is the only way to make an attribute read fail on a host
// whose driver answers every one of them.

// stubDriver is a Driver whose entry points are Go functions. answers is what
// cuDeviceGetAttribute states per attribute; an attribute absent from it is
// refused with CUDA_ERROR_INVALID_VALUE, which is what a driver too old for an
// attribute does.
func stubDriver(answers map[int32]int32) *Driver {
	return &Driver{
		cuInit:           func(uint32) CUresult { return 0 },
		cuDeviceGetCount: func(n *int32) CUresult { *n = 1; return 0 },
		cuDeviceGet:      func(d *CUdevice, ord int32) CUresult { *d = CUdevice(ord + 1); return 0 },
		cuCtxCreate:      func(c *CUctx, _ uint32, _ CUdevice) CUresult { *c = 1; return 0 },
		cuCtxDestroy:     func(CUctx) CUresult { return 0 },
		cuGetErrorString: func(CUresult, *unsafe.Pointer) CUresult { return 0 },
		cuDeviceGetAttribute: func(v *int32, attr int32, _ CUdevice) CUresult {
			got, ok := answers[attr]
			if !ok {
				return 1 // CUDA_ERROR_INVALID_VALUE
			}
			*v = got
			return 0
		},
	}
}

// volta is a card that answers every attribute, a V100's figures: the positive
// arm, which also shows what a substituted sm_86 would have got wrong.
func volta() map[int32]int32 {
	return map[int32]int32{
		attrCCMajor: 7, attrCCMinor: 0,
		attrSMCount: 80, attrMaxTPM: 2048, attrRegsSM: 65536, attrShmSM: 98304,
		attrMaxGrid: 2147483647, attrL2: 6291456,
		attrClock: 1530000, attrMemClock: 877000, attrMemBus: 4096,
		attrIntegrated: 0, attrCanMapHost: 1, attrHostRegister: 1,
		attrCoopLaunch: 1,
	}
}

func TestOpenRefusesAnUnreadableComputeCapability(t *testing.T) {
	for _, tc := range []struct {
		name    string
		answers map[int32]int32
		names   []string
	}{
		{"neither", nil, []string{"COMPUTE_CAPABILITY_MAJOR"}},
		{"minor refused", map[int32]int32{attrCCMajor: 7}, []string{"COMPUTE_CAPABILITY_MINOR"}},
		{"major refused", map[int32]int32{attrCCMinor: 0}, []string{"COMPUTE_CAPABILITY_MAJOR"}},
		{"major zero", map[int32]int32{attrCCMajor: 0, attrCCMinor: 0}, []string{"COMPUTE_CAPABILITY_MAJOR"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d, err := stubDriver(tc.answers).OpenDevice(0)
			if err == nil {
				t.Fatalf("OpenDevice succeeded with Target %q on a driver that would not state the "+
					"compute capability; every kernel this device compiles would be emitted for "+
					"an architecture nothing read", d.Target)
			}
			for _, want := range tc.names {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("OpenDevice error %q does not name %s", err, want)
				}
			}
			if !strings.Contains(err.Error(), "cuDeviceGetAttribute") {
				t.Errorf("OpenDevice error %q does not name the call that failed", err)
			}
		})
	}

	t.Run("no attribute call at all", func(t *testing.T) {
		drv := stubDriver(volta())
		drv.cuDeviceGetAttribute = nil
		d, err := drv.OpenDevice(0)
		if err == nil {
			t.Fatalf("OpenDevice succeeded with Target %q on a driver with no cuDeviceGetAttribute", d.Target)
		}
		if !strings.Contains(err.Error(), "cuDeviceGetAttribute") {
			t.Errorf("OpenDevice error %q does not name the missing call", err)
		}
	})
}

// TestOpenReadsTheComputeCapability is the discriminating arm: the same stub,
// answering, opens and states the architecture it answered -- not sm_86, which
// is what a Volta card was handed before this was read.
func TestOpenReadsTheComputeCapability(t *testing.T) {
	d, err := stubDriver(volta()).OpenDevice(0)
	if err != nil {
		t.Fatalf("OpenDevice: %v", err)
	}
	defer d.Close()
	if d.Target != "sm_70" {
		t.Errorf("Target = %q, want sm_70 from major 7 minor 0", d.Target)
	}
	if d.slots != 80*2048 {
		t.Errorf("slots = %d, want %d: the stub's other attributes were not read either", d.slots, 80*2048)
	}
}
