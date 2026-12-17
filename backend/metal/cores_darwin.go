//go:build darwin

package metal

import (
	"bytes"
	"syscall"
	"unsafe"

	"github.com/samyfodil/jit/cfunc"
)

// GPUCores is the GPU's core count as the IORegistry states it: the
// "gpu-core-count" property of the AGXAccelerator service (the number System
// Information reports), or 0 when it cannot be read. Metal states neither the
// count nor any forward-progress guarantee between threadgroups; the grid
// barrier's co-residency limit (backend.GridLimit) is one threadgroup per core,
// a reasoned bound rather than a driver guarantee. It is read once, at open.
func (c *Ctx) GPUCores() int { return c.cores }

func readGPUCores() int {
	iokit, err := cfunc.Open("/System/Library/Frameworks/IOKit.framework/IOKit")
	if err != nil {
		return 0
	}
	cf, err := cfunc.Open("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
	if err != nil {
		return 0
	}
	matching := cfunc.Fn1[unsafe.Pointer, *byte](iokit, "IOServiceMatching")
	getService := cfunc.Fn2[uint32, uint32, unsafe.Pointer](iokit, "IOServiceGetMatchingService")
	property := cfunc.Fn4[unsafe.Pointer, uint32, unsafe.Pointer, unsafe.Pointer, uint32](iokit, "IORegistryEntryCreateCFProperty")
	release := cfunc.Fn1[int32, uint32](iokit, "IOObjectRelease")
	cfString := cfunc.Fn3[unsafe.Pointer, unsafe.Pointer, *byte, uint32](cf, "CFStringCreateWithCString")
	cfNumber := cfunc.Fn3[uint8, unsafe.Pointer, int32, *int64](cf, "CFNumberGetValue")
	cfRelease := cfunc.Fn1[cfunc.Void, unsafe.Pointer](cf, "CFRelease")

	class := []byte("AGXAccelerator\x00")
	// IOServiceGetMatchingService consumes the matching dictionary.
	svc := getService(0, matching(&class[0]))
	if svc == 0 {
		return 0
	}
	defer release(svc)
	keyName := []byte("gpu-core-count\x00")
	const utf8 = 0x08000100 // kCFStringEncodingUTF8
	key := cfString(nil, &keyName[0], utf8)
	if key == nil {
		return 0
	}
	defer cfRelease(key)
	num := property(svc, key, nil, 0)
	if num == nil {
		return 0
	}
	defer cfRelease(num)
	var n int64
	const sint64 = 4 // kCFNumberSInt64Type
	if cfNumber(num, sint64, &n) == 0 || n <= 0 {
		return 0
	}
	return int(n)
}

// registryPath is the IOService-plane path of the IORegistry entry whose ID
// is id (Ctx.Identity), "" where it cannot be read.
func registryPath(id uint64) string {
	if id == 0 {
		return ""
	}
	iokit, err := cfunc.Open("/System/Library/Frameworks/IOKit.framework/IOKit")
	if err != nil {
		return ""
	}
	idMatching := cfunc.Fn1[unsafe.Pointer, uint64](iokit, "IORegistryEntryIDMatching")
	getService := cfunc.Fn2[uint32, uint32, unsafe.Pointer](iokit, "IOServiceGetMatchingService")
	getPath := cfunc.Fn3[int32, uint32, *byte, *byte](iokit, "IORegistryEntryGetPath")
	release := cfunc.Fn1[int32, uint32](iokit, "IOObjectRelease")
	m := idMatching(id)
	if m == nil {
		return ""
	}
	svc := getService(0, m)
	if svc == 0 {
		return ""
	}
	defer release(svc)
	plane := []byte("IOService\x00")
	var path [512]byte // io_string_t
	if getPath(svc, &plane[0], &path[0]) != 0 {
		return ""
	}
	if i := bytes.IndexByte(path[:], 0); i >= 0 {
		return string(path[:i])
	}
	return ""
}

// osBuild is the system's build (Ctx.Driver), "" where it cannot be read.
func osBuild() string {
	v, err := syscall.Sysctl("kern.osversion")
	if err != nil {
		return ""
	}
	return v
}
