//go:build darwin

// Package metal runs MSL compute kernels through Metal.framework.
//
// No cgo: the framework is dlopened for MTLCreateSystemDefaultDevice and
// everything else goes through the Objective-C runtime. On Apple Silicon every
// buffer is unified memory, so there is no staging path.
package metal

import (
	"fmt"
	"os"
	"runtime"
	"sync"
	"time"
	"unsafe"

	"github.com/samyfodil/jit/cfunc"
)

// The Objective-C runtime, hand-bound: goffi has no objc package, and each
// message below has a fixed signature the Go compiler can check.
type (
	// ID is an Objective-C object pointer, SEL a selector.
	ID  uintptr
	SEL uintptr

	// objcBool is BOOL: one byte, not a word. The runtime may return any
	// non-zero byte for YES; ok() is the one place that is decided.
	objcBool uint8
)

func (b objcBool) ok() bool { return b != 0 }

type mtlSize struct{ w, h, d uint64 }

// nsRange is NSRange: two NSUIntegers by value. The struct descriptor goes to
// goffi, which applies the ABI.
type nsRange struct{ loc, len uint64 }

// objc is one binding of the Objective-C runtime and Metal.framework: the
// message shapes, the device constructor and the hot selectors. A Ctx keeps
// the binding it was opened through, and every message on it, its buffers,
// kernels, queues and batches goes through that.
type objc struct {
	objcGetClass    func(*byte) ID
	selRegisterName func(*byte) SEL

	// One binding per message shape. objc_msgSend has no signature of its own
	// (the callee's applies), so a wrong shape is a wrong-register bug rather
	// than a type error.
	send0    func(ID, SEL) ID                 // -foo
	send1id  func(ID, SEL, ID) ID             // -foo:anObject
	send1ptr func(ID, SEL, unsafe.Pointer) ID // -foo:aCString

	// Scalar-returning shapes. The width of a return value belongs to the
	// callee: reading an NSUInteger through the BOOL binding truncates it to a
	// plausible 0, and reading a BOOL through the 64-bit binding relies on
	// upper bits AAPCS64 does not define.
	sendU64  func(ID, SEL) uint64   // -fooSize, NSUInteger
	sendBool func(ID, SEL) objcBool // -hasFoo, BOOL
	// -supportsCounterSampling: takes an NSUInteger and answers BOOL.
	sendBoolU64 func(ID, SEL, uint64) objcBool
	// -objectAtIndex: takes an NSUInteger and answers an object.
	sendIdxID func(ID, SEL, uint64) ID
	// -respondsToSelector: takes a SEL and answers BOOL.
	sendResponds func(ID, SEL, SEL) objcBool
	sendF64      func(ID, SEL) float64 // -GPUStartTime, CFTimeInterval

	createDevice func() ID
	// dispatchThreadgroups takes two MTLSize by value (24 bytes, where arm64
	// passes a pointer to a copy); a struct by value takes goffi's call, which
	// applies that rule.
	sendDispatch func(ID, SEL, mtlSize, mtlSize) cfunc.Void
	sendBuffer   func(ID, SEL, ID, uint64, uint64) cfunc.Void
	// setBuffers:offsets:withRange: binds the whole argument list in one
	// message instead of one per buffer.
	sendBuffers func(ID, SEL, *ID, *uint64, nsRange) cfunc.Void
	sendPtr     func(ID, SEL) unsafe.Pointer
	sendAlloc   func(ID, SEL, uint64, uint64) ID
	sendErr2    func(ID, SEL, ID, ID, *ID) ID
	sendErr1    func(ID, SEL, ID, *ID) ID
	// newBufferWithBytesNoCopy:length:options:deallocator: makes a buffer that
	// aliases host memory, so a page-in on unified memory moves nothing. The
	// deallocator block is NULL: the caller keeps ownership. See Ctx.Import.
	sendNoCopy func(ID, SEL, unsafe.Pointer, uint64, uint64, uintptr) ID
	// copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size: is a
	// blit encoder's buffer-to-buffer copy. See Ctx.Copy.
	sendCopy func(ID, SEL, ID, uint64, ID, uint64, uint64) cfunc.Void

	// Hot selectors are resolved once: sel() allocates and calls sel_registerName
	// on every use, and the encode path sends about nine messages per dispatch.
	selSetPSO      SEL
	selSetBuffers  SEL
	selSetBuffer   SEL
	selDispatchTG  SEL
	selEndEncoding SEL
	selCommit      SEL
	selWaitDone    SEL
	selStatus      SEL
	selError       SEL
	selCmdBuf      SEL
	selCmdBufUnret SEL
	// selBlitEnc and selCopyBuf are a blit's, looked up once: sel copies
	// its name into a C string each call, a heap object per copy.
	selBlitEnc, selCopyBuf           SEL
	selComputeEnc                    SEL
	selComputeEncType, selMemBarrier SEL
	selRetain                        SEL
	selRelease                       SEL
	selGPUStart                      SEL
	selGPUEnd                        SEL
	selResCommit                     SEL
	selResRequest                    SEL
	selResponds                      SEL
}

// load binds the runtime and the framework.
func load() (*objc, error) {
	lib, err := cfunc.Open("/System/Library/Frameworks/Metal.framework/Metal")
	if err != nil {
		return nil, fmt.Errorf("metal: %w", err)
	}
	rt := &objc{}
	rt.createDevice = cfunc.Fn0[ID](lib, "MTLCreateSystemDefaultDevice")

	objcLib, err := cfunc.Open("/usr/lib/libobjc.A.dylib", "libobjc.A.dylib")
	if err != nil {
		return nil, fmt.Errorf("metal: %w", err)
	}
	rt.objcGetClass = cfunc.Fn1[ID, *byte](objcLib, "objc_getClass")
	rt.selRegisterName = cfunc.Fn1[SEL, *byte](objcLib, "sel_registerName")
	rt.send0 = cfunc.Fn2[ID, ID, SEL](objcLib, "objc_msgSend")
	rt.send1id = cfunc.Fn3[ID, ID, SEL, ID](objcLib, "objc_msgSend")
	rt.send1ptr = cfunc.Fn3[ID, ID, SEL, unsafe.Pointer](objcLib, "objc_msgSend")
	rt.sendU64 = cfunc.Fn2[uint64, ID, SEL](objcLib, "objc_msgSend")
	// GPUStartTime is a CFTimeInterval (a C double), returned in d0 on arm64
	// rather than x0, so it needs its own binding.
	rt.sendF64 = cfunc.Fn2[float64, ID, SEL](objcLib, "objc_msgSend")
	rt.sendBool = cfunc.Fn2[objcBool, ID, SEL](objcLib, "objc_msgSend")
	rt.sendBoolU64 = cfunc.Fn3[objcBool, ID, SEL, uint64](objcLib, "objc_msgSend")
	rt.sendIdxID = cfunc.Fn3[ID, ID, SEL, uint64](objcLib, "objc_msgSend")
	rt.sendResponds = cfunc.Fn3[objcBool, ID, SEL, SEL](objcLib, "objc_msgSend")
	rt.sendDispatch = cfunc.Fn4[cfunc.Void, ID, SEL, mtlSize, mtlSize](objcLib, "objc_msgSend")
	rt.sendBuffer = cfunc.Fn5[cfunc.Void, ID, SEL, ID, uint64, uint64](objcLib, "objc_msgSend")
	rt.sendBuffers = cfunc.Fn5[cfunc.Void, ID, SEL, *ID, *uint64, nsRange](objcLib, "objc_msgSend")
	rt.sendPtr = cfunc.Fn2[unsafe.Pointer, ID, SEL](objcLib, "objc_msgSend")
	rt.sendAlloc = cfunc.Fn4[ID, ID, SEL, uint64, uint64](objcLib, "objc_msgSend")
	rt.sendErr2 = cfunc.Fn5[ID, ID, SEL, ID, ID, *ID](objcLib, "objc_msgSend")
	rt.sendErr1 = cfunc.Fn4[ID, ID, SEL, ID, *ID](objcLib, "objc_msgSend")
	rt.sendNoCopy = cfunc.Fn6[ID, ID, SEL, unsafe.Pointer, uint64, uint64, uintptr](objcLib, "objc_msgSend")
	rt.sendCopy = cfunc.Fn7[cfunc.Void, ID, SEL, ID, uint64, ID, uint64, uint64](objcLib, "objc_msgSend")
	rt.selSetPSO = rt.sel("setComputePipelineState:")
	rt.selSetBuffers = rt.sel("setBuffers:offsets:withRange:")
	rt.selSetBuffer = rt.sel("setBuffer:offset:atIndex:")
	rt.selDispatchTG = rt.sel("dispatchThreadgroups:threadsPerThreadgroup:")
	rt.selEndEncoding = rt.sel("endEncoding")
	rt.selCommit = rt.sel("commit")
	rt.selGPUStart, rt.selGPUEnd = rt.sel("GPUStartTime"), rt.sel("GPUEndTime")
	rt.selResCommit, rt.selResRequest = rt.sel("commit"), rt.sel("requestResidency")
	rt.selResponds = rt.sel("respondsToSelector:")
	rt.selWaitDone = rt.sel("waitUntilCompleted")
	rt.selStatus = rt.sel("status")
	rt.selError = rt.sel("error")
	rt.selCmdBuf = rt.sel("commandBuffer")
	rt.selCmdBufUnret = rt.sel("commandBufferWithUnretainedReferences")
	rt.selBlitEnc = rt.sel("blitCommandEncoder")
	rt.selCopyBuf = rt.sel("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:")
	rt.selComputeEnc = rt.sel("computeCommandEncoder")
	rt.selComputeEncType = rt.sel("computeCommandEncoderWithDispatchType:")
	rt.selMemBarrier = rt.sel("memoryBarrierWithScope:")
	rt.selRetain = rt.sel("retain")
	rt.selRelease = rt.sel("release")
	return rt, nil
}

func (rt *objc) sel(s string) SEL {
	b := append([]byte(s), 0)
	return rt.selRegisterName(&b[0])
}

func (rt *objc) class(s string) ID {
	b := append([]byte(s), 0)
	return rt.objcGetClass(&b[0])
}

// nsstr wraps a Go string as an NSString. The byte slice is returned so the
// caller can keep it alive across the call that consumes it.
func (rt *objc) nsstr(s string) ID {
	b := append([]byte(s), 0)
	id := rt.send1ptr(rt.class("NSString"), rt.sel("stringWithUTF8String:"), unsafe.Pointer(&b[0]))
	runtime.KeepAlive(b)
	return id
}

func (rt *objc) gostr(id ID) string {
	if id == 0 {
		return ""
	}
	p := rt.sendPtr(id, rt.sel("UTF8String"))
	if p == nil {
		return ""
	}
	var out []byte
	for i := 0; ; i++ {
		c := *(*byte)(unsafe.Add(p, i))
		if c == 0 {
			return string(out)
		}
		out = append(out, c)
	}
}

func (rt *objc) nserr(e ID, what string) error {
	if e == 0 {
		return fmt.Errorf("metal: %s failed with no NSError", what)
	}
	return fmt.Errorf("metal: %s failed: %s", what,
		rt.gostr(rt.send0(e, rt.sel("localizedDescription"))))
}

// Ctx is an open device and its command queue.
type Ctx struct {
	// rt is the binding every message on this context goes through, and stats
	// the instruments it counts into (Opts.Stats).
	rt    *objc
	stats *Stats
	// cores is the GPU's core count as the IORegistry states it; see GPUCores.
	// path is its IORegistry path, and build the system's; see Identity.
	cores int
	path  string
	build string
	dev   ID
	name  string
	// unretained selects -commandBufferWithUnretainedReferences; see
	// Unretained.
	unretained bool
	// resSet is an MTLResidencySet attached to every queue, or 0. See Residency.
	resSet   ID
	resDirty bool
	// sub is the context's own command queue, for calls made on it directly;
	// queues (NewQueue) are others, each with its own pending list, so a
	// session waits for its own work alone. qs is every queue not closed.
	sub
	qmu sync.RWMutex
	qs  map[*Queue]bool

	// unified is -hasUnifiedMemory, read once: it is a property of the
	// hardware and cannot change under an open device. simdMatrix is
	// SimdgroupMatrix's answer and appleFam AppleFamily's, read once the
	// same way.
	unified    bool
	simdMatrix bool
	appleFam   bool
	// opts is the MTLCompileOptions every library compiles under; see
	// strictMath.
	opts ID
	// spin is how long await polls before it blocks; Opts.Spin.
	spin time.Duration
	// concurrent is Opts.Concurrent.
	concurrent bool
}

func Open() (*Ctx, error) { return OpenWith(Opts{}) }

// OpenWith opens the system default device with this context's choices.
func OpenWith(o Opts) (*Ctx, error) {
	rt, err := load()
	if err != nil {
		return nil, err
	}
	d := rt.createDevice()
	if d == 0 {
		return nil, fmt.Errorf("metal: MTLCreateSystemDefaultDevice returned nil")
	}
	q := rt.send0(d, rt.sel("newCommandQueue"))
	if q == 0 {
		return nil, fmt.Errorf("metal: newCommandQueue returned nil")
	}
	fam := rt.sel("supportsFamily:")
	c := &Ctx{
		rt:         rt,
		stats:      o.stats(),
		cores:      readGPUCores(),
		path:       registryPath(rt.sendU64(d, rt.sel("registryID"))),
		build:      osBuild(),
		dev:        d,
		name:       rt.gostr(rt.send0(d, rt.sel("name"))),
		unified:    rt.sendBool(d, rt.sel("hasUnifiedMemory")).ok(),
		simdMatrix: rt.sendBoolU64(d, fam, mtlGPUFamilyApple7).ok() || rt.sendBoolU64(d, fam, mtlGPUFamilyMac2).ok(),
		appleFam:   rt.sendBoolU64(d, fam, mtlGPUFamilyApple1).ok(),
		opts:       rt.strictMath(o.FastMath),
		spin:       o.spin(),
		concurrent: o.Concurrent,
		unretained: o.Unretained,
	}
	c.sub = sub{c: c, queue: q}
	if o.Residency {
		if err := c.Residency(); err != nil {
			c.Close()
			return nil, err
		}
	}
	return c, nil
}

// strictMath is the compile options every library is built with: fast math
// off, where Metal's own default is on, unless the context asked for it. PTX and SPIR-V lower the IR with IEEE
// rounding; fast math may contract, reassociate and assume finite values, so
// the same IR would give a different number per kernel, and masked softmaxes
// depend on -inf handling. An explicit fma() is still one instruction.
func (rt *objc) strictMath(fast bool) ID {
	if fast {
		return 0 // nil options: Metal's defaults, fast math on
	}
	o := rt.send0(rt.send0(rt.class("MTLCompileOptions"), rt.sel("alloc")), rt.sel("init"))
	if o == 0 {
		return 0
	}
	rt.send1id(o, rt.sel("setFastMathEnabled:"), 0)
	return o
}

func (c *Ctx) Name() string { return c.name }

// Identity is the device's path in the IORegistry's IOService plane, "" where
// it cannot be read. -registryID is the device's IORegistry entry ID, which
// IOKitLib.h states "is valid only until the machine reboots"; the path is
// the entry's attachment in the plane, each component a registry entry's
// name and its location (a device-tree unit address, a PCI slot), so it
// names the same hardware at every boot and two devices never share it.
func (c *Ctx) Identity() string { return c.path }

// Driver is the system's build (kern.osversion): Metal's driver and its
// shader compiler ship with the system, so a build names both.
func (c *Ctx) Driver() string { return c.build }

// Mem reports device memory in bytes, satisfying the same optional interface
// cuda.Device and vulkan.Ctx do.
//
// Neither number describes VRAM, because there is none. total is
// -recommendedMaxWorkingSetSize, the working set the driver asks a process to
// stay under inside the machine's one pool. free is that minus
// -currentAllocatedSize for this device object only; other processes' Metal
// allocations are invisible, so free is an upper bound.
func (c *Ctx) Mem() (free, total uint64, err error) {
	if c.dev == 0 {
		return 0, 0, fmt.Errorf("metal: device is closed")
	}
	total = c.rt.sendU64(c.dev, c.rt.sel("recommendedMaxWorkingSetSize"))
	if total == 0 {
		return 0, 0, fmt.Errorf("metal: %s reports recommendedMaxWorkingSetSize 0", c.name)
	}
	if used := c.rt.sendU64(c.dev, c.rt.sel("currentAllocatedSize")); used < total {
		free = total - used
	}
	return free, total, nil
}

// UnifiedMemory reports that the bytes Mem describes are host RAM. It is asked
// rather than assumed because an Intel Mac with a discrete card answers false.
// A caller must treat the device budget as a slice of the host budget, not add
// the two.
func (c *Ctx) UnifiedMemory() bool { return c.unified }

// The MTLGPUFamily values whose devices run simdgroup_matrix, as Apple's
// Metal feature set tables list them ("SIMD-scoped matrix multiply"): Apple7
// and later answer to Apple7, Mac2 is every Mac GPU family that has it.
// Apple1 is the family every Apple Silicon GPU answers to, a later one
// answering to each below it, and no Intel or AMD Mac GPU answering to any:
// it is the one question that asks what the architecture IS.
const (
	mtlGPUFamilyApple1 = 1001
	mtlGPUFamilyApple7 = 1007
	mtlGPUFamilyMac2   = 2002
)

// SimdgroupMatrix reports whether the device's GPU family runs
// simdgroup_matrix (-supportsFamily:), the 8x8 matrix msl lowers a
// collective tile to.
func (c *Ctx) SimdgroupMatrix() bool { return c.simdMatrix }

// AppleFamily reports whether the device answers to MTLGPUFamilyApple1, which
// is what makes it an Apple Silicon GPU and so what archs.json describes as
// "apple". It is asked instead of -hasUnifiedMemory because that property
// answers a question about MEMORY: a paravirtual Apple GPU -- the one a
// virtualised macOS gets, and the one the hosted macOS runners carry --
// states its cores and answers false to it, which left the architecture
// unnamed and every split sized against the composer's default.
func (c *Ctx) AppleFamily() bool { return c.appleFam }

// MaxThreadgroupMemory is -maxThreadgroupMemoryLength: the bytes of
// threadgroup memory one threadgroup may declare.
func (c *Ctx) MaxThreadgroupMemory() int {
	if c.dev == 0 {
		return 0
	}
	return int(c.rt.sendU64(c.dev, c.rt.sel("maxThreadgroupMemoryLength")))
}

// MaxBuffer is -maxBufferLength: the largest buffer this device will create.
func (c *Ctx) MaxBuffer() uint64 {
	if c.dev == 0 {
		return 0
	}
	return c.rt.sendU64(c.dev, c.rt.sel("maxBufferLength"))
}

func (c *Ctx) Close() {
	c.Wait()
	c.qmu.Lock()
	for q := range c.qs {
		q.release()
	}
	c.qs = nil
	c.qmu.Unlock()
	if c.queue != 0 {
		c.rt.send0(c.queue, c.rt.sel("release"))
		c.queue = 0
	}
	if c.dev != 0 {
		c.rt.send0(c.dev, c.rt.sel("release"))
		c.dev = 0
	}
}

// Buf is a shared-storage buffer. On Apple Silicon that is unified memory, so
// Bytes() is the same memory the GPU reads -- no upload, no flush.
type Buf struct {
	c    *Ctx
	id   ID
	host []byte
	// imported says host is the caller's memory, wrapped by Import rather
	// than allocated by Metal. -release never owned those pages.
	imported bool
	// off is where a view (View) starts in its buffer, in bytes; view says
	// the buffer is another's, which Free leaves.
	off  int
	view bool
}

// View is n bytes of b from byte off: the same buffer, bound at off
// (setBuffer:offset:atIndex:). b owns it; the view's Free leaves it.
func (b *Buf) View(off, n int) (*Buf, error) {
	if off < 0 || n <= 0 || off+n > len(b.host) || off%4 != 0 {
		return nil, fmt.Errorf("metal: a view of %d bytes from %d of a buffer of %d", n, off, len(b.host))
	}
	v := *b
	v.off, v.host, v.view = b.off+off, b.host[off:off+n], true
	return &v, nil
}

// Imported reports that this buffer ALIASES host memory the caller owns.
func (b *Buf) Imported() bool { return b != nil && b.imported }

// ImportAlign is the alignment a host pointer and its length must have for
// Import to take them: the host page size, which is 16384 on Apple Silicon.
// newBufferWithBytesNoCopy: returns nil without an error object otherwise.
func (c *Ctx) ImportAlign() int { return os.Getpagesize() }

// Import wraps n bytes of HOST memory at p as a buffer that ALIASES them.
//
// The caller owns the memory and must outlive the buffer: the deallocator is
// NULL, and kernels.Arena's Release unmaps, so an imported buffer must be
// freed before its arena entry is released.
func (c *Ctx) Import(p unsafe.Pointer, n int) (*Buf, error) {
	const storageModeShared = 0
	a := uintptr(c.ImportAlign())
	if p == nil || n <= 0 || uintptr(p)%a != 0 || uintptr(n)%a != 0 {
		return nil, fmt.Errorf("metal: newBufferWithBytesNoCopy wants %d-byte alignment; "+
			"got pointer %p and length %d", a, p, n)
	}
	id := c.rt.sendNoCopy(c.dev, c.rt.sel("newBufferWithBytesNoCopy:length:options:deallocator:"),
		p, uint64(n), storageModeShared, 0)
	if id == 0 {
		return nil, fmt.Errorf("metal: newBufferWithBytesNoCopy(%p, %d) returned nil", p, n)
	}
	// The contents pointer must equal p: that equality is the no-copy claim.
	if q := c.rt.sendPtr(id, c.rt.sel("contents")); q != p {
		c.rt.send0(id, c.rt.sel("release"))
		return nil, fmt.Errorf("metal: newBufferWithBytesNoCopy(%p) has contents %p: that is a COPY", p, q)
	}
	// Imported buffers hold the weights, so they must join the residency set.
	c.addResident(id)
	return &Buf{c: c, id: id, host: unsafe.Slice((*byte)(p), n), imported: true}, nil
}

func (c *Ctx) Alloc(n int) (*Buf, error) {
	const storageModeShared = 0
	id := c.rt.sendAlloc(c.dev, c.rt.sel("newBufferWithLength:options:"), uint64(n), storageModeShared)
	if id == 0 {
		return nil, fmt.Errorf("metal: newBufferWithLength(%d) returned nil", n)
	}
	p := c.rt.sendPtr(id, c.rt.sel("contents"))
	if p == nil {
		c.rt.send0(id, c.rt.sel("release"))
		return nil, fmt.Errorf("metal: buffer has no contents pointer")
	}
	c.addResident(id)
	return &Buf{c: c, id: id, host: unsafe.Slice((*byte)(p), n)}, nil
}

func (b *Buf) Bytes() []byte { return b.host }

func (b *Buf) Free() {
	if b.view {
		return
	}
	// The GPU may still reference the buffer through asynchronously committed
	// work, and an imported buffer's pages were never retained by Metal.
	if b.c != nil {
		b.c.Wait()
	}
	if b.id != 0 {
		b.c.rt.send0(b.id, b.c.rt.sel("release"))
		b.id = 0
	}
}

// Kernel is a compiled compute pipeline state.
type Kernel struct {
	c    *Ctx
	lib  ID
	fn   ID
	pso  ID
	name string
	// writes is a bit per buffer argument the kernel stores into; see
	// SetWrites. All set until told otherwise.
	writes uint64
}

// SetWrites records which buffer arguments the kernel writes (bit i for
// argument i), which a concurrent encoder orders dispatches by. A kernel never
// told is taken to write every argument.
func (k *Kernel) SetWrites(m uint64) { k.writes = m }

// Compile builds a pipeline state from MSL source. Metal compiles at runtime,
// the way the CUDA driver JITs PTX.
func (c *Ctx) Compile(src, entry string) (*Kernel, error) {
	nsSrc := c.rt.nsstr(src)
	var e ID
	lib := c.rt.sendErr2(c.dev, c.rt.sel("newLibraryWithSource:options:error:"), nsSrc, c.opts, &e)
	if lib == 0 {
		return nil, c.rt.nserr(e, "newLibraryWithSource")
	}
	nsName := c.rt.nsstr(entry)
	fn := c.rt.send1id(lib, c.rt.sel("newFunctionWithName:"), nsName)
	if fn == 0 {
		c.rt.send0(lib, c.rt.sel("release"))
		return nil, fmt.Errorf("metal: no function %q in the compiled library", entry)
	}
	pso := c.rt.sendErr1(c.dev, c.rt.sel("newComputePipelineStateWithFunction:error:"), fn, &e)
	if pso == 0 {
		c.rt.send0(fn, c.rt.sel("release"))
		c.rt.send0(lib, c.rt.sel("release"))
		return nil, c.rt.nserr(e, "newComputePipelineStateWithFunction")
	}
	return &Kernel{c: c, lib: lib, fn: fn, pso: pso, name: entry}, nil
}

// Batch is one command buffer holding several dispatches. Building and
// committing a command buffer is what costs on Metal, so a token's launches
// are encoded into one and committed once.
type Batch struct {
	q   *sub
	cb  ID
	enc ID
	// Scratch for setBuffers:offsets:withRange:, sized past the widest kernel
	// (the fused q/k/v matvec binds seventeen) so no dispatch allocates.
	ids  [32]ID
	offs [32]uint64
	// rd and wr are the buffers the dispatches since the last barrier read
	// and wrote, in a concurrent encoder (Encode).
	rd, wr   [64]ID
	nrd, nwr int
	conc     bool
}

// Unretained selects -commandBufferWithUnretainedReferences for every batch
// this Ctx opens afterwards. Default off. It removes the command buffer's
// retain/release of every resource, which is safe only while the buffers
// outlive the submission: true of the packed arena on a fully resident model,
// not across a page-in. It is an instrument; it made no measurable
// difference to device time.
func (c *Ctx) Unretained(on bool) { c.unretained = on }

// Residency creates an MTLResidencySet, attaches it to this Ctx's command
// queue, and adds every buffer allocated afterwards to it. Default off.
//
// The set goes on the queue, not the command buffer, so the association is
// paid once rather than per token. It is an instrument (measured neutral).
//
// macOS 15+. On an older host this returns an error rather than sending to
// nil, so a set that failed to attach cannot read as a null result.
func (c *Ctx) Residency() error {
	if c.resSet != 0 {
		return nil
	}
	d := c.rt.class("MTLResidencySetDescriptor")
	if d == 0 {
		return fmt.Errorf("metal: MTLResidencySetDescriptor is not available (macOS 15+)")
	}
	desc := c.rt.send0(c.rt.send0(d, c.rt.sel("alloc")), c.rt.sel("init"))
	if desc == 0 {
		return fmt.Errorf("metal: MTLResidencySetDescriptor alloc/init returned nil")
	}
	defer c.rt.send0(desc, c.rt.selRelease)
	var nserrID ID
	set := c.rt.sendErr1(c.dev, c.rt.sel("newResidencySetWithDescriptor:error:"), desc, &nserrID)
	if set == 0 {
		if nserrID != 0 {
			return c.rt.nserr(nserrID, "newResidencySetWithDescriptor")
		}
		return fmt.Errorf("metal: newResidencySetWithDescriptor returned nil")
	}
	// A queue that does not answer addResidencySet: would leave the set
	// attached to nothing while every buffer is added to it.
	if c.rt.sendResponds(c.queue, c.rt.selResponds, c.rt.sel("addResidencySet:")) == 0 {
		c.rt.send0(set, c.rt.selRelease)
		return fmt.Errorf("metal: this command queue does not respond to " +
			"addResidencySet: -- the set would attach to nothing")
	}
	c.rt.send1id(c.queue, c.rt.sel("addResidencySet:"), set)
	c.qmu.RLock()
	for q := range c.qs {
		c.rt.send1id(q.s.queue, c.rt.sel("addResidencySet:"), set)
	}
	c.qmu.RUnlock()
	c.resSet = set
	c.resDirty = true
	return nil
}

// addResident puts one buffer in the set, if there is one. The set is
// committed lazily in NewBatch; committing per allocation would be quadratic.
func (c *Ctx) addResident(id ID) {
	if c.resSet == 0 || id == 0 {
		return
	}
	c.rt.send1id(c.resSet, c.rt.sel("addAllocation:"), id)
	c.resDirty = true
}

// NewBatch opens a command buffer and its compute encoder on the context's
// own queue.
func (c *Ctx) NewBatch() *Batch { return c.sub.newBatch() }

// newBatch opens a command buffer and its compute encoder on q's queue.
func (q *sub) newBatch() *Batch {
	c := q.c
	t0 := time.Now()
	defer func() { q.c.stats.statNewNs.Add(uint64(time.Since(t0))) }()
	if c.resSet != 0 && c.resDirty {
		// commit publishes the additions; requestResidency asks the OS to
		// make them resident and keep them so.
		q.c.rt.send0(c.resSet, q.c.rt.selResCommit)
		q.c.rt.send0(c.resSet, q.c.rt.selResRequest)
		c.resDirty = false
	}
	mk := q.c.rt.selCmdBuf
	if c.unretained {
		mk = q.c.rt.selCmdBufUnret
	}
	cb := q.c.rt.send0(q.queue, mk)
	q.mu.Lock()
	var b *Batch
	if n := len(q.freeBatch); n > 0 {
		b, q.freeBatch = q.freeBatch[n-1], q.freeBatch[:n-1]
	}
	q.mu.Unlock()
	if b == nil {
		b = &Batch{q: q}
	}
	b.cb, b.enc = cb, 0
	b.nrd, b.nwr, b.conc = 0, 0, c.concurrent
	if cb != 0 {
		if b.conc {
			b.enc = q.c.rt.sendIdxID(cb, q.c.rt.selComputeEncType, mtlDispatchConcurrent)
		} else {
			b.enc = q.c.rt.send0(cb, q.c.rt.selComputeEnc)
		}
	}
	return b
}

// Encode adds one dispatch to the batch.
func (b *Batch) Encode(k *Kernel, groups, width int, bufs ...*Buf) error {
	if b.cb == 0 || b.enc == 0 {
		return fmt.Errorf("metal: could not open a command buffer")
	}
	if err := launchable(groups); err != nil {
		return err
	}
	t0 := time.Now()
	b.q.c.stats.statLaunch.Add(1)
	if b.conc {
		b.order(k, bufs)
	}
	b.q.c.rt.send1id(b.enc, b.q.c.rt.selSetPSO, k.pso)
	// One message for the whole argument list, from fixed arrays so no
	// dispatch allocates. A kernel with more buffers than len(b.ids) uses the
	// per-buffer setter rather than binding a prefix.
	if len(bufs) <= len(b.ids) {
		for i, buf := range bufs {
			b.ids[i], b.offs[i] = buf.id, uint64(buf.off)
		}
		b.q.c.rt.sendBuffers(b.enc, b.q.c.rt.selSetBuffers, &b.ids[0], &b.offs[0],
			nsRange{0, uint64(len(bufs))})
	} else {
		for i, buf := range bufs {
			b.q.c.rt.sendBuffer(b.enc, b.q.c.rt.selSetBuffer, buf.id, uint64(buf.off), uint64(i))
		}
	}
	b.q.c.rt.sendDispatch(b.enc, b.q.c.rt.selDispatchTG,
		mtlSize{uint64(groups), 1, 1}, mtlSize{uint64(width), 1, 1})
	b.q.c.stats.statEncodeNs.Add(uint64(time.Since(t0)))
	if b.q.c.stats.kernTiming.Load() {
		b.timedSplit(k.name)
	}
	return nil
}

// timedSplit commits the batch's command buffer with the one dispatch just
// encoded, remembers it under the kernel's name, and opens the next.
func (b *Batch) timedSplit(name string) {
	cb := b.cb
	b.q.c.rt.send0(b.enc, b.q.c.rt.selEndEncoding)
	b.q.c.rt.send0(cb, b.q.c.rt.selCommit)
	b.q.hold(cb)
	b.q.c.stats.timedCBs.Lock()
	if b.q.c.stats.timedCBs.name == nil {
		b.q.c.stats.timedCBs.name = map[uintptr]string{}
	}
	b.q.c.stats.timedCBs.name[uintptr(cb)] = name
	b.q.c.stats.timedCBs.Unlock()
	nb := b.q.newBatch()
	b.cb, b.enc, b.nrd, b.nwr = nb.cb, nb.enc, 0, 0
	nb.cb, nb.enc = 0, 0
	b.q.mu.Lock()
	b.q.freeBatch = append(b.q.freeBatch, nb)
	b.q.mu.Unlock()
}

// MTLDispatchTypeConcurrent and MTLBarrierScopeBuffers.
const (
	mtlDispatchConcurrent = 1
	mtlBarrierBuffers     = 1
)

// order puts a buffer barrier before a dispatch that depends on one encoded
// since the last barrier: it reads or writes a buffer one of them wrote, or
// writes one they read. Everything else runs beside what came before it,
// which is what fills the device with a block's small, independent kernels
// (k and v, gate and up) that a serial encoder ran one after another.
func (b *Batch) order(k *Kernel, bufs []*Buf) {
	has := func(set []ID, id ID) bool {
		for _, x := range set {
			if x == id {
				return true
			}
		}
		return false
	}
	hazard := b.nrd+len(bufs) > len(b.rd) || b.nwr+len(bufs) > len(b.wr)
	for i, buf := range bufs {
		if hazard {
			break
		}
		w := i >= 64 || k.writes&(1<<uint(i)) != 0
		hazard = has(b.wr[:b.nwr], buf.id) || w && has(b.rd[:b.nrd], buf.id)
	}
	if hazard {
		b.q.c.rt.sendIdxID(b.enc, b.q.c.rt.selMemBarrier, mtlBarrierBuffers)
		b.q.c.stats.statBarrier.Add(1)
		b.nrd, b.nwr = 0, 0
	}
	for i, buf := range bufs {
		if i >= 64 || k.writes&(1<<uint(i)) != 0 {
			b.wr[b.nwr] = buf.id
			b.nwr++
		} else {
			b.rd[b.nrd] = buf.id
			b.nrd++
		}
	}
}

// Commit ends encoding and submits. It does not wait: blocking here made every
// batch a full GPU round trip with the CPU idle. The wait is in Ctx.Wait, which
// every host read goes through; correctness rests on Metal's in-order queue.
func (b *Batch) Commit() error {
	if b.cb == 0 {
		return nil
	}
	t0 := time.Now()
	if w := b.q.c.stats.lastWaitDone.Load(); w != 0 {
		// The host's share of the device's idle gap since the previous
		// Wait returned. Gaps over 5 ms are between runs, not tokens.
		if g := t0.UnixNano() - w; g < 5e6 {
			b.q.c.stats.statHostGapNs.Add(uint64(g))
			b.q.c.stats.statHostGapN.Add(1)
		}
		b.q.c.stats.lastWaitDone.Store(0)
	}
	b.q.c.stats.lastCommit.Store(t0.UnixNano())
	b.q.c.rt.send0(b.enc, b.q.c.rt.selEndEncoding)
	b.q.c.rt.send0(b.cb, b.q.c.rt.selCommit)
	b.q.hold(b.cb)
	b.q.c.stats.statCommitNs.Add(uint64(time.Since(t0)))
	b.cb, b.enc = 0, 0
	// A committed batch goes back to NewBatch's free list: the caller is done
	// with it (Commit is a batch's last call), and a Batch per session was a
	// heap object per decode token.
	b.q.mu.Lock()
	b.q.freeBatch = append(b.q.freeBatch, b)
	b.q.mu.Unlock()
	return nil
}

// hold takes ownership of a committed command buffer until the next wait.
func (q *sub) hold(cb ID) {
	q.c.rt.send0(cb, q.c.rt.selRetain)
	q.mu.Lock()
	q.pending = append(q.pending, cb)
	q.c.stats.statCommit.Add(1)
	q.mu.Unlock()
}

// Wait blocks until every committed command buffer has completed, every
// queue's included, and reports the first error any of them recorded.
//
// It is cheap when nothing is outstanding: it is on every host read's path.
func (c *Ctx) Wait() error {
	err := c.sub.wait()
	// Read-held across the waits, not copied out: Wait is on every write's
	// and read's path outside a session, and a snapshot was an allocation per
	// call. Close and NewQueue wait for it.
	c.qmu.RLock()
	for q := range c.qs {
		q.s.settled()
	}
	c.qmu.RUnlock()
	return err
}

// settled returns once everything committed to q's queue so far has
// completed, without taking the pending list: the session using the queue
// waits on it for its own errors and timings, and a wait that took the list
// from under it would return before its work was done.
func (q *sub) settled() {
	q.mu.Lock()
	var last ID
	if n := len(q.pending); n > 0 {
		last = q.pending[n-1]
		q.c.rt.send0(last, q.c.rt.selRetain)
	}
	q.mu.Unlock()
	if last != 0 {
		q.c.await(last)
		q.c.rt.send0(last, q.c.rt.selRelease)
	}
}

// wait blocks until every buffer committed to q's queue has completed.
func (q *sub) wait() error {
	c := q.c
	q.mu.Lock()
	cbs := q.pending
	q.c.stats.statWait.Add(1)
	if len(cbs) == 0 {
		q.mu.Unlock()
		return nil
	}
	q.c.stats.statBlock.Add(1)
	// The other list takes the commits that arrive meanwhile, and this one
	// becomes the spare once it is read: two lists that swap, where a fresh
	// one per Wait was a heap object per decode token.
	q.pending, q.spare = q.spare[:0], nil
	q.mu.Unlock()
	// In order on one queue: the last to complete is the last committed.
	tw := time.Now()
	c.await(cbs[len(cbs)-1])
	done := time.Now()
	q.c.stats.statWaitNs.Add(uint64(done.Sub(tw)))
	q.c.stats.lastWaitDone.Store(done.UnixNano())
	commitAt := q.c.stats.lastCommit.Load()
	var err error
	for _, cb := range cbs {
		if e := q.c.rt.send0(cb, q.c.rt.selError); e != 0 && err == nil {
			err = q.c.rt.nserr(e, "command buffer")
		}
		// GPUStartTime/GPUEndTime bracket execution on the device, so
		// token wall time minus this is measured rather than fitted. Valid
		// only after completion.
		if t0, t1 := q.c.rt.sendF64(cb, q.c.rt.selGPUStart), q.c.rt.sendF64(cb, q.c.rt.selGPUEnd); t1 > t0 {
			if q.c.stats.kernTiming.Load() {
				q.c.stats.timedDone(uintptr(cb), t0, t1)
			}
			d := uint64((t1 - t0) * 1e9)
			q.c.stats.statGPUNs.Add(d)
			q.c.stats.statGPUN.Add(1)
			// Device idle between the previous command buffer's end and
			// this one's start, on the device clock.
			if prev := q.prevEnd; prev > 0 && t0 > prev && t0-prev < 1 {
				q.c.stats.statGPUGapNs.Add(uint64((t0 - prev) * 1e9))
				q.c.stats.statGPUGapN.Add(1)
			}
			q.prevEnd = t1
			// Commit-to-Wait-return host time less device busy time: the
			// launch and wake-up latency of a round trip.
			if commitAt != 0 && len(cbs) == 1 {
				if lat := done.UnixNano() - commitAt - int64(d); lat > 0 && lat < 5e6 {
					q.c.stats.statLatNs.Add(uint64(lat))
					q.c.stats.statLatN.Add(1)
				}
			}
			// The last buffer separately: under PerLayerSubmit it holds
			// only the head sequence, so this times it in situ.
			q.c.stats.statGPULast.Store(d)
		}
		q.c.rt.send0(cb, q.c.rt.selRelease)
	}
	q.mu.Lock()
	if q.spare == nil {
		// Commits go on in the longer list: two each grown on the tokens it
		// took grew one again on a warm token committing as many as any
		// before it.
		if cap(cbs) > cap(q.pending) {
			cbs, q.pending = q.pending, append(cbs[:0], q.pending...)
		}
		q.spare = cbs[:0]
	}
	q.mu.Unlock()
	return err
}

// await returns once cb has completed.
//
// It polls status before blocking in waitUntilCompleted, whose semaphore wake
// adds latency to every decode token, on the critical path. Polling sees
// Completed (4) or Error (5) within a few
// hundred nanoseconds; the budget bounds the spin for long buffers.
func (c *Ctx) await(cb ID) {
	if budget := c.spin; budget > 0 {
		t0 := time.Now()
		for i := 0; ; i++ {
			if st := c.rt.send0(cb, c.rt.selStatus); st >= 4 {
				return
			}
			// Read the clock once per 64 polls.
			if i&63 == 63 && time.Since(t0) > budget {
				break
			}
		}
	}
	c.rt.send0(cb, c.rt.selWaitDone)
}

// Launch dispatches groups threadgroups of width threads each and blocks.
func (k *Kernel) Launch(groups, width int, bufs ...*Buf) error {
	if err := launchable(groups); err != nil {
		return err
	}
	t0 := time.Now()
	k.c.stats.statSolo.Add(1)
	defer func() { k.c.stats.statSoloNs.Add(uint64(time.Since(t0))) }()
	cb := k.c.rt.send0(k.c.queue, k.c.rt.sel("commandBuffer"))
	if cb == 0 {
		return fmt.Errorf("metal: commandBuffer returned nil")
	}
	enc := k.c.rt.send0(cb, k.c.rt.sel("computeCommandEncoder"))
	if enc == 0 {
		return fmt.Errorf("metal: computeCommandEncoder returned nil")
	}
	k.c.rt.send1id(enc, k.c.rt.sel("setComputePipelineState:"), k.pso)
	for i, b := range bufs {
		k.c.rt.sendBuffer(enc, k.c.rt.sel("setBuffer:offset:atIndex:"), b.id, uint64(b.off), uint64(i))
	}
	k.c.rt.sendDispatch(enc, k.c.rt.sel("dispatchThreadgroups:threadsPerThreadgroup:"),
		mtlSize{uint64(groups), 1, 1}, mtlSize{uint64(width), 1, 1})
	k.c.rt.send0(enc, k.c.rt.sel("endEncoding"))
	k.c.rt.send0(cb, k.c.rt.sel("commit"))
	k.c.rt.send0(cb, k.c.rt.sel("waitUntilCompleted"))
	if e := k.c.rt.send0(cb, k.c.rt.sel("error")); e != 0 {
		return k.c.rt.nserr(e, "command buffer")
	}
	return nil
}

// Copy copies n bytes from src at srcOff to dst at dstOff with a blit
// encoder, in a command buffer of its own on the queue every session commits
// to, so it runs after everything committed before it, and blocks until it is
// done. Offsets and size are the caller's to have checked: macOS wants whole
// 4-byte words, and a blit within one buffer must not overlap itself.
func (c *Ctx) Copy(dst *Buf, dstOff int, src *Buf, srcOff, n int) error {
	if dst.c != c || src.c != c {
		return fmt.Errorf("metal: a copy between buffers of another device")
	}
	// The context's queue orders the blit after its own work; a session
	// queue's runs apart, so it is waited for first.
	if err := c.Wait(); err != nil {
		return err
	}
	cb := c.rt.send0(c.queue, c.rt.selCmdBuf)
	if cb == 0 {
		return fmt.Errorf("metal: commandBuffer returned nil")
	}
	enc := c.rt.send0(cb, c.rt.selBlitEnc)
	if enc == 0 {
		return fmt.Errorf("metal: blitCommandEncoder returned nil")
	}
	c.rt.sendCopy(enc, c.rt.selCopyBuf,
		src.id, uint64(src.off+srcOff), dst.id, uint64(dst.off+dstOff), uint64(n))
	c.rt.send0(enc, c.rt.selEndEncoding)
	c.rt.send0(cb, c.rt.selCommit)
	c.rt.send0(cb, c.rt.selWaitDone)
	if e := c.rt.send0(cb, c.rt.selError); e != 0 {
		return c.rt.nserr(e, "blit command buffer")
	}
	return nil
}

// CopyList is Copy for every op of ops, as one blit encoder in one command
// buffer and one wait: a list of small copies (a restore point's snapshot of
// every recurrent block) pays the commit and the wait once.
func (c *Ctx) CopyList(ops []CopyOp) error {
	for _, o := range ops {
		if o.Dst.c != c || o.Src.c != c {
			return fmt.Errorf("metal: a copy between buffers of another device")
		}
	}
	if len(ops) == 0 {
		return nil
	}
	if err := c.Wait(); err != nil {
		return err
	}
	cb := c.rt.send0(c.queue, c.rt.selCmdBuf)
	if cb == 0 {
		return fmt.Errorf("metal: commandBuffer returned nil")
	}
	enc := c.rt.send0(cb, c.rt.selBlitEnc)
	if enc == 0 {
		return fmt.Errorf("metal: blitCommandEncoder returned nil")
	}
	for _, o := range ops {
		if o.N == 0 {
			continue
		}
		c.rt.sendCopy(enc, c.rt.selCopyBuf,
			o.Src.id, uint64(o.Src.off+o.SrcOff), o.Dst.id, uint64(o.Dst.off+o.DstOff), uint64(o.N))
	}
	c.rt.send0(enc, c.rt.selEndEncoding)
	c.rt.send0(cb, c.rt.selCommit)
	c.rt.send0(cb, c.rt.selWaitDone)
	if e := c.rt.send0(cb, c.rt.selError); e != 0 {
		return c.rt.nserr(e, "blit command buffer")
	}
	return nil
}

// Limits is what this compiled pipeline can be dispatched with: its largest
// threadgroup, which falls below the device's with register pressure, and its
// SIMD width. Metal does not refuse a dispatch past either; the kernel
// silently does not run.
func (k *Kernel) Limits() (maxThreads, simdWidth int) {
	return int(k.c.rt.sendU64(k.pso, k.c.rt.sel("maxTotalThreadsPerThreadgroup"))),
		int(k.c.rt.sendU64(k.pso, k.c.rt.sel("threadExecutionWidth")))
}

func (k *Kernel) Close() {
	for _, id := range []*ID{&k.pso, &k.fn, &k.lib} {
		if *id != 0 {
			k.c.rt.send0(*id, k.c.rt.sel("release"))
			*id = 0
		}
	}
}

// MTLCounterSamplingPoint. Only the two that could time a compute dispatch are
// named; the draw and tile-dispatch points are graphics.
const (
	sampleAtStageBoundary    = 0
	sampleAtDispatchBoundary = 2
)

// CounterSampling reports where this device can sample GPU counters, which
// decides whether a per-dispatch timing instrument is possible. At a dispatch
// boundary the shipping encoder can be sampled between launches; at a stage
// boundary only, per-dispatch timing would need one serial encoder per
// dispatch and would measure itself.
func (c *Ctx) CounterSampling() (stage, dispatch bool) {
	selSupports := c.rt.sel("supportsCounterSampling:")
	if !c.rt.sendResponds(c.dev, c.rt.selResponds, selSupports).ok() {
		return false, false
	}
	return c.rt.sendBoolU64(c.dev, selSupports, sampleAtStageBoundary).ok(),
		c.rt.sendBoolU64(c.dev, selSupports, sampleAtDispatchBoundary).ok()
}

// CounterSets lists the device's counter set names, so "there is no timestamp
// counter set" is distinguishable from "sampling is unsupported".
func (c *Ctx) CounterSets() []string {
	sets := c.rt.send0(c.dev, c.rt.sel("counterSets"))
	if sets == 0 {
		return nil
	}
	n := c.rt.sendU64(sets, c.rt.sel("count"))
	out := make([]string, 0, n)
	for i := uint64(0); i < n; i++ {
		cs := c.rt.sendIdxID(sets, c.rt.sel("objectAtIndex:"), i)
		if cs == 0 {
			continue
		}
		out = append(out, c.rt.nsString(c.rt.send0(cs, c.rt.sel("name"))))
	}
	return out
}

// nsString copies an NSString's UTF-8 bytes out. Returns "" for nil, which is
// what -name gives for a counter set the driver does not label.
func (rt *objc) nsString(s ID) string {
	if s == 0 {
		return ""
	}
	p := rt.sendPtr(s, rt.sel("UTF8String"))
	if p == nil {
		return ""
	}
	b := (*[1 << 12]byte)(p)
	for i := 0; i < len(b); i++ {
		if b[i] == 0 {
			return string(b[:i])
		}
	}
	return ""
}

// sub is one command queue and what its submissions need: the committed
// buffers not yet waited for (in order on the queue, so waiting on the last
// implies all completed, but each is checked for its own error, and each is
// retained while held: -commandBuffer returns an autoreleased object and no
// pool is drained), the list pending swaps with at each wait, the committed
// batches newBatch hands out again, and the device-clock end of the last
// buffer waited for.
type sub struct {
	c         *Ctx
	queue     ID
	mu        sync.Mutex
	pending   []ID
	spare     []ID
	freeBatch []*Batch
	prevEnd   float64
}

// Queue is a command queue of its own on the device: a session committing to
// it runs beside sessions on other queues, and waits for its own buffers
// alone. One goroutine uses a Queue at a time.
type Queue struct{ s sub }

// NewQueue opens a command queue on this device.
func (c *Ctx) NewQueue() (*Queue, error) {
	id := c.rt.send0(c.dev, c.rt.sel("newCommandQueue"))
	if id == 0 {
		return nil, fmt.Errorf("metal: newCommandQueue returned nil")
	}
	q := &Queue{s: sub{c: c, queue: id}}
	c.qmu.Lock()
	if c.resSet != 0 {
		c.rt.send1id(id, c.rt.sel("addResidencySet:"), c.resSet)
	}
	if c.qs == nil {
		c.qs = map[*Queue]bool{}
	}
	c.qs[q] = true
	c.qmu.Unlock()
	return q, nil
}

// NewBatch opens a command buffer and its compute encoder on the queue.
func (q *Queue) NewBatch() *Batch { return q.s.newBatch() }

// Wait blocks until everything committed to the queue has completed.
func (q *Queue) Wait() error { return q.s.wait() }

// Close waits for the queue's work and releases it.
func (q *Queue) Close() {
	c := q.s.c
	c.qmu.Lock()
	open := c.qs[q]
	delete(c.qs, q)
	c.qmu.Unlock()
	if open {
		q.s.wait()
		q.release()
	}
}

func (q *Queue) release() {
	if q.s.queue != 0 {
		q.s.c.rt.send0(q.s.queue, q.s.c.rt.sel("release"))
		q.s.queue = 0
	}
}

// HasQueues reports whether a session queue is open on this context.
func (c *Ctx) HasQueues() bool {
	c.qmu.RLock()
	defer c.qmu.RUnlock()
	return len(c.qs) > 0
}

// WaitOwn blocks until the context's own queue has run everything committed
// to it, without waiting for the session queues.
func (c *Ctx) WaitOwn() error { return c.sub.wait() }
