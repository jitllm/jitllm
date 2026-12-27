package backend

import (
	"fmt"
	"slices"
	"strings"
	"sync"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/composer/ptx"
)

// Target is a device described rather than opened: its API, its
// architecture (a compute capability, "sm_120"), and what the architecture
// leaves to the part -- its units, L2 and memory.
type Target struct {
	API, Arch string
	Units     int
	L2        int
	Memory    uint64
	// Usage is what the API's compiler gives kernel entry of src: what the
	// occupancy is read from (Arch.Fit). Nil states none, and a grid-barrier form is then
	// refused as on a device that cannot bound its residency.
	Usage func(src, entry string) (Usage, error)
}

// Usage is what an API's compiler gave a kernel: registers a thread, and its
// static workgroup memory and stack frame a thread in bytes.
type Usage struct {
	Regs, Shared, Local int
}

// Offline is a device of a Target: every kernel the engine compiles on it is
// lowered to its API's code as the API's own backend lowers it, kept, and
// never run. Its buffers hold nothing and its launches only count.
type Offline struct {
	t       Target
	arch    Arch
	lower   []ptx.Option
	maxRegs int

	mu    sync.Mutex
	codes []*OfflineCode
	res   resLedger
}

// OfflineCode is one kernel the engine compiled on an Offline device.
type OfflineCode struct {
	Name     string
	Group    int
	Source   string
	IR       *ir.Kernel
	Launches int
	// Groups is the most workgroups a launch ran.
	Groups int
	// Regs and Shared are what the API's compiler gave it (Target.Usage),
	// Shared with its dynamic workgroup memory; Resident the workgroups the
	// device holds at once, 0 where no usage was stated.
	Regs, Shared, Resident int
}

// OpenOffline describes t as a device. o carries the lowering options a
// device of t's API would be opened with.
func OpenOffline(t Target, o Opts) (*Offline, error) {
	a, err := ArchOf(t.API, t.Arch)
	if err != nil {
		return nil, err
	}
	if t.Units <= 0 {
		return nil, fmt.Errorf("backend: offline %s: the units (multiprocessors) are the part's, and none were given", t.Arch)
	}
	if t.API != "ptx" {
		return nil, fmt.Errorf("backend: offline: %s targets lower through no offline backend yet", t.API)
	}
	return &Offline{t: t, arch: a, lower: ptxOptions(o), maxRegs: o.CUDAMaxRegs}, nil
}

// Codes is every kernel compiled so far: one for each compile, in the
// order they finished.
func (d *Offline) Codes() []*OfflineCode {
	d.mu.Lock()
	defer d.mu.Unlock()
	return slices.Clone(d.codes)
}

func (d *Offline) Name() string { return fmt.Sprintf("offline %d-unit %s", d.t.Units, d.t.Arch) }
func (d *Offline) API() string  { return d.t.API }

func (d *Offline) Mem() (free, total uint64, err error) {
	if d.t.Memory == 0 {
		return 0, 0, fmt.Errorf("backend: %s: no memory was given", d.Name())
	}
	return d.t.Memory, d.t.Memory, nil
}

func (d *Offline) Slots() int                   { return d.t.Units * d.arch.UnitThreads }
func (d *Offline) Arch() string                 { return d.t.Arch }
func (d *Offline) Multiprocessors() int         { return d.t.Units }
func (d *Offline) SharedPerMultiprocessor() int { return d.arch.UnitShared }
func (d *Offline) ThreadRegisters() int         { return d.arch.UnitRegs / d.arch.UnitThreads }
func (d *Offline) L2Bytes() int                 { return d.t.L2 }
func (d *Offline) ConcurrentCompile() bool      { return true }
func (d *Offline) Close()                       {}

func (d *Offline) MostThreadRegisters() int {
	if d.maxRegs > 0 {
		return min(d.maxRegs, d.arch.ThreadRegs)
	}
	return d.arch.ThreadRegs
}

func (d *Offline) GuaranteedLanes(w int) (bool, string) {
	if w == d.arch.Lanes {
		return true, ""
	}
	return false, fmt.Sprintf("%s's subgroup is %d lanes; %d cannot be asked for", d.t.Arch, d.arch.Lanes, w)
}

func (d *Offline) ptxTarget() string { return d.t.Arch }

func (d *Offline) lowersTile(s TileShape) error {
	a, b, acc := s.types()
	return ptx.LowersTile(d.t.Arch, a, b, acc)
}

func (d *Offline) Compile(k *ir.Kernel) (Kernel, error) {
	src, err := cudaSource(k, d.t.Arch, d.lower, d.maxRegs)
	if err != nil {
		return nil, err
	}
	c := &OfflineCode{Name: k.Name, Group: k.Group[0], Source: src, IR: k}
	ok := &offKern{d: d, c: c, group: k.Group, grid: k.GridSync()}
	ok.residentErr = fmt.Errorf("%s states no occupancy", d.Name())
	if d.t.Usage != nil {
		u, err := d.t.Usage(src, k.Name)
		if err != nil {
			return nil, fmt.Errorf("backend: offline: %s: %w", k.Name, err)
		}
		// As the CUDA device compiles it: a launch bound that spills is
		// dropped where the build without it spills less.
		if unbound(k, u.Local) {
			free := withoutBound(k)
			if fsrc, ferr := cudaSource(free, d.t.Arch, d.lower, d.maxRegs); ferr == nil {
				fu, ferr := d.t.Usage(fsrc, k.Name)
				if ferr == nil && fu.Local < u.Local && d.arch.Fit(fu.Regs, fu.Shared+ptx.DynamicShared(k), k.Group[0]).MaxThreads >= k.Group[0] {
					src, u = fsrc, fu
					c.Source, c.IR = fsrc, free
				}
			}
		}
		dyn := ptx.DynamicShared(k)
		c.Regs, c.Shared = u.Regs, u.Shared+dyn
		f := d.arch.Fit(u.Regs, c.Shared, k.Group[0])
		if k.Group[0] > f.MaxThreads {
			return nil, &GroupTooWide{Kernel: k.Name, Want: k.Group[0], Allowed: f.MaxThreads, Why: fmt.Sprintf("%d registers a thread", u.Regs)}
		}
		c.Resident = f.Resident * d.t.Units
		ok.resident, ok.residentErr = c.Resident, nil
		// The driver's widest workgroup is also held to the .maxntid every
		// lowered kernel declares.
		d.res.note(KernelResources{Name: k.Name, API: "cuda", Group: k.Group[0], Regs: u.Regs,
			SpillBytes: u.Local, SharedBytes: u.Shared, MaxGroup: min(f.MaxThreads, k.Group[0]),
			Resident: f.Resident, ResidentThreads: f.Resident * k.Group[0], MaxThreads: d.arch.UnitThreads})
	}
	d.mu.Lock()
	d.codes = append(d.codes, c)
	d.mu.Unlock()
	return ok, nil
}

// KernelResources is every kernel compiled, as the occupancy calculator
// reads the API compiler's usage of it (Target.Usage): the ledger a CUDA
// device keeps from the driver's.
func (d *Offline) KernelResources() []KernelResources { return d.res.list() }

func (d *Offline) GridLimit(k Kernel) (int, error) {
	ok := k.(*offKern)
	if !ok.grid {
		return 0, fmt.Errorf("backend: offline: %s has no grid barrier", ok.c.Name)
	}
	return ok.resident, ok.residentErr
}

func (d *Offline) Alloc(n int) (Buf, error) {
	if n <= 0 {
		return nil, fmt.Errorf("backend: offline: alloc of %d bytes", n)
	}
	return &offBuf{n: n}, nil
}

func (d *Offline) Copy(dst Buf, dstOff int, src Buf, srcOff, n int) error {
	a, b := dst.(*offBuf), src.(*offBuf)
	return copyRange(a.n, dstOff, b.n, srcOff, n, a == b)
}

func (d *Offline) Session(f func(s Session)) { f(offSession{d}) }

type offKern struct {
	d           *Offline
	c           *OfflineCode
	group       [3]int
	grid        bool
	resident    int
	residentErr error
}

func (k *offKern) Name() string   { return k.c.Name }
func (k *offKern) IR() *ir.Kernel { return k.c.IR }
func (k *offKern) Close()         {}
func (k *offKern) Launch(groups, width int, bufs ...Buf) error {
	return offSession{k.d}.Launch(k, groups, width, bufs...)
}

type offBuf struct{ n int }

func (b *offBuf) Write(p []byte) error { return b.WriteAt(0, p) }
func (b *offBuf) WriteAt(off int, p []byte) error {
	if off < 0 || off+len(p) > b.n {
		return fmt.Errorf("backend: offline: write of %d bytes at %d into %d", len(p), off, b.n)
	}
	return nil
}
func (b *offBuf) Read(p []byte) error {
	if len(p) > b.n {
		return fmt.Errorf("backend: offline: read of %d bytes from %d", len(p), b.n)
	}
	clear(p)
	return nil
}
func (b *offBuf) Free() {}

type offSession struct{ d *Offline }

func (s offSession) Write(b Buf, p []byte) error            { return b.Write(p) }
func (s offSession) WriteAt(b Buf, off int, p []byte) error { return b.WriteAt(off, p) }
func (s offSession) Read(b Buf, p []byte) error             { return b.Read(p) }
func (s offSession) Sync() error                            { return nil }

func (s offSession) Launch(k Kernel, groups, width int, bufs ...Buf) error {
	ok, isOff := k.(*offKern)
	if !isOff {
		return fmt.Errorf("backend: offline: a kernel of another device")
	}
	if err := checkWidth(s.d.t.API, ok.c.Name, ok.group, width); err != nil {
		return err
	}
	if err := checkGrid(s.d.t.API, ok.c.Name, ok.grid, groups, ok.resident, ok.residentErr); err != nil {
		return err
	}
	s.d.mu.Lock()
	ok.c.Launches++
	ok.c.Groups = max(ok.c.Groups, groups)
	s.d.mu.Unlock()
	s.d.res.ran(ok.c.Name)
	return nil
}

// cudaSource is k as the CUDA backend loads it: lowered for target, and
// held to maxRegs registers a thread where that is set.
func cudaSource(k *ir.Kernel, target string, lower []ptx.Option, maxRegs int) (string, error) {
	src, err := ptx.Lower(k, target, lower...)
	if err != nil {
		return "", err
	}
	if maxRegs > 0 {
		src = strings.Replace(src, "\n{\n", fmt.Sprintf("\n.maxnreg %d\n{\n", maxRegs), 1)
	}
	return src, nil
}

// CodeOf is the code k was compiled as, nil for a kernel of another device.
func (d *Offline) CodeOf(k Kernel) *OfflineCode {
	if ok, _ := k.(*offKern); ok != nil && ok.d == d {
		return ok.c
	}
	return nil
}
