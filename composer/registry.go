package composer

import (
	"fmt"
	"maps"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/kcache"
	"github.com/jitllm/jitllm/graph"
)

// DeviceKind is a backend.
type DeviceKind uint8

const (
	DeviceGPU DeviceKind = iota
	DeviceCPU
)

func (k DeviceKind) String() string {
	if k == DeviceCPU {
		return "cpu"
	}
	return "gpu"
}

// Device is what the composer knows of a device: its backend, the threads
// it holds resident and the width of a subgroup or a vector. What a device
// costs is engine/cost's.
type Device struct {
	Kind         DeviceKind
	Slots, Lanes int
	// Units, where known, is the multiprocessors (compute units) the Slots
	// are spread over.
	Units int
	// Regs, where known, is the 32-bit registers a thread holds when a
	// multiprocessor holds the most threads it can.
	Regs int
	// ThreadRegs, where known, is the 32-bit registers one thread addresses
	// at most.
	ThreadRegs int
	// Shared, where known, is the bytes of workgroup memory a unit holds for
	// the workgroups resident on it.
	Shared int
	// UnitShared, where Shared is not stated, is the same measured on the
	// device (probe.UnitShared). It counts a split's wave alone: it is the
	// unit's pool, and bounds no single workgroup.
	UnitShared int
	// GroupShared is the bytes of workgroup memory ONE workgroup may
	// declare (backend.GroupShared): Vulkan's maxComputeSharedMemorySize,
	// CUDA's opt-in per-block limit, Metal's maxThreadgroupMemoryLength,
	// HIP's per-block LDS. groupShared is that figure, and a form past it,
	// or a form declaring any on a device that states none, is refused.
	GroupShared int
	// ISA, on a CPU, is the instruction sets it executes, as engine/device/cpu names
	// them (cpu.ISA's bits): an x86's, or on arm64 FEAT_DotProd.
	ISA uint64
	// ExactDiv is a device whose float division is correctly rounded, as
	// IEEE 754 states it: a CPU's, PTX's div.rn. The int8 form's scale and
	// inverse are divisions there, and made exact in integers where not.
	ExactDiv bool
	// Matrix, where set, is the collective tile (rows, columns, depth) the
	// device multiplies binary16 operands into a float32 accumulator in,
	// staged in workgroup memory and carried across a loop (ir's tile ops):
	// a reduction over several rows runs there (Matrix, the pass).
	Matrix [3]int
	// RowTile, where set, is the rows a projection's tile holds (RowTiles):
	// a request's vector form beside its matrix form (alternatives).
	RowTile int
	// SplitRows, where set, is the most rows a call of a band of the
	// vector form runs (alternatives, formRagged): the passes that size a launch --
	// SplitRange's partitions, Split's segments, FloatTiles' and RowTiles'
	// tiles -- size it for those rows, not the capacity's.
	SplitRows int
	// SplitPast is the rows of the band below SplitRows': its calls run
	// more rows than these.
	SplitPast int
	// OutTile, where set, is the outputs such a tile holds a thread beside
	// its rows (RowTiles.outputs).
	OutTile int
	// Tile, where set, is the matrix tile every projection takes in place
	// of the one the model chooses (Matrix.chosen).
	Tile MatrixTile
	// Fragment, where set, is the device's own matrix instruction, which
	// Matrix issues on fragments it lays out (OpMMA).
	Fragment ir.MMAShape
	// LdMatrix is a device whose lowering loads a binary16 tile's fragments
	// from a staged view stated aligned to eight components
	// (ir.TileLoadAligned8) with ldmatrix, which reads 16-byte rows: the
	// stage pads B's rows to eight elements, as A's.
	LdMatrix bool
	// ScaleRows is a device whose lowering scales an accumulator tile's
	// rows by words of workgroup memory (OpTileScale) and whose matrix unit
	// carries a running sum in its accumulator.
	ScaleRows bool
	// ScaleAdd is a device whose lowering scales an accumulator tile's rows
	// and adds a second accumulator in one fused multiply-add
	// (OpTileScaleAdd): where it does not state ScaleRows, a running sum is
	// held in its tiles and each block's products are added to it there,
	// never through the unit's own accumulate.
	ScaleAdd bool
	// HalfPairs is a device whose lowering runs packed binary16 arithmetic
	// (OpSubF16x2, OpFmaF16x2).
	HalfPairs bool
	// BytePerm is a device whose lowering selects bytes of two words by a
	// word's selectors (ir.OpPerm), which looks a word's bytes up in a
	// sixteen-byte table (OpBytes) with two of them.
	BytePerm bool
	// VectorLoads is a device whose lowering reads four consecutive words
	// of a buffer in one access (ir.OpLoadV).
	VectorLoads bool
	// RangeRegs, where set, is the registers a range lane holds beside its
	// query values under this device's compiler (RangeRegsOn).
	RangeRegs int
	// Launch is the words its memory serves while one launch holds it, as
	// its probe measured; 0 where nothing did.
	Launch int
	// Buffers, where known, is the buffers one launch binds at most
	// (backend.Bindings): Phases merges no launch past it.
	Buffers int
	// Group, where set, is the most threads a workgroup takes: a device
	// whose pipelines allowed fewer than the composer's own bound
	// (groupMost) once one was built (a Metal pipeline's
	// maxTotalThreadsPerThreadgroup, which register use lowers).
	Group int
	// LongCall, on a CPU, is the work of one call (Code.CallWork) at and
	// past which the call enters its code as a system call (Code.Long);
	// 0 enters every call directly.
	LongCall int64
}

// groupShared is the bytes of workgroup memory one workgroup formed for d may
// declare: the cap d states for a workgroup, held under its unit's pool
// where it states both. A unit's pool is not a workgroup's cap (a CUDA
// block's opt-in limit is the pool less its reserve), so a device that
// states no cap gets 0, and a form that declares workgroup memory is
// refused on it at lowering.
func (d Device) groupShared() int {
	if d.GroupShared > 0 && d.Shared > 0 {
		return min(d.GroupShared, d.Shared)
	}
	return d.GroupShared
}

// groupMost is the most threads a workgroup formed for d takes: 1024, every
// backend's workgroup bound here, or fewer where d states fewer.
func (d Device) groupMost() int {
	if d.Group > 0 {
		return min(d.Group, 1024)
	}
	return 1024
}

// warp is the threads a combine by lane shuffles takes whole on d: its
// lanes, which on a GPU hold the IR's subgroup -- the IR's shuffles name
// every lane of one (ir.SubgroupLanes), and a device guaranteeing fewer
// runs none. Zero where d combines by no shuffle.
func (d Device) warp() int {
	if d.Lanes <= 1 || d.Kind == DeviceGPU && d.Lanes < ir.SubgroupLanes {
		return 0
	}
	return d.Lanes
}

// Lowered is a kernel in its backend's form.
type Lowered struct {
	GPU *ir.Kernel
	CPU []byte
	// Regs is a CPU kernel's register facts.
	Regs RegUse
}

// RegUse is what a CPU kernel asks of its host: Vec of the File vector
// registers its ISA has (highest index named + 1, -1 where the lowering does
// not count them), and Stack memory operands off the stack pointer, its
// spills. Zero Stack is the bar for a hot kernel.
type RegUse struct {
	Vec, File, Stack int
}

// Lowering turns a kernel's final IR into its backend's code.
type Lowering interface {
	Lower(k *Kernel, d Device) (Lowered, error)
}

// Context is what a decomposition sees beside its op: the part's graph and
// kind, its weights' storage formats, the step, and the int8 form the
// part's device keeps.
type Context struct {
	Graph   *graph.Graph
	Part    PartKind
	Formats map[jlm.Role]jlm.Type
	Step    Step
	Int8    *Int8Form
	// unsignedDot is whether this device's byte dot takes an unsigned
	// operand (Int8Form.UnsignedDot), exactDiv whether its division is
	// correctly rounded (Device.ExactDiv).
	unsignedDot, exactDiv bool
	// scanLoops is Profile.ScanLoops, byteTable Profile.ByteTable.
	scanLoops, byteTable bool
	// split is the run's expressions formed a map a term.
	split *exprSplit
	// matrix is a step of rows the device's matrix unit runs a projection
	// over (Device.Matrix): its weight decoded, its input float. tileRows
	// is the rows of the unit's tile (Device.Matrix[0]).
	matrix   bool
	tileRows int
	// Rotaries is the part's segment's rotaries, each a table of the step,
	// the first named the model's RotaryBase'th (tableName).
	Rotaries   []graph.Rotary
	RotaryBase int
	// Of is the part's index in the model's parts, the blocks consecutive.
	Of int
	// History is how the part's history pools lay out a page.
	History History
	// More is Request.More.
	More []History
	// Bound is Request.Bound.
	Bound []History
	// hist is the history the op being decomposed reads or writes
	// (onHistory), whose tables are at instance hist (slotOf); base is
	// history 0's layout while another's is History; past is that history's
	// index past 0 (Operand.Past).
	hist int
	past bool
	base History
	// Paged is Request.Paged: the sheets the call site holds of each bank
	// it holds in pages.
	Paged map[jlm.Role]int
	// Strides is Request.Strides: the words from one sheet of a bank to the
	// next where they lie further apart than they pack.
	Strides map[jlm.Role]int
	// Tables is Request.Tables.
	Tables []jlm.Role
	formed map[graph.ValueID]bool
	// grouped holds the groupings of a selection's pairs by expert formed
	// (expertGrouped), by their scratch's name: the projections a
	// selection routes share one.
	grouped map[string]bool
}

// blockPart is the part of block li, for a block part's decomposition: the
// blocks are consecutive parts.
func (c *Context) blockPart(li int) int { return c.Of - c.Graph.Block + li }

// Decomposition is one op kind's primitives.
type Decomposition func(o graph.Op, c *Context) ([]Prim, error)

// Registry is the composer's plugin surface: a decomposition for each op
// kind, a profile of passes and a lowering for each backend. Default is
// main's; a caller replaces entries through SetDecomposition, SetProfile and
// SetLowering, never while it forms.
type Registry struct {
	// decomps, profiles and lowerings are every Key's suffix (keyOf). They
	// are never written in place: an edit stores a changed copy and drops
	// the suffixes walked from them, so a copy of the registry sharing the
	// old maps keeps its own.
	decomps   map[graph.OpKind]Decomposition
	profiles  map[DeviceKind]Profile
	lowerings map[DeviceKind]Lowering
	// CallWork, where set, is the work one call of host kernel k does at
	// step s on device d, as an estimate counts it: Form's codes carry it
	// (Code.CallWork).
	CallWork func(k *Kernel, s Step, d Device) int64
	// cache is what Form formed, by Key; nil forms every request afresh. A
	// copy of the registry shares it: the profile and the lowering are in
	// the Key.
	cache *formCache
	// suffix is the words of the profile, the lowering and the
	// decompositions by device kind, walked once until an edit replaces it.
	suffix *suffixes
	// here, where set, counts what this view and its copies formed afresh
	// of the cache they share with other views (View), and hereLoaded what
	// they read from the kernel cache.
	here, hereLoaded *atomic.Int64
	// kernels, where set, is where a form missing from cache is looked for
	// before it is formed, and where one formed is kept, as composed for
	// the device kernelDevice names (SetKernelCache).
	kernels      *kcache.Cache
	kernelDevice string
	// fan is how many goroutines this registry's walks side by side run on
	// (SetFan); nil is the process's GOMAXPROCS.
	fan Fan
}

// View is r with a count of its own of what it forms (FormedHere), over r's
// cache: several callers sharing one cache each see what they formed, and
// what one formed the others find.
func (r *Registry) View() *Registry {
	v := *r
	v.here, v.hereLoaded = new(atomic.Int64), new(atomic.Int64)
	return &v
}

// SetKernelCache has r look for a form its cache does not hold in k, kept
// there by an earlier process of this build for the device named device,
// before forming it, and keep there each form it forms: device names the
// one device r forms for, so another device never reads it. A nil k or an
// empty device keeps nothing. It is r's and the copies made of it after.
func (r *Registry) SetKernelCache(k *kcache.Cache, device string) {
	if k == nil || device == "" {
		r.kernels, r.kernelDevice = nil, ""
		return
	}
	r.kernels, r.kernelDevice = k, device
}

// LoadedHere is the requests this view and its copies read from the kernel
// cache rather than formed; Loaded where r is not a view.
func (r *Registry) LoadedHere() int64 {
	if r.hereLoaded == nil {
		return r.Loaded()
	}
	return r.hereLoaded.Load()
}

// FormedHere is the requests this view and its copies formed afresh; Formed
// where r is not a view.
func (r *Registry) FormedHere() int64 {
	if r.here == nil {
		return r.Formed()
	}
	return r.here.Load()
}

// Profile is device kind's profile, its pass lists, Off and Int8 copied so
// the caller may change them and hand it back through SetProfile; a pass
// value's own slices are still the registry's.
func (r *Registry) Profile(kind DeviceKind) Profile { return r.profiles[kind].clone() }

// SetProfile has device kind form under p.
func (r *Registry) SetProfile(kind DeviceKind, p Profile) {
	r.profiles = maps.Clone(r.profiles)
	if r.profiles == nil {
		r.profiles = map[DeviceKind]Profile{}
	}
	r.profiles[kind] = p.clone()
	r.edited()
}

// Lowering is device kind's lowering.
func (r *Registry) Lowering(kind DeviceKind) Lowering { return r.lowerings[kind] }

// SetLowering has device kind lowered by l.
func (r *Registry) SetLowering(kind DeviceKind, l Lowering) {
	r.lowerings = maps.Clone(r.lowerings)
	if r.lowerings == nil {
		r.lowerings = map[DeviceKind]Lowering{}
	}
	r.lowerings[kind] = l
	r.edited()
}

// Decomposition is op kind's decomposition, nil where it has none.
func (r *Registry) Decomposition(kind graph.OpKind) Decomposition { return r.decomps[kind] }

// SetDecomposition has op kind decomposed by d.
func (r *Registry) SetDecomposition(kind graph.OpKind, d Decomposition) {
	r.decomps = maps.Clone(r.decomps)
	if r.decomps == nil {
		r.decomps = map[graph.OpKind]Decomposition{}
	}
	r.decomps[kind] = d
	r.edited()
}

// edited gives r suffixes of its own, to walk from its edited maps.
func (r *Registry) edited() { r.suffix = &suffixes{} }

// WithoutInt8 is r with no int8 form on device kind: a matvec there decodes
// its weights and keeps its activation float. It shares r's cache; the
// profile is in the Key.
func (r *Registry) WithoutInt8(kind DeviceKind) *Registry {
	fr := *r
	p := fr.profiles[kind]
	p.Int8 = nil
	fr.SetProfile(kind, p)
	return &fr
}

// WithSerialKernels is r with device kind's passes walking their kernels one
// at a time, as the passes that read nothing across kernels otherwise walk
// them side by side. It shares r's cache; the profile is in the Key.
func (r *Registry) WithSerialKernels(kind DeviceKind) *Registry {
	fr := *r
	p := fr.profiles[kind]
	p.Serial = true
	fr.SetProfile(kind, p)
	return &fr
}

// WithoutHalves is r with device kind's histories kept at f32, as a State
// holding an f32 cache reads them: its profile without the Halves pass. It
// shares r's cache; the profile is in the Key.
func (r *Registry) WithoutHalves(kind DeviceKind) *Registry {
	fr := *r
	p := fr.profiles[kind]
	fr.SetProfile(kind, p.withoutPasses(func(x Pass) bool {
		_, ok := x.(Halves)
		return ok
	}))
	return &fr
}

// ForPasses is r for forms over a history read in passes (History.Passes) on
// device kind: no split, whose merge normalizes the whole history, and the
// flash form folded (Flash.Folded) -- its pass's maximum, sum and weighted
// values left in a partial for the fold, which a fused normalization would
// not leave. It shares r's cache.
func (r *Registry) ForPasses(kind DeviceKind) *Registry {
	fr := r.WithoutSplits(kind)
	p := fr.Profile(kind)
	fr.SetProfile(kind, p.eachPass(func(x Pass) Pass {
		if f, ok := x.(Flash); ok {
			f.Folded = true
			return f
		}
		return x
	}))
	return fr
}

// WithoutSplits is r with no sum, range or extreme cut into segments on
// device kind, a flash form's history among them (Flash.Split 1): every sum
// in its loop's order. It shares r's cache.
func (r *Registry) WithoutSplits(kind DeviceKind) *Registry {
	fr := *r
	p := fr.profiles[kind]
	cut := func(x Pass) bool {
		switch x.(type) {
		case Split, SplitRange, SplitExtreme, GroupExtreme:
			return true
		}
		return false
	}
	fr.SetProfile(kind, p.withoutPasses(cut).eachPass(func(x Pass) Pass {
		if f, ok := x.(Flash); ok {
			f.Split = 1
			return f
		}
		return x
	}))
	return &fr
}

// WithRemainders is r whose flash forms on device kind stage the
// exponentials' remainders, a second product a block (Flash.Remainders):
// weights of some 22 bits where the default's carry 11. It shares r's
// cache.
func (r *Registry) WithRemainders(kind DeviceKind) *Registry {
	fr := *r
	p := fr.profiles[kind]
	fr.SetProfile(kind, p.eachPass(func(x Pass) Pass {
		if f, ok := x.(Flash); ok {
			f.Remainders = true
			return f
		}
		return x
	}))
	return &fr
}

// DropSegments has every split on device kind sum its segments but the
// last (Split.Drop): a gate's violation, never a shipping one.
func (r *Registry) DropSegments(kind DeviceKind) {
	r.SetProfile(kind, r.Profile(kind).eachPass(func(x Pass) Pass {
		if s, ok := x.(Split); ok {
			s.Drop = true
			return s
		}
		return x
	}))
}

// SpreadSplits has every workgroup split on device kind narrow its
// workgroups to at least n threads so the launch holds a workgroup a unit
// (Split.Spread); 0 leaves them as they are.
func (r *Registry) SpreadSplits(kind DeviceKind, n int) {
	r.SetProfile(kind, r.Profile(kind).eachPass(func(x Pass) Pass {
		if s, ok := x.(Split); ok && s.Group {
			s.Spread = n
			return s
		}
		return x
	}))
}

// KeepJoins has every concatenation made where a head norm alone reads it
// (concatPieces): a gate's control, the form before the join was elided.
func (r *Registry) KeepJoins() {
	r.SetDecomposition(graph.OpConcat, decomposeConcatMade)
	r.SetDecomposition(graph.OpHeadNorm, decomposeHeadNormMade)
}

// PoisonWorkgroupMemory has the GPU lowering poison every workgroup array
// at kernel start: a gate's choice, never a shipping one.
func (r *Registry) PoisonWorkgroupMemory() {
	l, _ := r.lowerings[DeviceGPU].(gpuLowering)
	l.Poison = true
	r.SetLowering(DeviceGPU, l)
}

// LabelKernels has the GPU lowering name each kernel for the graph values it
// reads and writes, a profile's instrument: its kernels' code is unchanged.
func (r *Registry) LabelKernels() {
	l, _ := r.lowerings[DeviceGPU].(gpuLowering)
	l.Label = true
	r.SetLowering(DeviceGPU, l)
}

// Default is the registry whose profiles are set to main's choices.
func Default() *Registry {
	return &Registry{
		decomps:   decompositions(),
		profiles:  map[DeviceKind]Profile{DeviceGPU: gpuProfile(), DeviceCPU: cpuProfile()},
		lowerings: map[DeviceKind]Lowering{DeviceGPU: gpuLowering{}, DeviceCPU: cpuLowering{Shuffles: true, Arm64: runtime.GOARCH == "arm64"}},
		cache:     newFormCache(),
		suffix:    &suffixes{},
	}
}

func (r *Registry) decompose(f Model, part Part, of int, s Step, d Device, sp *exprSplit) ([]Prim, error) {
	view, rots, base := f, f.Rotaries(), 0
	c := r.context(part.Graph, part.Kind, formats(view, part), rots, s, d)
	c.RotaryBase, c.Of, c.split = base, of, sp
	return r.decomposeOps(c, of)
}

// context is a decomposition's context for graph g of a part of kind k on
// device d, the device's int8 form at the step's window.
func (r *Registry) context(g *graph.Graph, k PartKind, f map[jlm.Role]jlm.Type, rots []graph.Rotary, s Step, d Device) *Context {
	c := &Context{Graph: g, Part: k, Formats: f, Step: s, Int8: r.profiles[d.Kind].Int8, Rotaries: rots, exactDiv: d.ExactDiv,
		formed: map[graph.ValueID]bool{}, grouped: map[string]bool{}, matrix: d.Matrix[0] > 0 && s.Rows >= d.Matrix[0],
		tileRows: d.Matrix[0], scanLoops: r.profiles[d.Kind].ScanLoops, byteTable: r.profiles[d.Kind].ByteTable || d.BytePerm}
	if q := c.Int8; q != nil && s.ActWindow > 0 && s.ActWindow != q.Window {
		w := *q
		w.Window = s.ActWindow
		c.Int8 = &w
	}
	if q := c.Int8; q != nil {
		c.unsignedDot = q.UnsignedDot != 0 && d.ISA&q.UnsignedDot == q.UnsignedDot
	}
	return c
}

// gridRows reports whether op o reads or writes a value of rows of its own
// (graph.Value.Rows).
func gridRows(g *graph.Graph, o graph.Op) bool {
	for _, v := range append(slices.Clone(o.In), o.Out...) {
		if g.Values[v].Rows > 0 {
			return true
		}
	}
	return false
}

// gridRowsOf is the rows of the grid op o's values state.
func gridRowsOf(g *graph.Graph, o graph.Op) int {
	for _, v := range append(slices.Clone(o.In), o.Out...) {
		if r := g.Values[v].Rows; r > 0 {
			return r
		}
	}
	return 0
}

// gridRowWise reports whether op o computes each row of its output from
// that row of its inputs alone, so that it runs over a grid of rows of its
// own as over the step's: the kinds a gate holds over a strided grid
// (TestComposedCPUGridRows, TestComposedGPUGridRows, TestComposedCPUGridAttend,
// TestComposedGPUGridAttend, TestComposedCPUGridConcat).
func gridRowWise(o graph.Op) bool {
	switch o.Kind {
	case graph.OpNorm, graph.OpLayerNorm, graph.OpHeadNorm, graph.OpAdd, graph.OpExpr, graph.OpMap, graph.OpKVAppend,
		graph.OpConcat:
		return true
	case graph.OpMatVec, graph.OpSlice, graph.OpReduce:
		return len(o.In) == 1
	}
	return false
}

// ownsItsGrid reports whether an op of kind k reads its input's rows and
// writes its output's itself, each value at its own grid's rows.
func ownsItsGrid(k graph.OpKind) bool {
	switch k {
	case graph.OpConv, graph.OpUnfold, graph.OpTakeRows, graph.OpRegroup, graph.OpFold, graph.OpGatherRows, graph.OpRowsAttend,
		graph.OpSpanPool, graph.OpSplitRows, graph.OpRowConv, graph.OpGatherElems, graph.OpMeanRows, graph.OpHeadDots, graph.OpSound, graph.OpPicFloats,
		graph.OpRowGroupPool, graph.OpRowGroupSpread:
		return true
	}
	return false
}

// decomposeOps is every op of c's graph as primitives, owned by part of.
func (r *Registry) decomposeOps(c *Context, of int) ([]Prim, error) {
	var prims []Prim
	sums, folded := sliceSums(c.Graph)
	for i, o := range c.Graph.Ops {
		if folded[i] {
			continue
		}
		d, ok := r.decomps[o.Kind]
		if !ok {
			return nil, fmt.Errorf("op %d (%s) has no decomposition", i, o.Kind)
		}
		oc := c
		if !ownsItsGrid(o.Kind) && gridRows(c.Graph, o) {
			// A row-wise op over a grid of rows of its own runs at that
			// grid's rows (Verify holds its every value to one grid; a
			// convolution, an unfold, a row take, a regroup, a fold and a row
			// drop read their input's rows and write their own themselves): the
			// step's rows are the grid's for its decomposition. An op that
			// reads rows across values of other grids is not formed.
			if !gridRowWise(o) {
				return nil, fmt.Errorf("op %d (%s) over a grid of rows of its own", i, o.Kind)
			}
			g := *c
			g.Step.Rows = gridRowsOf(c.Graph, o)
			oc = &g
		}
		ps, err := d(o, oc)
		if s, ok := sums[i]; ok {
			ps, err = decomposeSliceSum(o, s, oc), nil
		}
		if err != nil {
			return nil, fmt.Errorf("op %d (%s): %w", i, o.Kind, err)
		}
		for j := range ps {
			ps[j].own(of)
		}
		prims = append(prims, ps...)
	}
	return prims, nil
}

// own marks p's operands as part of's, the step's tables aside, and a
// part's own table that a decomposition named another part's (a shared
// history) left that part's.
func (p *Prim) own(of int) {
	mark := func(o *Operand) {
		if o.Kind == OperandTable && o.PerPart && o.Of != 0 {
			return
		}
		if o.Kind != OperandTable || o.PerPart {
			o.Of = of
		}
	}
	for i := range p.In {
		mark(&p.In[i])
	}
	mark(&p.Out)
	if p.Carry != nil {
		mark(&p.CarryOut)
	}
	for i := range p.Stores {
		mark(&p.Stores[i].Out)
	}
}

// Fan is how many goroutines a walk of kernels side by side runs on, of the
// want it could use, and the release that gives them back once they are
// done: the caller's goroutine is one of them, so the answer is at least 1.
// A process composing beside a model it runs hands its scheduler's
// (sched.Crews.Fan), so a formation takes the cores lent to it and no more.
// A nil Fan is the process's GOMAXPROCS.
type Fan func(want int) (n int, release func())

// Of is f asked for want goroutines, nil answered by GOMAXPROCS.
func (f Fan) Of(want int) (int, func()) {
	if f == nil {
		return max(min(runtime.GOMAXPROCS(0), want), 1), func() {}
	}
	return f(min(runtime.GOMAXPROCS(0), want))
}

// Each runs work on the caller's goroutine and on the goroutines past it
// that f grants, asked once for the walk's whole length: each work takes
// indices 0 to n-1 from its take until it is out, and the grant goes back
// once every one is. A walk started inside a walk holding every grant runs
// on its caller alone. Widening onto the grants other walks give back was
// measured: on two lent cores it loaded no sooner and delayed the decoding
// model's answers during the load.
func (f Fan) Each(n int, work func(take func() (int, bool))) {
	var next atomic.Int64
	take := func() (int, bool) {
		i := int(next.Add(1)) - 1
		return i, i < n
	}
	g, done := f.Of(n)
	defer done()
	var wg sync.WaitGroup
	for range g - 1 {
		wg.Go(func() { work(take) })
	}
	work(take)
	wg.Wait()
}

// SetFan has every formation r and its copies make walk side by side on what
// f grants. It is set before r forms anything; a view of r made after
// takes it, and a view may set its own.
func (r *Registry) SetFan(f Fan) { r.fan = f }
