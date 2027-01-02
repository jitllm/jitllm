package gpu

import (
	"errors"
	"fmt"
	"maps"
	"math"
	"reflect"
	"runtime"
	"slices"
	"sync"
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/nn"
)

// A part of a model the composer serves in the tier's own submission: a
// whole block, its graph of generic ops the model's front end built from the
// container (nn.LayerPlan.Graph), and the head. Each is asked of the
// composer through its one keyed cache, and what it forms launches on the
// tier's own buffers -- the block's weights and vectors by role, its rotary
// table and its paged history.

// composedPart is a part of the model as the composer is asked for it: its
// graph of generic ops, the formats of the weights it binds, and the tier's
// buffers it binds them to -- weights and vectors by role, the step's tables
// by the composer's name.
type composedPart struct {
	kind nn.Part
	// rotaries is the model's rotaries a text block's rope ops pick their
	// tables from (composer.Request.Rotaries), each bound by instance.
	rotaries []graph.Rotary
	// marks is the most rotary marks a sequence holds (composer.Step.Marks).
	marks int
	// part is what the composer is asked to form it as: a block's (the
	// zero), a table's or a sampling's.
	part    composer.PartKind
	graph   *graph.Graph
	formats map[jlm.Role]jlm.Type
	weights map[jlm.Role]*resident
	// rowTabs is the row tables' rows on the card, each range a gather
	// binds a table from its own (rowTable).
	rowTabs []*rowTable
	vectors map[jlm.Role]backend.Buf
	tables  map[composer.TableKey]backend.Buf
	// history, keys and page are a block's history layout and its step's
	// key bound and page; more its other histories' (its entries'), and
	// bound those of other blocks it reads past them (layer.kvMore).
	history    composer.History
	more       []composer.History
	bound      []composer.History
	keys, page int
	// context is the positions the whole history holds, for a selecting form
	// over passes (composer.Step.Context), 0 elsewhere.
	context int
	// seqs is the sequences a step's rows are of (composer.Step.Seqs): 1 for a
	// form of one sequence's rows in position order, 0 for a row each.
	seqs int
	// paged is each bank a streamed block holds in pages and the sheets it
	// holds of it (layer.paged), nil for banks held whole.
	paged map[jlm.Role]int
	// strides is each bank in pages read a page space's slot apart
	// (layer.strides), nil for banks packed back to back.
	strides map[jlm.Role]int
	// apart says the graph's inputs and outputs are buffers of their own
	// (composer.Request.Apart).
	apart bool
	// sideAt is the element of the rows' side inputs the block's input
	// binds from (sideFrom), 0 for the first.
	sideAt int
}

// partForm is a part's kernels compiled on the device, in launch order, and
// the plan of what each binds: the caller's inputs and outputs, the part's
// weights, vectors and tables, and the form's own buffers -- the values
// between its kernels, its scratch and its constants -- which each lane
// holds its own of (partInst). One per composer Key on a device, every
// lane's.
type partForm struct {
	codes []partCode
	// asks is each served key that asked for this form, named (FormKernels).
	asks []string
	// kerns is the device's kernels, which the codes' are taken from and
	// go back to.
	kerns *kernCache
	args  [][]partArg
	// own is each of the form's own buffers: its bytes, and the words a
	// constant is written with.
	own []partBuf
	// phys is the device buffers an instance holds, and slot the one each
	// own buffer is laid on (share).
	phys []partBuf
	slot []int
	// arenaAt is the buffer of a scratch's arena each passing buffer of
	// phys is laid on in a prompt instance, -1 for one the instance holds.
	arenaAt []int
	// width is each output's width in floats at the form's rows.
	width []int
	// key is the composer's Key the form is kept under, and refs the served
	// parts, of every lane, that launch it: the form goes with the last.
	key  composer.Key
	refs int
	// A form over banks in pages (composedPart.paged) runs in two halves
	// (cutRun): its codes before split, up to the selection, then the
	// rest, which read the bank. sel is the own buffer holding the
	// selection, of selN words, and table the own buffer the step's table
	// "experts" is written to. A form whose codes alternate by a call's
	// rows (composer.Band) holds the codes that read the bank or the table
	// in splitAt: a call is cut before the first of them it launches
	// (cutAt), split the first of all.
	split, sel, selN, table int
	splitAt                 []int
	// A form over banks in pages whose step may be split by where its
	// pages are (splits, nn.SplitOut) holds what its routed experts read,
	// written before split (hin, each hinW floats a row, in
	// graph.RoutedInputs' order), and reads the split's input after it
	// alone (graph.SplitAdd), first at the first of shareAt a call
	// launches: the codes between split and it read neither, and a split
	// step launches them before the host runs its share (splitIn), up to
	// aheadTo at a call's rows (aheadEnd). splitRows says, by a call's
	// rows, whether a call of them splits (splitsAt).
	splits    bool
	hin, hinW []int
	shareAt   []int
	aheadTo   []int
	splitRows []bool
	// A form gathering row tables' rows runs in two halves too
	// (cutRun): its codes before rowSplit, up to the hash, then the
	// gathers, each table's rows those of rowSels; at the first of
	// rowSplitAt the call launches, as for splitAt.
	rowSplit   int
	rowSplitAt []int
	rowSels    []partRowSel
	// A form over a history read in passes (composer.History.Passes) runs
	// each sweep's codes once a pass (streamRun): a selection's, then its
	// attention's.
	sweeps []passSweep
}

// passSweep is the codes [lo, hi) a form over passes runs once a pass, and
// the running table the last of them folds into (composer.TableRunOut, an
// attention's partial, or TableSelOut, a selection's block scores).
type passSweep struct {
	lo, hi int
	folds  composer.Table
}

// partBuf is one of a form's own buffers: n bytes, holding words where it
// is a constant.
type partBuf struct {
	n     int
	words []uint32
}

// partCode is one of a form's kernels and its launch shape: groups at the
// form's rows, and its geometry at a call of fewer (composer.Code.LiveGroups).
type partCode struct {
	k             backend.Kernel
	groups, width int
	geom          composer.Code
	// matrix is a kernel formed on the device's matrix unit: one the
	// matrix pass formed whose tiles it multiplies, not the kernel that
	// writes its rows' factor for it. attend is an attention formed there.
	matrix, attend bool
	// split marks an attention dealt over workgroups past some history
	// (composer.Code.Keys), its merge among them; whole the same attention
	// formed whole, launched at the histories below.
	split, whole bool
	// sweep is a code a form over passes runs once a pass (composer.Code.Sweep).
	sweep bool
}

// partInst is one lane's instance of a form: the form's own buffers and
// what they charge the device's budget.
type partInst struct {
	// bufs is the buffer each of the form's own buffers is, by index;
	// phys the device buffers they are laid on (partForm.share).
	bufs, phys []backend.Buf
	bytes      uint64
}

// partArg is what one kernel parameter binds: one of the form's own
// buffers, the caller's input or output i, or the block's weight region or
// vector of a role, or a step's table.
type partArg struct {
	kind   uint8
	i      int
	role   jlm.Role
	region int
	table  composer.TableKey
	// from is a weight's first row the binding names (the row table's
	// range a gather reads).
	from int
	// read and writes are whether the code reads and writes it
	// (composer.Binding.Read, Writes): a binding is not always both.
	read, writes bool
}

// what names a: its kind, and its index, role or table.
func (a partArg) what() string {
	switch a.kind {
	case partOwn:
		return fmt.Sprintf("own buffer %d", a.i)
	case partIn:
		return fmt.Sprintf("input %d", a.i)
	case partOut:
		return fmt.Sprintf("output %d", a.i)
	case partWeight:
		return fmt.Sprintf("weight %v plane %d", a.role, a.region)
	case partVector:
		return fmt.Sprintf("vector %v", a.role)
	case partCut:
		return "the rows its cut is chosen by"
	}
	return fmt.Sprintf("table %v", a.table)
}

const (
	partOwn uint8 = iota
	partIn
	partOut
	partWeight
	partVector
	partTable
	// partCut is the rows a code is chosen and cut by (composer.TableCut):
	// the call's table, or the form's a call states (servedPart.formCalls).
	partCut
)

// jlmType is a resident's format as the container names it: a packed type,
// or a float weight the device keeps verbatim, row-major, as the container
// does.
func jlmType(q layout.Quant) (jlm.Type, bool) {
	switch q {
	case layout.Float32:
		return jlm.TypeF32, true
	case layout.Float16:
		return jlm.TypeF16, true
	case layout.BFloat16:
		return jlm.TypeBF16, true
	case layout.IQ4NL:
		return jlm.TypeIQ4NL, true
	}
	for _, t := range quant.PackedTypes() {
		if k, ok := layout.QuantOf(t); ok && k == q {
			return jlm.TypeOf(t)
		}
	}
	return 0, false
}

// launchWords is the words a launch on the card costs, by its profile: its
// class's (composerClasses), the first of its cards measured.
func (g *devTier) launchWords() int {
	if !g.launchSet {
		if g.Profile != nil {
			if p, ok := g.Profile(g.dev); ok {
				g.launch = p.Device.LaunchWords()
			}
		}
		if c := g.class(); c != nil {
			g.launch = c.launchOf(g.launch)
		}
	}
	g.launchSet = true
	return g.launch
}

// residentThreads is the threads the card holds resident, which the
// composer sizes a split's segments and a launch's wave against
// (composer.Device.Slots): the runtime's own count where it reports one,
// else the card's profile -- the probe measured the residency where
// nothing stated it, and a derived profile states the card's units times
// the threads its architecture documents one holding (cost.Stated.Threads)
// -- else that same product read here.
//
// Metal reports 0, stating its cores and not their threads, and
// so does a Vulkan device whose driver carries no core-count extension; at
// 0 the composer sizes from a constant that is one card's count (RULE 11e),
// and the split, the flash split, the prologue's wave, the lowering's
// residency and Siblings' join all stop asking the device anything.
//
// Asked once, as launchWords is: the profile is a tune-store read and the
// architecture a parse of archs.json, and neither answer changes while the
// tier is open.
func (g *devTier) residentThreads() int {
	if !g.threadsSet {
		g.threads = g.dev.Slots()
		if g.threads <= 0 && g.Profile != nil {
			if p, ok := g.Profile(g.dev); ok {
				g.threads = p.Device.Slots
			}
		}
		if g.threads <= 0 {
			if a, ok := g.dev.(backend.Architected); ok {
				if arch, err := backend.ArchOf(g.dev.API(), a.Arch()); err == nil {
					g.threads = units(g.dev) * arch.UnitThreads
				}
			}
		}
		g.threadsSet = true
	}
	return g.threads
}

// units is the device's multiprocessors where its backend says, else 0.
func units(d backend.Device) int {
	if m, ok := d.(backend.MultiprocessorDevice); ok {
		return m.Multiprocessors()
	}
	return 0
}

// sharedPerUnit is the workgroup memory a multiprocessor holds where its
// backend says, else 0.
func sharedPerUnit(d backend.Device) int {
	if s, ok := d.(backend.SharedMemoryDevice); ok {
		return s.SharedPerMultiprocessor()
	}
	return 0
}

// threadRegs is a thread's registers at the device's most resident threads
// where its backend says, else 0.
func threadRegs(d backend.Device) int {
	if r, ok := d.(backend.RegisterDevice); ok {
		return r.ThreadRegisters()
	}
	return 0
}

// mostThreadRegs is the registers one thread addresses at most where its
// backend says, else 0.
func mostThreadRegs(d backend.Device) int {
	if r, ok := d.(backend.RegisterDevice); ok {
		return r.MostThreadRegisters()
	}
	return 0
}

// narrowGroups lowers the most threads the composer gives this device's
// workgroups to the widest power of two a pipeline that refused its form's
// width allows (backend.GroupTooWide), and says whether it lowered it: the
// form is asked again under it. Every request after takes it, so a device
// whose pipelines hold fewer threads than the composer's bound refuses one
// form, not one a part.
func (g *devTier) narrowGroups(err error) bool {
	var wide *backend.GroupTooWide
	if !errors.As(err, &wide) {
		return false
	}
	w := 1
	for w*2 <= wide.Allowed {
		w *= 2
	}
	most := int(g.groupMost.Load())
	if most == 0 {
		most = wide.Want
	}
	if w < ir.SubgroupLanes || w >= most {
		return false
	}
	g.groupMost.Store(int32(w))
	g.Stats.NarrowedGroups++
	return true
}

// askPart asks r for sl at a step of rows: the request's Key, and what it
// forms.
func (g *devTier) askPart(r *composer.Registry, sl *composedPart, rows int) (composer.Key, []composer.Code, error) {
	req, err := g.partRequest(r, sl, rows)
	if err != nil {
		return 0, nil, err
	}
	if req.Device.Tile.Rows > 0 {
		g.Stats.MatrixTiled++
	}
	key, codes, err := r.Form(req)
	g.Stats.CollectiveTiles += collectiveTiles(codes)
	return key, codes, err
}

// collectiveTiles is the operand tile loads of codes the composer formed as a
// warp's collective read (ir.Collective): on a PTX card one ldmatrix each,
// and zero where the device states no such load.
func collectiveTiles(codes []composer.Code) int {
	n := 0
	for _, c := range codes {
		if c.GPU == nil {
			continue
		}
		for _, o := range c.GPU.Ops {
			if o.Kind == ir.OpTileLoad && o.Tile != nil && o.Tile.Use != ir.TileAcc && ir.Collective(o) {
				n++
			}
		}
	}
	return n
}

// composerDevice is the device as the composer is told of it, its
// subgroups lanes wide.
func (g *devTier) composerDevice(lanes int) composer.Device {
	dev := g.statedDevice(lanes)
	dev.Launch, dev.Group = g.launchWords(), int(g.groupMost.Load())
	return dev
}

// statedDevice is composerDevice without what is measured or narrowed on
// the card as it runs: what its API and its make state of it.
func (g *devTier) statedDevice(lanes int) composer.Device {
	dev := composer.Device{Kind: composer.DeviceGPU, Slots: g.residentThreads(), Lanes: lanes, Units: units(g.dev),
		Regs: threadRegs(g.dev), ThreadRegs: mostThreadRegs(g.dev), ExactDiv: composer.ExactDivOn(g.dev.API()),
		Matrix: g.composedMatrix(), HalfPairs: composer.HalfPairsOn(g.dev.API()), BytePerm: composer.BytePermOn(g.dev.API()),
		VectorLoads: composer.VectorLoadsOn(g.dev.API()), RangeRegs: composer.RangeRegsOn(g.dev.API()), Shared: sharedPerUnit(g.dev),
		GroupShared: backend.GroupShared(g.dev), UnitShared: g.unitShared, Buffers: backend.Bindings(g.dev)}
	if dev.Matrix[0] > 0 {
		dev.Fragment = backend.Fragment(g.dev)
		dev.LdMatrix = backend.TileLdMatrix(g.dev) && !g.kb.noLdMatrix
		dev.ScaleRows, dev.ScaleAdd = g.composedScale()
	}
	return dev
}

// partRequest is what the composer is asked for part sl at rows rows on the
// device.
func (g *devTier) partRequest(r *composer.Registry, sl *composedPart, rows int) (composer.Request, error) {
	lanes, err := g.composedLanes()
	if err != nil {
		return composer.Request{}, err
	}
	g.Stats.ComposedLanes = lanes
	dev := g.composerDevice(lanes)
	if dev.Tile, err = g.matrixTile(r, dev, rows); err != nil {
		return composer.Request{}, err
	}
	return composer.Request{
		Graph:    sl.graph,
		Part:     sl.part,
		Formats:  sl.formats,
		Paged:    sl.paged,
		Strides:  sl.strides,
		Tables:   sl.tableRoles(),
		Apart:    sl.apart,
		Step:     composer.Step{Rows: rows, Page: max(sl.page, minKVPage), Keys: max(sl.keys, 1), ActWindow: int(g.actWin.Load()), Seqs: sl.seqs, Marks: sl.marks, Context: sl.context},
		Rotaries: sl.rotaries,
		Device:   dev,
		History:  sl.history,
		More:     sl.more,
		Bound:    sl.bound,
	}, nil
}

// composedMatrix is the binary16 tile the composer forms a step of rows on
// (composer.Device.Matrix), asked of the device once (backend.LowersTile,
// what its API states against what its lowering emits): none where it does
// not lower one staged in workgroup memory and carried across a loop. The float reference
// (Config.ComposedFloat) states none: the tile multiplies binary16
// operands, and the reference is float arithmetic, not the forms it holds
// to it -- a matrix-unit attention the reference shared would move both
// alike, wrong or right.
func (g *devTier) composedMatrix() [3]int {
	if g.ComposedFloat || g.NoMMA {
		return [3]int{}
	}
	s := backend.TileShape{M: 16, N: 16, K: 16, Elem: ir.TileF16, Acc: ir.TileF32}
	if g.matrixCap == 0 {
		g.matrixCap = -1
		if ok, _ := backend.LowersTile(g.dev, s); ok {
			g.matrixCap = 1
		}
	}
	if g.matrixCap < 0 {
		return [3]int{}
	}
	return [3]int{s.M, s.N, s.K}
}

// composedScale reports whether the device carries a running sum in a
// matrix tile's accumulator, its rows scaled (composer.Device.ScaleRows),
// and whether it lowers the row scale fused with an add
// (composer.Device.ScaleAdd); the lowering is asked once.
//
// sm_70's quad-pair accumulators do not carry one: with the sum through the
// unit's accumulate, the float32 prompt gate's worst step on Qwen3-1.7B read
// 0.00522 against its 0.00212 bound, and 0.000621 without the row scale.
func (g *devTier) composedScale() (rows, add bool) {
	if g.scaleCap == 0 {
		g.scaleCap = -1
		if ok, _ := backend.LowersTile(g.dev, backend.TileShape{M: 16, N: 16, K: 16, Elem: ir.TileF16, Acc: ir.TileF32, Scale: true}); ok {
			g.scaleCap = 1
		}
	}
	return g.scaleCap > 0 && !backend.TileQuadPairs(g.dev), g.scaleCap > 0
}

// composedLanes is the subgroup the composer forms for: the device's lanes,
// or Config.ComposedLanes where that narrows them to a power of two they
// hold whole.
func (g *devTier) composedLanes() (int, error) {
	own, n := g.pickLanes(), g.Config.ComposedLanes
	switch {
	case n == 0:
		return own, nil
	case n < 0 || n&(n-1) != 0 || n > own:
		return 0, fmt.Errorf("a composed subgroup of %d lanes on a device that guarantees %d: the forms need a power of two it holds whole", n, own)
	}
	return n, nil
}

// compilePart compiles what the composer formed for sl at a step of rows.
func (g *devTier) compilePart(sl *composedPart, codes []composer.Code, rows int) (*partForm, error) {
	gr := sl.graph
	f := &partForm{kerns: &g.kerns}
	io := map[graph.ValueID]partArg{}
	for i, v := range gr.In {
		io[v] = partArg{kind: partIn, i: i}
	}
	for i, v := range gr.Out {
		io[v] = partArg{kind: partOut, i: i}
		f.width = append(f.width, rows*gr.Values[v].Width)
	}
	vals := map[graph.ValueID]int{}
	own := map[composer.Operand]int{}
	buf := func(n int, words []uint32) int {
		f.own = append(f.own, partBuf{n: max(n, 4), words: words})
		return len(f.own) - 1
	}
	// A scratch binding no kernel reads or writes -- a sum a pass carried in
	// registers, still a parameter -- is bound to a word: at a prompt's rows
	// the sub-block dots alone are gigabytes. So is a value no kernel reads or
	// writes: one a pass recomputes where it is read (a softcapped head's
	// doubled sigmoid, a row of logits wide at every row).
	live := map[composer.Operand]bool{}
	liveVal := map[graph.ValueID]bool{}
	for _, c := range codes {
		for _, bd := range c.Binds {
			if bd.Read || bd.Writes {
				live[bd.Operand] = true
				if bd.Operand.Kind == composer.OperandValue {
					liveVal[bd.Operand.Value] = true
				}
			}
		}
	}
	for _, c := range codes {
		if c.GPU == nil {
			return nil, fmt.Errorf("%s has no GPU code", c.Name)
		}
	}
	kerns, err := g.compileCodes(codes)
	if err != nil {
		return nil, err
	}
	for ci, c := range codes {
		if slices.Contains(c.Passes, "spread") {
			g.Stats.ComposedSpread++
		}
		geom := composer.Code{Groups: c.Groups, Live: c.Live, LiveUnits: c.LiveUnits, LiveInner: c.LiveInner,
			LiveGroup: c.LiveGroup, Work: c.Work, Band: c.Band, Cut: c.Cut, Keys: c.Keys, Parts: c.Parts}
		f.codes = append(f.codes, partCode{k: kerns[ci], groups: c.Groups, width: c.GPU.Group[0], geom: geom,
			matrix: slices.Contains(c.Passes, "matrix") && slices.ContainsFunc(c.GPU.Ops, func(o ir.Op) bool { return o.Kind == ir.OpTileMMA || o.Kind == ir.OpMMA }),
			attend: slices.Contains(c.Passes, "flash"), split: c.Keys.Past > 0, whole: c.Keys.Upto > 0, sweep: c.Sweep})
		var args []partArg
		for _, bd := range c.Binds {
			o := bd.Operand
			switch {
			case o.Kind == composer.OperandValue:
				if a, ok := io[o.Value]; ok {
					args = append(args, a)
					continue
				}
				// Sized by its rows and by the widest binding of it: a code
				// may reach past the rows' width (the CPU sizes it so too).
				i, ok := vals[o.Value]
				if !ok {
					n := 4 * rows * gr.Values[o.Value].Width
					if !liveVal[o.Value] {
						n = 4
					}
					i = buf(n, nil)
					vals[o.Value] = i
				}
				if liveVal[o.Value] {
					f.own[i].n = max(f.own[i].n, int(bd.Bytes))
				}
				args = append(args, partArg{kind: partOwn, i: i})
			case o.Kind == composer.OperandWeight && o.Region >= 0 && o.Region < 3:
				args = append(args, partArg{kind: partWeight, role: o.Role, region: o.Region, from: o.Instance})
			case o.Kind == composer.OperandVector:
				args = append(args, partArg{kind: partVector, role: o.Role})
			case o.Kind == composer.OperandTable && o.Table == composer.TableCut:
				args = append(args, partArg{kind: partCut})
			case o.Kind == composer.OperandTable && sl.tables[o.Key()] != nil:
				args = append(args, partArg{kind: partTable, table: o.Key()})
			case o.Kind == composer.OperandTable && o.Table == composer.TableExperts && sl.paged != nil:
				// The banks' page table, the form's own: written each step
				// before the codes that read it run (cutRun).
				i, ok := own[o]
				if !ok {
					i = buf(4, nil)
					own[o] = i
				}
				f.own[i].n = max(f.own[i].n, int(bd.Bytes))
				args = append(args, partArg{kind: partOwn, i: i})
			case bd.Words != nil || o.Kind == composer.OperandScratch:
				// Sized by the widest binding of the operand: a later code
				// may reach further into it than the first.
				n := int(max(bd.Bytes, 4*int64(len(bd.Words))))
				if bd.Words == nil && !live[o] {
					n = 4
				}
				i, ok := own[o]
				if !ok {
					i = buf(n, bd.Words)
					own[o] = i
				}
				f.own[i].n = max(f.own[i].n, n)
				args = append(args, partArg{kind: partOwn, i: i})
			default:
				for _, k := range kerns[ci+1:] {
					g.kerns.release(k)
				}
				f.close()
				return nil, fmt.Errorf("%s binds %+v, which the part's call site does not provide", c.Name, o)
			}
		}
		for j, bd := range c.Binds {
			args[j].read, args[j].writes = bd.Read, bd.Writes
		}
		f.args = append(f.args, args)
	}
	if sl.paged != nil {
		if err := f.pagedHalves(gr, vals, own, rows); err != nil {
			f.close()
			return nil, err
		}
	}
	if err := f.rowHalves(gr, sl.tableRoles(), vals, rows); err != nil {
		f.close()
		return nil, err
	}
	if sl.history.Passes {
		if err := f.passSweeps(); err != nil {
			f.close()
			return nil, err
		}
	}
	f.share(sl.paged != nil, rows)
	return f, nil
}

// passSweeps finds the sweeps a form over a history read in passes runs,
// each its codes once a pass: a run of codes the composer marks a pass's
// (composer.Code.Sweep), reading the pass's keys and folding a running
// partial, an attention's or a selection's block scores. A code outside --
// a front fused with the row's own append, an entry pooled from the newest
// rows, a selection's ranking -- runs once. A pass writes none of the call's
// buffers, no table but the pools and the partial it folds, and no buffer a
// code of the pass reads before.
func (f *partForm) passSweeps() error {
	f.sweeps = f.sweeps[:0]
	for ci := 0; ci < len(f.codes); ci++ {
		if !f.codes[ci].sweep {
			continue
		}
		sw := passSweep{lo: ci}
		for ; ci < len(f.codes) && f.codes[ci].sweep; ci++ {
			for _, a := range f.args[ci] {
				if a.kind == partTable && a.writes && (a.table.Table == composer.TableRunOut || a.table.Table == composer.TableSelOut) {
					sw.folds = a.table.Table
				}
			}
		}
		sw.hi = ci
		if sw.folds == composer.TableNone {
			return fmt.Errorf("a form over a history read in passes with no pass between codes %d and %d", sw.lo, sw.hi)
		}
		f.sweeps = append(f.sweeps, sw)
	}
	if len(f.sweeps) == 0 {
		return fmt.Errorf("a form over a history read in passes with no pass between codes %d and %d", -1, -1)
	}
	for _, sw := range f.sweeps {
		read := map[int]bool{}
		for ci := sw.lo; ci < sw.hi; ci++ {
			for _, a := range f.args[ci] {
				if a.kind == partOwn && a.read {
					read[a.i] = true
				}
			}
			for _, a := range f.args[ci] {
				switch {
				case !a.writes:
				case a.kind == partIn || a.kind == partOut,
					a.kind == partTable && a.table.Table != sw.folds && a.table.Table != composer.TableKeys && a.table.Table != composer.TableValues,
					a.kind == partOwn && read[a.i]:
					return fmt.Errorf("the composer's kernel %d of a pass writes what a pass cannot run again over", ci)
				}
			}
		}
	}
	return nil
}

// share lays the form's own buffers out on fewer device buffers
// (partForm.slot, phys), as the tier's own scratch reuses its buffers
// block after block: a buffer whose first code writes it without reading
// it, live from that code to the last that binds it, takes a buffer one
// whose last code ran before its first gave up. The codes run in order on
// one stream, so the earlier holder is done with it. A constant, a buffer
// first read (it carries what an earlier call left), and a paged form's
// selection and page table, which the host reads and writes between its
// halves, keep buffers of their own. A binding that neither reads nor
// writes a buffer, a parameter its code never touches, is no use of it.
// A buffer a split's codes launched ahead of the host read from before
// its cut is live across them (aheadEnd): a step the host hands back runs
// them again over it. Callers form f outside any step.
func (f *partForm) share(paged bool, rows int) {
	n := len(f.own)
	first, last := make([]int, n), make([]int, n)
	fresh := make([]bool, n)
	for i := range first {
		first[i] = -1
	}
	for ci, args := range f.args {
		for _, a := range args {
			if a.kind != partOwn || !a.read && !a.writes {
				continue
			}
			if first[a.i] < 0 {
				first[a.i], fresh[a.i] = ci, true
			}
			if first[a.i] == ci && (a.read || !a.writes) {
				fresh[a.i] = false
			}
			last[a.i] = ci
		}
	}
	// A pass runs again over what was written before it.
	for i := range last {
		for _, sw := range f.sweeps {
			if first[i] >= 0 && first[i] < sw.lo && last[i] >= sw.lo {
				last[i] = max(last[i], sw.hi-1)
			}
		}
	}
	f.aheadTo = f.aheadTo[:0]
	for at := 0; f.splits && at <= max(rows, 1); at++ {
		cut := f.cutAt(f.splitAt, at)
		end := f.aheadEnd(cut, at, first, fresh)
		f.aheadTo = append(f.aheadTo, end)
		for i := range last {
			if cut >= 0 && first[i] >= 0 && first[i] < cut && last[i] >= cut {
				last[i] = max(last[i], end-1)
			}
		}
	}
	f.slot = make([]int, n)
	f.phys = f.phys[:0]
	var free []int // the end code of each shared buffer, by its index in phys
	order := make([]int, 0, n)
	for i, b := range f.own {
		pinned := b.words != nil || !fresh[i] || paged && (i == f.sel || i == f.table)
		if pinned {
			f.slot[i] = len(f.phys)
			f.phys = append(f.phys, b)
			free = append(free, len(f.codes))
			continue
		}
		order = append(order, i)
	}
	slices.SortStableFunc(order, func(a, b int) int { return first[a] - first[b] })
	for _, i := range order {
		need, at := f.own[i].n, -1
		for p, end := range free {
			if f.phys[p].words != nil || end >= first[i] || end == len(f.codes) {
				continue
			}
			// The narrowest that holds it, else the widest, grown.
			switch {
			case at < 0:
				at = p
			case f.phys[p].n >= need && (f.phys[at].n < need || f.phys[p].n < f.phys[at].n):
				at = p
			case f.phys[at].n < need && f.phys[p].n > f.phys[at].n:
				at = p
			}
		}
		if at < 0 {
			at = len(f.phys)
			f.phys = append(f.phys, partBuf{})
			free = append(free, 0)
		}
		f.phys[at].n = max(f.phys[at].n, need)
		free[at] = last[i]
		f.slot[i] = at
	}
	// The passing buffers numbered widest first, so a scratch's arena of
	// every form's (partArena) holds each form's widest in one buffer.
	f.arenaAt = make([]int, len(f.phys))
	var pass []int
	for p, end := range free {
		f.arenaAt[p] = -1
		if end != len(f.codes) {
			pass = append(pass, p)
		}
	}
	slices.SortStableFunc(pass, func(a, b int) int { return f.phys[b].n - f.phys[a].n })
	for j, p := range pass {
		f.arenaAt[p] = j
	}
}

// partArena is a scratch's buffers the prompt instances of every form at
// its rows lay their passing buffers on (partForm.arenaAt): buffer j holds
// the widest j-th of any form's. A prompt chunk runs its blocks one after
// another on one stream, and a passing buffer holds nothing from one code
// run to the next call, so the forms share them as one form's buffers
// share them (share).
type partArena struct {
	bufs []backend.Buf
	n    []int
}

// grow widens the arena to hold form f's passing buffers, charging what it
// adds, and binds every instance of bs (in among them) whose buffers moved.
// A buffer is freed before its wider one is made: it holds nothing between
// calls, and the growth is what the room was found for (needs), not the old
// and the new side by side. A wider one the card refuses is made again at
// the old size. Callers hold g.mu, outside any submission.
func (g *devTier) growArena(bs *blockScratch, f *partForm, in *partInst) error {
	if bs.arena == nil {
		bs.arena = &partArena{}
	}
	ar, moved := bs.arena, false
	for p, j := range f.arenaAt {
		if j < 0 {
			continue
		}
		for len(ar.bufs) <= j {
			ar.bufs, ar.n = append(ar.bufs, nil), append(ar.n, 0)
		}
		need := f.phys[p].n
		if ar.n[j] >= need {
			continue
		}
		if ar.bufs[j] != nil {
			ar.bufs[j].Free()
		}
		d, err := g.alloc(need)
		if err != nil {
			if ar.bufs[j] == nil {
				return err
			}
			var again error
			if ar.bufs[j], again = g.alloc(ar.n[j]); again != nil {
				g.loseArenaBuf(bs, j)
				return err
			}
			g.poisonBuf(ar.bufs[j], ar.n[j])
			bindArena(bs, ar)
			return err
		}
		g.poisonBuf(d, need)
		add := uint64(need - ar.n[j])
		ar.bufs[j], ar.n[j] = d, need
		g.charge(add)
		g.instBytes += add
		g.arenaBytes += add
		moved = true
	}
	bindArenaOf(f, in, ar)
	if moved {
		bindArena(bs, ar)
	}
	return nil
}

// bindArenaOf binds instance in of form f to arena ar's buffers.
func bindArenaOf(f *partForm, in *partInst, ar *partArena) {
	for i, p := range f.slot {
		if j := f.arenaAt[p]; j >= 0 {
			in.bufs[i] = ar.bufs[j]
		}
	}
}

// bindArena binds every prompt instance of bs to its arena's buffers.
func bindArena(bs *blockScratch, ar *partArena) {
	for pf, pi := range bs.prompt {
		bindArenaOf(pf, pi, ar)
	}
}

// loseArenaBuf is arena buffer j freed and not made again: the card
// refused even its old size. What it charged goes back, and the prompt
// instances laid on it go, a later prompt forming them again. Callers hold
// g.mu.
func (g *devTier) loseArenaBuf(bs *blockScratch, j int) {
	ar := bs.arena
	n := uint64(ar.n[j])
	ar.bufs[j], ar.n[j] = nil, 0
	g.refund(n)
	g.instBytes -= n
	g.arenaBytes -= n
	for pf := range bs.prompt {
		g.dropPromptInst(bs, pf)
	}
}

// needs is what the arena must add to hold form f's passing buffers, each
// priced by foot (the card's footprint of a buffer of that many bytes).
func (ar *partArena) needs(f *partForm, foot func(int) uint64) uint64 {
	var n uint64
	for p, j := range f.arenaAt {
		if j < 0 {
			continue
		}
		have := 0
		if ar != nil && j < len(ar.n) {
			have = ar.n[j]
		}
		if want := f.phys[p].n; want > have {
			add := foot(want)
			if have > 0 {
				add -= min(add, foot(have))
			}
			n += add
		}
	}
	return n
}

// free frees the arena's buffers and reports what they charged.
func (ar *partArena) free() uint64 {
	if ar == nil {
		return 0
	}
	var n uint64
	for j, b := range ar.bufs {
		if b != nil {
			b.Free()
			n += uint64(ar.n[j])
		}
	}
	ar.bufs, ar.n = nil, nil
	return n
}

// tableKey is the step's table t, its one instance.
func tableKey(t composer.Table) composer.TableKey { return composer.TableKey{Table: t} }

// pagedHalves finds where a form over banks in pages is cut (partForm.split):
// at its first code that binds a bank, with the selection those codes read
// written by a code before it, and the page table read after it alone.
func (f *partForm) pagedHalves(gr *graph.Graph, vals map[graph.ValueID]int, own map[composer.Operand]int, rows int) error {
	f.split, f.sel, f.table = -1, -1, -1
	for _, o := range gr.Ops {
		if o.Kind == graph.OpExpertMatVec && len(o.In) == 2 && len(o.Weight) > 0 && jlm.ExpertBank(o.Weight[0].Role) {
			i, ok := vals[o.In[1]]
			switch {
			case !ok:
				return fmt.Errorf("the selection of a bank in pages is not one of the form's own values")
			case f.sel >= 0 && f.sel != i:
				return fmt.Errorf("the banks in pages read two selections")
			}
			f.sel, f.selN = i, rows*gr.Values[o.In[1]].Width
		}
	}
	for o, i := range own {
		if o.Kind == composer.OperandTable && o.Table == composer.TableExperts {
			f.table = i
		}
	}
	f.splitAt = f.splitAt[:0]
	for ci, args := range f.args {
		if slices.ContainsFunc(args, func(a partArg) bool {
			return a.kind == partWeight && jlm.ExpertBank(a.role) || a.kind == partOwn && a.i == f.table
		}) {
			f.splitAt = append(f.splitAt, ci)
		}
	}
	if len(f.splitAt) > 0 {
		f.split = f.splitAt[0]
	}
	if f.sel < 0 || f.table < 0 || f.split <= 0 {
		return fmt.Errorf("a form over banks in pages with no selection, table or code before its banks (%d, %d, %d)", f.sel, f.table, f.split)
	}
	// At every call's rows, the codes it launches write the selection
	// before the first of them that reads the bank.
	for at := 0; at <= max(rows, 1); at++ {
		cut := f.cutAt(f.splitAt, at)
		if cut < 0 {
			continue
		}
		written := false
		for ci, args := range f.args[:cut] {
			written = written || f.codes[ci].geom.RunsAtSome(at) && slices.ContainsFunc(args, func(a partArg) bool {
				return a.kind == partOwn && a.i == f.sel && a.writes
			})
		}
		if !written {
			return fmt.Errorf("the selection of a bank in pages is written by no code a call of %d rows launches before the codes that read the bank", at)
		}
	}
	f.splitOuts(gr, vals, rows)
	return nil
}

// cutAt is the first of the codes cuts a call of at rows launches, -1 for
// none: a form's codes may alternate by rows (composer.Band), and a cut
// before a code the call does not launch is taken before the codes it does
// launch have written what the cut reads back.
func (f *partForm) cutAt(cuts []int, at int) int {
	for _, ci := range cuts {
		if f.codes[ci].geom.RunsAtSome(at) {
			return ci
		}
	}
	return -1
}

// aheadEnd is one past the last code a call of at rows launches past its
// split's cut before the host runs its share, -1 for none: those before
// the first that reads the share, and short of one writing an input, an
// output or an own buffer a code before the cut bound or that its first
// binding reads. A step whose host made another selection runs its codes
// from the cut again, the ones launched ahead among them, so what those
// write must be what they write again, over what the cut's codes read.
func (f *partForm) aheadEnd(cut, at int, first []int, fresh []bool) int {
	if cut < 0 {
		return -1
	}
	for ci := cut; ci < len(f.codes); ci++ {
		if !f.codes[ci].geom.RunsAtSome(at) {
			continue
		}
		if slices.Contains(f.shareAt, ci) {
			return ci
		}
		for _, a := range f.args[ci] {
			if a.writes && (a.kind != partOwn || first[a.i] < cut || !fresh[a.i]) {
				return ci
			}
		}
	}
	return -1
}

// splitOuts finds what a form over banks in pages reads back to split a
// step by where its pages are (partForm.splits): what the routed experts
// read, each its own buffer written before split and holding every row,
// the selection written by no code after it, and the split's input
// (graph.SplitAdd) read by no code before it, so that a split step binds
// its own rows of it for the codes after. A form without them fills every
// miss.
func (f *partForm) splitOuts(gr *graph.Graph, vals map[graph.ValueID]int, rows int) {
	f.splits, f.hin, f.hinW, f.shareAt, f.splitRows = false, nil, nil, f.shareAt[:0], f.splitRows[:0]
	at, _, _ := splitShareOf(gr)
	in, _, err := graph.RoutedInputs(gr)
	if err != nil || at < 0 {
		return
	}
	writes := func(i int, args [][]partArg) bool {
		for _, as := range args {
			for _, a := range as {
				if a.kind == partOwn && a.i == i && a.writes {
					return true
				}
			}
		}
		return false
	}
	pre, post := f.args[:f.split], f.args[f.split:]
	if writes(f.sel, post) {
		return
	}
	for _, as := range pre {
		for _, a := range as {
			if a.kind == partIn && a.i == at {
				return
			}
		}
	}
	var hin, hinW []int
	for _, v := range in {
		i, ok := vals[v]
		n := gr.Values[v].Width
		if !ok || !writes(i, pre) || f.own[i].n < 4*n*max(rows, 1) {
			return
		}
		hin, hinW = append(hin, i), append(hinW, n)
	}
	for ci, as := range post {
		if slices.ContainsFunc(as, func(a partArg) bool { return a.kind == partIn && a.i == at }) {
			f.shareAt = append(f.shareAt, f.split+ci)
		}
	}
	for n := 0; n <= max(rows, 1); n++ {
		f.splitRows = append(f.splitRows, f.splitsAt(n, at, hin))
	}
	f.splits, f.hin, f.hinW = true, hin, hinW
}

// splitsAt says a call of n rows splits: of the codes it launches, those
// before its banks' cut (cutAt) write every buffer the routed experts read
// (hin) and read no share (input share), and none after it writes the
// selection. A form whose codes alternate by a call's rows (composer.Band)
// cuts a prompt's call at a later code than a decode step's.
func (f *partForm) splitsAt(n, share int, hin []int) bool {
	cut := f.cutAt(f.splitAt, n)
	if cut < 0 {
		return false
	}
	wrote := 0
	for ci, as := range f.args {
		if !f.codes[ci].geom.RunsAtSome(n) {
			continue
		}
		for _, a := range as {
			switch {
			case ci < cut && a.kind == partIn && a.i == share:
				return false
			case ci >= cut && a.kind == partOwn && a.i == f.sel && a.writes:
				return false
			}
		}
	}
	for _, i := range hin {
		for ci, as := range f.args[:cut] {
			if f.codes[ci].geom.RunsAtSome(n) && slices.ContainsFunc(as, func(a partArg) bool { return a.kind == partOwn && a.i == i && a.writes }) {
				wrote++
				break
			}
		}
	}
	return wrote == len(hin)
}

// splitShareOf is the input graph gr's split adds (layer.share): its index
// among gr's inputs, its mask's width and its whole width a row, -1 for
// none.
func splitShareOf(gr *graph.Graph) (at, k, w int) {
	v, k, sum := graph.SplitInput(gr)
	if v < 0 || k <= 0 || sum <= 0 {
		return -1, 0, 0
	}
	return len(gr.In) - 1, k, k + sum
}

// instance is a lane's instance of form f: its own buffers, poisoned where
// the tier's scratch is (WithPoisonScratch) so that a kernel reading what no
// kernel wrote shows, its constants written, and charged to the device's
// budget like a block's weights -- one the budget cannot hold is refused,
// a partRoomError. Outside a submission the room is made as for state
// (stateHold): the pools' free pages first, then a streamed block paged out.
// Callers hold g.mu.
func (g *devTier) instance(f *partForm) (*partInst, error) { return g.instanceOn(f, nil) }

// instanceOn is instance for a prompt instance of scratch bs, its passing
// buffers laid on bs's arena (partArena), or with bs nil every buffer its
// own.
func (g *devTier) instanceOn(f *partForm, bs *blockScratch) (*partInst, error) {
	// Admitted at what the card spends, the driver's page rounding included,
	// as a block's weights are: an instance admitted at its bytes put the card
	// past its budget by the rounding of its small buffers.
	var n, foot, grow uint64
	for p, b := range f.phys {
		if bs == nil || f.arenaAt[p] < 0 {
			n += uint64(b.n)
			foot += g.footprint(b.n)
		}
	}
	if bs != nil {
		grow = bs.arena.needs(f, g.footprint)
	}
	// Room alone counts a paged-in block as space; a streaming device keeps
	// the slots its streamed blocks page through (keepsSlot).
	if need := foot + grow; need > 0 {
		// An optional form takes the room the blocks leave, and leaves what
		// their histories grow into (spaceRoom): it makes none.
		if g.optional && !g.room(need+g.spaceRoom()) {
			return nil, partRoomError{need}
		}
		before, held := g.roomHold(need)
		if held && !g.keepsSlot(need) {
			g.unclaim(before)
			held = false
		}
		if !held && !g.inSub && !g.prologueHeld && !g.optional {
			var why error
			before, why = g.stateHold(need, nil)
			held = why == nil
		}
		if !held {
			return nil, partRoomError{need}
		}
		defer g.unclaim(before)
	}
	in := &partInst{}
	at := make([]backend.Buf, len(f.phys))
	for p, b := range f.phys {
		if bs != nil && f.arenaAt[p] >= 0 {
			continue
		}
		d, err := g.alloc(b.n)
		if err != nil {
			// A driver's refusal inside the budget is no room either.
			in.free()
			return nil, partRoomError{foot + grow}
		}
		g.poisonBuf(d, b.n)
		in.phys = append(in.phys, d)
		at[p] = d
		if b.words != nil {
			if err := d.Write(u32b(b.words)); err != nil {
				in.free()
				return nil, err
			}
		}
	}
	in.bufs = make([]backend.Buf, len(f.own))
	for i, p := range f.slot {
		in.bufs[i] = at[p]
	}
	if bs != nil {
		if err := g.growArena(bs, f, in); err != nil {
			in.free()
			return nil, partRoomError{foot + grow}
		}
	}
	in.bytes = n
	g.charge(n)
	g.instBytes += n
	return in, nil
}

// partRoomError is an instance the device's budget does not hold: a decline
// for room, which a move can answer, never a build failure.
type partRoomError struct{ need uint64 }

func (e partRoomError) Error() string {
	return fmt.Sprintf("its buffers need %d bytes, which the device's budget does not hold", e.need)
}

// launchArgs is an argument list for each of f's kernels, bound again every
// step.
func (f *partForm) launchArgs() [][]backend.Buf {
	out := make([][]backend.Buf, len(f.args))
	for i, args := range f.args {
		out[i] = make([]backend.Buf, len(args))
	}
	return out
}

// free frees an instance's buffers; what they charged is the caller's to
// give back.
func (in *partInst) free() {
	for _, b := range in.phys {
		b.Free()
	}
	in.phys, in.bufs = nil, nil
}

// launch binds the form's kernels to the caller's inputs and outputs, the
// lane's instance inst and the part's weights, vectors and tables, and
// launches them in order: how many of them were formed on the matrix unit.
func (sv *servedPart) launch(lc *launcher, inst *partInst, in, out []backend.Buf) (unitLaunches, error) {
	return sv.launchCodes(lc, inst, in, out, 0, len(sv.f.codes))
}

// unitLaunches is the launches of a form's kernels on the matrix unit: of
// its matrices, of its attentions, and of those its split's and its whole
// form's where it has both; and the workgroups launched of splits whose
// partitions follow the call's history (composer.Partitions).
type unitLaunches struct{ matrix, attend, split, whole, parts int }

func (u *unitLaunches) add(m unitLaunches) {
	u.matrix, u.attend, u.split, u.whole = u.matrix+m.matrix, u.attend+m.attend, u.split+m.split, u.whole+m.whole
	u.parts += m.parts
}

// bindCode binds code i of the form to the caller's inputs and outputs, the
// lane's instance and the part's weights, vectors and tables, into the
// code's argument list. run is false where the code does not run at this
// call's rows.
func (sv *servedPart) bindCode(inst *partInst, in, out []backend.Buf, i int) (bufs []backend.Buf, groups int, run bool, err error) {
	f, sl := sv.f, &sv.sl
	at := sv.rows
	if sv.form > at {
		at = sv.form
	}
	fc := &f.codes[i]
	if !fc.geom.Runs(at, sv.keys) {
		return nil, 0, false, nil
	}
	bufs = sv.args[i]
	for j, a := range f.args[i] {
		var b backend.Buf
		switch a.kind {
		case partOwn:
			b = inst.bufs[a.i]
		case partIn:
			b = in[a.i]
		case partOut:
			b = out[a.i]
		case partVector:
			b = sl.vectors[a.role]
		case partTable:
			b = sl.tables[a.table]
		case partCut:
			b = sl.tables[tableKey(composer.TableCall)]
			if sv.form > sv.rows {
				b = sv.formCalls
			}
		case partWeight:
			r := sl.weights[a.role]
			if t := rowTableOf(sl.rowTabs, a.role); t != nil {
				r = t.at(a.from)
			}
			if r != nil {
				b = [3]backend.Buf{r.qs, r.d, r.sc}[a.region]
			}
		}
		if b == nil {
			return nil, 0, false, fmt.Errorf("the composer's kernel %d (%s) reads %s, which the call site does not hold", i, fc.geom.Name, a.what())
		}
		bufs[j] = b
	}
	groups = fc.groups
	if sv.rows > 0 {
		groups = fc.geom.LiveGroupsFormed(sv.rows, at)
	}
	if len(fc.geom.Parts.Count) > 0 {
		groups = fc.geom.Parts.Launch(groups, sv.keys)
	}
	return bufs, groups, true, nil
}

// counted adds to m the launch of code fc at groups.
func (m *unitLaunches) counted(fc *partCode, groups int) {
	if len(fc.geom.Parts.Count) > 0 {
		m.parts += groups
	}
	if fc.matrix {
		m.matrix++
	}
	if fc.attend {
		m.attend++
	}
	if fc.split {
		m.split++
	}
	if fc.whole {
		m.whole++
	}
}

// launchCodes is launch of the form's codes [lo, hi).
func (sv *servedPart) launchCodes(lc *launcher, inst *partInst, in, out []backend.Buf, lo, hi int) (unitLaunches, error) {
	var matrix unitLaunches
	for i := lo; i < hi; i++ {
		bufs, groups, run, err := sv.bindCode(inst, in, out, i)
		if err != nil {
			return matrix, err
		}
		if !run {
			continue
		}
		fc := &sv.f.codes[i]
		if err := lc.issue(fc.k, groups, fc.width, bufs...); err != nil {
			return matrix, err
		}
		matrix.counted(fc, groups)
	}
	return matrix, nil
}

// compileCodes is each code's GPU kernel: one the device holds already
// (kernCache) taken, the rest compiled once each, side by side on as many
// goroutines as the process runs threads where the device's compiles run
// beside each other (backend.ConcurrentCompiler), else one after another. On
// an error it lets go of what it took and compiled.
func (g *devTier) compileCodes(codes []composer.Code) ([]backend.Kernel, error) {
	keys, err := kernelKeys(codes)
	if err != nil {
		return nil, err
	}
	kerns := make([]backend.Kernel, len(codes))
	errs := make([]error, len(codes))
	same := make([]int, len(codes))
	c := &g.kerns
	todo := c.findCodes(codes, keys, kerns, same)
	workers := 1
	if cc, ok := g.dev.(backend.ConcurrentCompiler); ok && cc.ConcurrentCompile() {
		workers = min(runtime.GOMAXPROCS(0), len(todo))
	}
	if workers <= 1 {
		for _, i := range todo {
			if kerns[i], errs[i] = g.compile(codes[i].GPU); errs[i] != nil {
				break
			}
		}
	} else {
		var wg sync.WaitGroup
		for w := range workers {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for t := w; t < len(todo); t += workers {
					i := todo[t]
					kerns[i], errs[i] = g.compile(codes[i].GPU)
				}
			}()
		}
		wg.Wait()
	}
	for _, i := range todo {
		if errs[i] == nil {
			continue
		}
		for _, j := range todo {
			if kerns[j] != nil {
				kerns[j].Close()
				kerns[j] = nil
			}
		}
		for j, k := range kerns {
			if k != nil && same[j] == j {
				c.release(k)
			}
		}
		return nil, fmt.Errorf("compiling %s: %w", codes[i].Name, errs[i])
	}
	g.KernelsShared += len(codes) - len(todo)
	c.holdCodes(codes, keys, kerns, same, todo)
	return kerns, nil
}

// findCodes takes into kerns each of codes the cache holds, for a caller
// not holding c.mu; of the rest, one of each kernel is to compile (todo),
// and same names the code each one's equal in codes is.
func (c *kernCache) findCodes(codes []composer.Code, keys []uint64, kerns []backend.Kernel, same []int) (todo []int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for i, cd := range codes {
		same[i] = i
		if kerns[i] = c.find(keys[i], cd.GPU); kerns[i] != nil {
			continue
		}
		for _, j := range todo {
			if keys[j] == keys[i] && reflect.DeepEqual(codes[j].GPU, cd.GPU) {
				same[i] = j
				break
			}
		}
		if same[i] == i {
			todo = append(todo, i)
		}
	}
	return todo
}

// holdCodes keys the kernels compiled for todo in the cache, and hands
// each of their equals (same) the one held, for a caller not holding c.mu.
func (c *kernCache) holdCodes(codes []composer.Code, keys []uint64, kerns []backend.Kernel, same, todo []int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, i := range todo {
		kerns[i] = c.hold(keys[i], codes[i].GPU, kerns[i])
	}
	for i, j := range same {
		if j != i {
			kerns[i] = c.find(keys[j], codes[j].GPU)
		}
	}
}

func (f *partForm) close() {
	for _, c := range f.codes {
		f.kerns.release(c.k)
	}
	f.codes = nil
}

// clone is a copy of the part whose bindings, bound again every step, are
// its own.
func (sl composedPart) clone() composedPart {
	sl.weights, sl.vectors, sl.tables = maps.Clone(sl.weights), maps.Clone(sl.vectors), maps.Clone(sl.tables)
	return sl
}

// dropPart frees a lane's served part sv: its instance, whose bytes go back
// to the budget, and its form where no part launches it any more, with every
// lane's prompt instances of it. Callers hold g.mu, with no submission
// running.
func (g *devTier) dropPart(sv *servedPart) {
	if sv == nil {
		return
	}
	if in := sv.inst; in != nil {
		in.free()
		g.refund(in.bytes)
		g.instBytes -= in.bytes
		in.bytes = 0
	}
	if sv.f.refs--; sv.f.refs == 0 {
		// A form over passes keeps the decode scratch's instance in its
		// prompt map too (streamServed at one row); a split model's sets not
		// in use hold theirs (geoSets).
		g.eachLane(func(l *lane) {
			drop := func(bs *blockScratch, bbs map[int]*blockScratch) {
				if bs != nil {
					g.dropPromptInst(bs, sv.f)
				}
				for _, b := range bbs {
					g.dropPromptInst(b, sv.f)
				}
			}
			drop(l.bs, l.bbs)
			for _, s := range l.geoSets {
				drop(s.bs, s.bbs)
			}
		})
		// The form stays compiled for the next part of its Key, a block
		// coming back among them: code is not paged, and goes with the
		// model (partsClose).
		if g.kb.freeIdleCode {
			delete(g.servedForms, sv.f.key)
			sv.f.close()
		}
	}
}

// promptInst is the lane's instance of prompt form f at bs's rows, made
// where the scratch holds none, nil where the budget does not hold it.
// Callers hold g.mu.
func (g *devTier) promptInst(bs *blockScratch, f *partForm) *partInst {
	if in := bs.prompt[f]; in != nil {
		return in
	}
	in, err := g.instanceOn(f, bs)
	if err != nil {
		g.fail(fmt.Sprintf("the composed prompt block: %v (an instance at %d rows, over passes %v, at a placement %v; "+
			"the lane's decode scratch %v, %d instance(s) held there, clone lane %v)",
			err, bs.rows, len(f.sweeps) > 0, g.prewarming, bs == g.bs, len(bs.prompt), g.lane.clone))
		if _, room := err.(partRoomError); room {
			bs.instNoRoom = true
		}
		return nil
	}
	if bs.prompt == nil {
		bs.prompt = map[*partForm]*partInst{}
	}
	bs.prompt[f] = in
	g.placeGen.Add(1)
	return in
}

// dropPromptInst frees bs's instance of form f and gives its bytes back.
// Callers hold g.mu, with no submission running.
func (g *devTier) dropPromptInst(bs *blockScratch, f *partForm) {
	if in := bs.prompt[f]; in != nil {
		in.free()
		g.refund(in.bytes)
		g.instBytes -= in.bytes
		delete(bs.prompt, f)
		g.placeGen.Add(1)
	}
}

// partsClose frees every lane's served parts and every form: the model's
// code goes with the model, or the device. Callers hold g.mu.
func (g *devTier) partsClose() {
	g.partsDrop()
	for k, f := range g.servedForms {
		f.close()
		delete(g.servedForms, k)
	}
}

// partsDrop frees every lane's served parts, their forms kept compiled.
// Callers hold g.mu.
func (g *devTier) partsDrop() {
	// A page conversion's parts are among them: it goes too, and the next
	// placement forms it again (formConv).
	g.freeConvs()
	g.eachLane(func(l *lane) { g.dropLaneParts(l) })
	if g.everyRows != nil {
		g.everyRows.Free()
		g.everyRows = nil
		g.refund(4)
	}
}

// everyRow is the device's word stating more rows than any form holds: a
// part bound to it runs its form's every row (composer.CallRows).
func (g *devTier) everyRow() (backend.Buf, error) {
	if g.everyRows != nil {
		return g.everyRows, nil
	}
	b, err := g.alloc(4)
	if err != nil {
		return nil, err
	}
	if err := b.Write([]byte{0xff, 0xff, 0xff, 0xff}); err != nil {
		b.Free()
		return nil, err
	}
	g.everyRows = b
	g.charge(4)
	return b, nil
}

// dropLaneParts frees lane l's served parts. Callers hold g.mu, with no
// submission running.
func (g *devTier) dropLaneParts(l *lane) {
	for sk, sv := range l.served {
		delete(l.served, sk)
		g.dropPart(sv)
	}
	clear(l.formErr)
}

// dropServed forgets the served parts of graph gr in every lane, a failed
// one's included, and frees each form no part launches any more: a block's
// parts go with the block, and a block placed again forms them again.
// Callers hold g.mu and drop the graph, so no recording launches what it
// frees.
func (g *devTier) dropServed(gr *graph.Graph) {
	g.eachLane(func(l *lane) {
		for sk, sv := range l.served {
			if sk.graph == gr {
				delete(l.served, sk)
				delete(l.formErr, sk)
				g.dropPart(sv)
			}
		}
	})
}

// dropKey forgets part sk in every lane, as dropServed does its graph's
// parts, and leaves the graph's parts at other keys served.
func (g *devTier) dropKey(sk servedKey) {
	g.eachLane(func(l *lane) {
		if sv, ok := l.served[sk]; ok {
			delete(l.served, sk)
			delete(l.formErr, sk)
			g.dropPart(sv)
		}
	})
}

// cloneParts gives lane nl an instance of every part lane0 serves, on the
// device's forms: a clone's first step forms nothing. Callers hold g.mu.
func (g *devTier) cloneParts(nl *lane) error { return g.spreadParts(g.lane0, nl, nil) }

// spreadParts gives lane nl an instance of each part lane src serves that it
// does not, of graph gr where gr is not nil, on the device's forms: a prompt
// part's instance is its scratch's (promptInst). Callers hold g.mu.
func (g *devTier) spreadParts(src, nl *lane, gr *graph.Graph) error {
	for sk, sv := range src.served {
		if sv == nil || gr != nil && sk.graph != gr {
			continue
		}
		if o := nl.served[sk]; o != nil {
			if o.bare && !sv.bare {
				if err := g.refill(sk, o); err != nil {
					return err
				}
			}
			continue
		}
		var in *partInst
		if ownInst(sk) && !sv.bare {
			var err error
			if in, err = g.instance(sv.f); err != nil {
				return fmt.Errorf("the composed %s: %w", sk.kind, err)
			}
		}
		sv.f.refs++
		if nl.served == nil {
			nl.served = map[servedKey]*servedPart{}
		}
		nl.served[sk] = &servedPart{sl: sv.formed.clone(), formed: sv.formed, f: sv.f, inst: in, args: sv.f.launchArgs(),
			in: make([]backend.Buf, sv.n), out: make([]backend.Buf, sv.m), n: sv.n, m: sv.m, plan: sv.plan, bare: sv.bare, optional: sv.optional}
	}
	return nil
}

// partDecline is why a decode step's or a prompt chunk's composed part is
// not asked for: what the serving conditions leave to the tier's own
// kernels, counted by reason (Stats.Steps).
type partDecline = nn.Decline

const (
	partServes      = nn.DeclineServes
	partCaller      = nn.DeclineCaller
	partNoRoom      = nn.DeclineNoRoom
	partNotFormed   = nn.DeclineNotFormed
	numPartDeclines = nn.NumDeclines
)

// DeclineName is the reason a decline count is kept under, by its index in
// Stats.BlockDeclines or StepDeclines (nn.DeclineName).
func DeclineName(i int) string { return nn.DeclineName(i) }

// ServedPart is how many steps the composer served the parts of k in, and
// how many steps where they serve it was not asked for (Stats.Steps).
func (s Stats) ServedPart(k nn.Parts) (served, declined int) {
	served, why := s.Steps.Of(k)
	for _, n := range why {
		declined += n
	}
	return served, declined
}

// BlockDeclines is the block steps declined, a decode step's, a prompt
// chunk's and a picture's, by reason.
func (s Stats) BlockDeclines() [numPartDeclines]int {
	_, why := s.Steps.Of(nn.ComposedBlock | nn.ComposedPrompt | nn.ComposedNonCausal)
	return why
}

// StepDeclines is the table, sample and input-row steps declined, by reason.
func (s Stats) StepDeclines() [numPartDeclines]int {
	_, why := s.Steps.Of(nn.ComposedTable | nn.ComposedSample | nn.ComposedEmbed | nn.PromptEmbed)
	return why
}

// FormedPart is how many of the parts of k formed at a step rather than
// at a placement (Stats.UnformedAtStepParts).
func (s Stats) FormedPart(k nn.Parts) int {
	n := 0
	for i := range s.UnformedAtStepParts {
		if k&(1<<i) != 0 {
			n += s.UnformedAtStepParts[i]
		}
	}
	return n
}

// AttendPart is how many launches of the parts of k ran an attention formed
// on the device's matrix unit (Stats.AttendLaunches).
func (s Stats) AttendPart(k nn.Parts) int {
	n := 0
	for i := range s.AttendLaunches {
		if k&(1<<i) != 0 {
			n += s.AttendLaunches[i]
		}
	}
	return n
}

// MatrixPart is how many launches of the parts of k ran a kernel formed on
// the device's matrix unit (Stats.MatrixLaunches).
func (s Stats) MatrixPart(k nn.Parts) int {
	n := 0
	for i := range s.MatrixLaunches {
		if k&(1<<i) != 0 {
			n += s.MatrixLaunches[i]
		}
	}
	return n
}

// ReplayedPart is how many steps a recording replayed the parts of k in
// (Stats.PartsReplayed).
func (s Stats) ReplayedPart(k nn.Parts) int {
	n := 0
	for i := range s.PartsReplayed {
		if k&(1<<i) != 0 {
			n += s.PartsReplayed[i]
		}
	}
	return n
}

// servedKey is a served part's shape: the part, its graph, the step's rows,
// a block's key bound, page and history precision, and the head weight's
// format. It names the part so a warm step builds no graph to key it; the
// graph is what the part computes, so the key names it, not a block index.
type servedKey struct {
	kind       nn.Part
	graph      *graph.Graph
	rows       int
	keys, page int
	latent     bool
	pool       composer.Pool
	t          jlm.Type
	// held is the sheets a streamed block holds of its banks in pages, 0
	// where they are whole.
	held int
	// stride is the words between a space's slots its banks are read at,
	// 0 for banks packed back to back (layer.spaceStride).
	stride int
	seqs   int
	stream bool
	// context is the whole history a selecting form over passes ranks.
	context int
	// onRows is a part the rows calls run (rowsState): its instance is
	// theirs (rowsInst), never its own.
	onRows bool
}

// String names the ask: its part, block, rows and what else keys it.
func (sk servedKey) String() string {
	block := -1
	if sk.graph != nil {
		block = sk.graph.Block
	}
	return fmt.Sprintf("%s block %d rows %d keys %d page %d seqs %d held %d stream %v latent %v context %d",
		sk.kind, block, sk.rows, sk.keys, sk.page, sk.seqs, sk.held, sk.stream, sk.latent, sk.context)
}

// servedPart is a served part and its form, with the arguments its launch
// binds, reused every step: its own instance, or for a prompt part none,
// its instance its scratch's (promptInst).
type servedPart struct {
	sl composedPart
	// formed is sl as it formed: a lane's holder rebinds sl's tables every
	// step without g.mu, so a new lane's instance is cloned from this, which
	// nothing writes.
	formed  composedPart
	f       *partForm
	inst    *partInst
	args    [][]backend.Buf
	in, out []backend.Buf
	n, m    int
	// rows, where set, is the call's rows, the word its table states: a
	// launch runs their groups, not its form's every row's.
	rows int
	// keys, where set, is the most history positions a row of the call
	// reads, as its recording's key holds them: a form running another way
	// past some (composer.Code.Keys) launches the way they take.
	keys int
	// form, where set, is the rows of the call whose codes the call runs
	// (nn.FormDevice), and formCalls their word: its codes are chosen and
	// its k cut as that call's, its launches its own rows'.
	form      int
	formCalls backend.Buf
	// plan says the part was formed from its block's plan, the block not
	// placed here (composeCode), and its bindings not yet the block's own
	// (boundAsFormed).
	plan bool
	// bare says the device holds no block or head the part serves: its form
	// is kept and its buffers, its instance and its scratches' prompt
	// instances, are not (bareServed). A placement makes them again (refill).
	bare bool
	// optional says the part is a lever no block needs, formed in the room
	// the blocks leave and the first to give it back (dropOptional).
	optional bool
	// ahead is the codes a split step launches before the host runs its
	// share (splitIn), set by the call taking the split's cut (launchCut).
	ahead aheadRun
}

// aheadRun is a call's codes [lo, hi) past a split's cut that read neither
// the host's share nor its sum (partForm.aheadTo), launched while the host
// runs the misses; ran is where the call goes on from once they were, and m
// what they launched. It holds no pointer: the launcher and the buffers
// reach splitIn as arguments of their own, kept off the heap.
type aheadRun struct {
	lo, hi, ran int
	m           unitLaunches
}

// errServedCold is a served part asked for inside a capture before it
// formed: the capture is abandoned and the step issued unrecorded.
const errServedCold tierError = "tier: a served part forms outside a capture"

// errFormedEarlier marks a part whose form failed at an earlier step
// (servedFor), its error stated once.
const errFormedEarlier tierError = "did not form earlier"

// errFormedAhead marks a part a walk ahead asked the composer for and holds
// nothing of (formAhead).
const errFormedAhead tierError = "asked for ahead"

// formsAhead is a walk asking the composer for its parts' forms ahead of the
// walk that holds them: each on a goroutine of its own, as many at once as
// the process runs.
type formsAhead struct {
	wg   sync.WaitGroup
	slot chan struct{}
	// rowsKey, where rowsAsk is set, is the part over rows the walk asks
	// for next (askRowsForms); rows is each such form made, by that key.
	rowsKey servedKey
	rowsAsk bool
	mu      sync.Mutex
	rows    map[servedKey]rowsForm
}

// rowsForm is a part over rows' form in a composer's cache.
type rowsForm struct {
	r   *composer.Registry
	key composer.Key
}

// form asks r for req's form on a goroutine of its own, once a slot frees.
// What it forms is r's cache's: the walk after finds it there, or its error.
func (a *formsAhead) form(r *composer.Registry, req composer.Request) {
	sk, rows := a.rowsKey, a.rowsAsk
	a.slot <- struct{}{}
	a.wg.Go(func() {
		defer func() { <-a.slot }()
		key, _, err := r.Form(req)
		if !rows || err != nil {
			return
		}
		a.mu.Lock()
		defer a.mu.Unlock()
		if a.rows == nil {
			a.rows = map[servedKey]rowsForm{}
		}
		a.rows[sk] = rowsForm{r: r, key: key}
	})
}

// formAhead runs walk twice: first asking the composer for every part it
// meets side by side and holding nothing, then as itself, each form found
// made. A placement's parts form independently of one another, and forming
// them one at a time inside the walk was most of a card's start. Callers
// hold g.mu.
func (g *devTier) formAhead(walk func()) {
	n0 := g.composerRuns()
	g.askAhead(walk)
	n1 := g.composerRuns()
	walk()
	g.FormedAhead += n1 - n0
	g.FormedInWalk += g.composerRuns() - n1
}

// askAhead runs walk asking the composer for every part it meets side by
// side, holding nothing, and returns once they are formed. Callers hold g.mu.
func (g *devTier) askAhead(walk func()) {
	a := &formsAhead{slot: make(chan struct{}, runtime.GOMAXPROCS(0))}
	// What the walk ahead fails at is asked, not failed: the walk after
	// states it.
	fs := g.failSess()
	last, own := g.LastErr, fs.ownErr()
	g.ahead = a
	walk()
	g.ahead = nil
	g.LastErr = last
	fs.setOwn(own)
	a.wg.Wait()
	if len(a.rows) > 0 && g.rowsAhead == nil {
		g.rowsAhead = map[servedKey]rowsForm{}
	}
	maps.Copy(g.rowsAhead, a.rows)
}

// forgetRowsAhead lets go from the composer's cache each form of a part over
// rows a walk ahead asked for and no PrepRows bound: a part whose block the
// card did not take. Callers hold g.mu.
func (g *devTier) forgetRowsAhead() {
	for sk, f := range g.rowsAhead {
		f.r.Forget(f.key)
		delete(g.rowsAhead, sk)
		g.RowsForgotten++
	}
}

// warmCodes asks the composer for each block of lis from its plan in ps, and
// for the forms of the parts of rows, side by side, as composeCodes does
// without the walk after: a block offered later, and the PrepRows after the
// blocks are placed, find their forms made. The parts go first, so the
// longest forms start soonest.
func (g *devTier) warmCodes(lis []int, ps []*nn.LayerPlan, rows []*nn.RowsPart) {
	if g.kb.noWarm {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	n0 := g.composerRuns()
	g.askAhead(func() {
		g.RowsWarmed += g.askRowsForms(rows)
		for i, li := range lis {
			g.composeCode(li, ps[i])
		}
	})
	g.FormedAhead += g.composerRuns() - n0
	g.FormedWarm += g.composerRuns() - n0
}

// composerRuns is the forms the device's composer made rather than found.
func (g *devTier) composerRuns() int {
	if g.composer == nil {
		return 0
	}
	return int(g.composer.FormedHere())
}

// servedFor is the lane's served part of key sk, built by build on its
// first step and formed through the composer's one keyed cache, its form the
// device's and its instance the lane's. A submission beside other sessions'
// takes the device's lock for the build (subLock); callers otherwise hold
// g.mu.
func (g *devTier) servedFor(sk servedKey, build func() (composedPart, error)) (*servedPart, error) {
	forced := false
	if sv, ok := g.served[sk]; ok && sv != nil && !g.prewarming && !g.capturing && g.stepFormFaulted() {
		g.dropKey(sk)
		forced = true
	}
	if sv, ok := g.served[sk]; ok {
		if sv == nil {
			// Asked again every step: the error stated once, at the failure.
			g.noteFormCause()
			return nil, g.formErr[sk]
		}
		if sv.bare && !g.codeOnly {
			if err := g.refill(sk, sv); err != nil {
				return nil, err
			}
		}
		return sv, nil
	}
	if g.capturing {
		return nil, errServedCold
	}
	if !g.prewarming && !forced {
		g.UnformedAtStep++
		g.UnformedAtStepParts[sk.kind]++
		g.fail(fmt.Sprintf("the composed %s at %d rows was not formed at placement (keys %d, seqs %d, stream %v, held %d, clone lane %v): a step composes nothing",
			sk.kind, sk.rows, sk.keys, sk.seqs, sk.stream, sk.held, g.lane.clone))
		return nil, errors.New(g.LastErr)
	}
	if g.served == nil {
		g.served = map[servedKey]*servedPart{}
	}
	g.served[sk] = nil
	fail := func(err error) error {
		// Room is a decline a later call may not meet: nothing is
		// remembered, and nothing failed to build.
		var room partRoomError
		if errors.As(err, &room) {
			delete(g.served, sk)
			g.fail(err.Error())
			return err
		}
		err = g.buildFailed(err)
		if g.formErr == nil {
			g.formErr = map[servedKey]error{}
		}
		g.formErr[sk] = fmt.Errorf("the composed %s %w: %w", sk.kind, errFormedEarlier, err)
		g.fail(err.Error())
		return err
	}
	defer g.subUnlock(g.subLock())
	if g.servedForms == nil {
		g.servedForms = map[composer.Key]*partForm{}
	}
	if g.composer == nil {
		g.composer = g.newComposer()
	}
	r := g.composer
	if g.ComposedFloat || g.ComposedUnsplit || g.FlashRemainders {
		if g.composerFloat == nil {
			g.composerFloat = g.composer
			if g.ComposedFloat {
				g.composerFloat = g.composerFloat.WithoutInt8(composer.DeviceGPU)
			}
			if g.ComposedUnsplit {
				g.composerFloat = g.composerFloat.WithoutSplits(composer.DeviceGPU)
			}
			if g.FlashRemainders {
				g.composerFloat = g.composerFloat.WithRemainders(composer.DeviceGPU)
			}
		}
		r = g.composerFloat
	}
	sl, err := build()
	if err != nil {
		if g.ahead != nil {
			delete(g.served, sk)
			return nil, errFormedAhead
		}
		return nil, fail(err)
	}
	// A pass's attention leaves its maximum, sum and weighted values for the
	// fold (composer.Registry.ForPasses).
	if sl.history.Passes {
		i := 0
		if r != g.composer {
			i = 1
		}
		if g.composerPasses[i] == nil {
			g.composerPasses[i] = r.ForPasses(composer.DeviceGPU)
		}
		r = g.composerPasses[i]
	}
	if g.ahead != nil {
		delete(g.served, sk)
		if req, err := g.partRequest(r, &sl, sk.rows); err == nil {
			g.ahead.form(r, req)
		}
		return nil, errFormedAhead
	}
	// A form of several rows reads the rows it runs from the call's word: a
	// part whose call states none runs its form's every row.
	if _, ok := sl.tables[tableKey(composer.TableCall)]; !ok {
		every, err := g.everyRow()
		if err != nil {
			return nil, fail(err)
		}
		if sl.tables == nil {
			sl.tables = map[composer.TableKey]backend.Buf{}
		}
		sl.tables[tableKey(composer.TableCall)] = every
	}
	t0 := time.Now()
	var key composer.Key
	var f *partForm
	for {
		var codes []composer.Code
		if key, codes, err = g.askPart(r, &sl, sk.rows); err != nil {
			return nil, fail(fmt.Errorf("the composed %s: %w", sk.kind, err))
		}
		g.FormAsks++
		if sk.graph != nil {
			g.AskedLast = fmt.Sprintf("the %s part of block %d at %d rows", sk.kind, sk.graph.Block, sk.rows)
		}
		var ok bool
		if f, ok = g.servedForms[key]; ok {
			if f.refs == 0 {
				g.FormsKept++
				g.KernelsKept += len(f.codes)
			}
			f.asks = append(f.asks, sk.String())
			break
		}
		if f, err = g.compilePart(&sl, codes, sk.rows); err == nil {
			g.PartsFormed++
			g.PartKernels += len(codes)
			f.key = key
			f.asks = append(f.asks, sk.String())
			g.servedForms[key] = f
			break
		}
		if !g.narrowGroups(err) {
			return nil, fail(fmt.Errorf("the composed %s: %w", sk.kind, err))
		}
	}
	g.FormTook += time.Since(t0)
	var in *partInst
	// A block's part formed from its plan holds no buffers: the block is not
	// here (composeCode).
	if ownInst(sk) && !g.codeOnly {
		if in, err = g.instance(f); err != nil {
			if f.refs == 0 && g.kb.freeIdleCode {
				delete(g.servedForms, key)
				f.close()
			}
			err = fmt.Errorf("the composed %s: %w", sk.kind, err)
			// Room is not remembered: the part forms at the next ask, once
			// a move or a page given back has made it.
			if errors.As(err, new(partRoomError)) {
				delete(g.served, sk)
				g.fail(err.Error())
				return nil, err
			}
			return nil, fail(err)
		}
	}
	f.refs++
	n, m := len(sl.graph.In), len(sl.graph.Out)
	sv := &servedPart{sl: sl, formed: sl.clone(), f: f, inst: in, args: f.launchArgs(), in: make([]backend.Buf, n), out: make([]backend.Buf, m), n: n, m: m,
		plan: g.codeOnly, bare: g.codeOnly, optional: g.optional}
	g.served[sk] = sv
	switch {
	case sk.kind == nn.PartBlock && !sk.stream && sk.graph.Block >= 0:
		if b := sk.graph.Block; b >= len(g.blockForms) {
			g.blockForms = append(g.blockForms, make([]int, b+1-len(g.blockForms))...)
		}
		g.blockForms[sk.graph.Block]++
	case sk.kind == nn.PartPrompt && sk.graph != nil && sk.graph.Block >= 0:
		if b := sk.graph.Block; b >= len(g.promptFormed) {
			g.promptFormed = append(g.promptFormed, make([]int, b+1-len(g.promptFormed))...)
		}
		g.promptFormed[sk.graph.Block]++
	}
	return sv, nil
}

// run launches the served part on in and out, the block's own buffers, in
// instance inst.
func (sv *servedPart) run(g *devTier, lc *launcher, inst *partInst, in, out []backend.Buf) error {
	return sv.runAs(g, lc, inst, sv.sl.kind, in, out)
}

// issue binds the part's launches to in and out and issues them, counting
// nothing: runAs at a step, and the placement collecting a block's launches
// for its persistent plan (persistPlace).
func (sv *servedPart) issue(lc *launcher, inst *partInst, in, out []backend.Buf) (unitLaunches, error) {
	copy(sv.in[:sv.n], in)
	copy(sv.out[:sv.m], out)
	return sv.launch(lc, inst, sv.in[:sv.n], sv.out[:sv.m])
}

// runAs is run, counted as a step of part kind: a prompt's one-row call
// launches a decode step's form and is the prompt's.
func (sv *servedPart) runAs(g *devTier, lc *launcher, inst *partInst, kind nn.Part, in, out []backend.Buf) error {
	matrix, err := sv.issue(lc, inst, in, out)
	if err != nil {
		return err
	}
	g.Steps.Serve(kind)
	g.MatrixLaunches[kind] += matrix.matrix
	g.AttendLaunches[kind] += matrix.attend
	g.SplitAttends += matrix.split
	g.WholeAttends += matrix.whole
	g.SplitGroups += matrix.parts
	return nil
}

// cutRun is runAs for a form the host acts in the middle of. Over banks in
// pages (partForm.split) the selection is read back, its experts made
// resident in block l's pages on the card by the tier's own fill -- each
// faulted in from the host's pager where the card does not hold it, a
// cache's least recently used slot evicted for it -- and the page table
// written, each expert's slot (pagesIn). Gathering row tables' rows
// (partForm.rowSplit), each table's hashed rows are read back and made
// resident (rowsIn). A form may do both: each cut is taken in code order,
// the codes between them launched between them, and a form over a history
// read in passes takes them between its sweeps (streamRun). uses is the
// session's counts of the block's experts (streamBank.count).
func (sv *servedPart) cutRun(g *devTier, lc *launcher, s backend.Session, bs *blockScratch, inst *partInst, kind nn.Part, l *layer,
	uses []uint32, in, out []backend.Buf) error {
	f := sv.f
	if f.split > 0 {
		st := l.stream
		if st == nil || len(st.sel) == 0 || f.selN%len(st.sel) != 0 {
			return fmt.Errorf("a form over banks in pages selects %d experts where the block's pages are filled for its selection", f.selN)
		}
		// A call of several rows reads every live row's selection, each
		// expert filled once into the cache: pagedCall holds the call to the
		// rows its slots hold.
		st.scan = kind == nn.PartPrompt && !g.NoScan
		defer func() { st.scan = false }()
		k, live := len(st.sel), len(st.sel)
		if f.selN > k {
			live = min(f.selN, max(sv.rows, 1)*k)
		}
		if live > k {
			if !st.cached() || min(live, st.nExpert) > st.sp.slots() {
				n := k
				if st.cached() {
					n = max(st.sp.slots(), k)
				}
				return fmt.Errorf("%d rows select %d experts, more than the block's %d pages hold", live/k, live, n)
			}
			one := st.sel
			st.rsel = growU32(st.rsel, live)
			st.sel = st.rsel
			defer func() { st.sel = one }()
		}
	}
	if f.rowSplit > 0 {
		defer dropTableRows(l.rowTabs)
	}
	copy(sv.in[:sv.n], in)
	copy(sv.out[:sv.m], out)
	at := max(sv.rows, sv.form)
	c := formCuts{l: l, uses: uses, ahead: -1, splits: at < len(f.splitRows) && f.splitRows[at]}
	if at < len(f.aheadTo) {
		c.ahead = f.aheadTo[at]
	}
	c.of(f.cutAt(f.rowSplitAt, at), f.cutAt(f.splitAt, at))
	if len(f.sweeps) > 0 {
		return sv.streamRun(g, lc, s, inst, kind, bs, l.kvSrc, l.kvMore, in, out, &c)
	}
	ran, err := sv.launchCut(g, lc, s, bs, inst, &c, sv.in[:sv.n], sv.out[:sv.m], 0, len(f.codes))
	if err != nil {
		return err
	}
	g.Steps.Serve(kind)
	g.MatrixLaunches[kind] += ran.matrix
	g.AttendLaunches[kind] += ran.attend
	g.SplitAttends += ran.split
	g.WholeAttends += ran.whole
	g.SplitGroups += ran.parts
	return nil
}

// formCuts is where the host acts in a form's codes (cutRun): its cuts in
// code order, rowSplit's and split's, those from next on not yet taken,
// and the block they act on with its session's counts of its experts.
// rows and split are the cuts the call takes (partForm.cutAt).
type formCuts struct {
	at          [2]int
	n, next     int
	rows, split int
	// ahead is one past the last code the call launches past the split's
	// cut before the host runs its share (partForm.aheadTo), -1 for none;
	// splits says the call splits (partForm.splitRows).
	ahead  int
	splits bool
	l      *layer
	uses   []uint32
}

// of reads a form's cuts the call takes: its gathers' at rows and its
// banks' in pages at split.
func (c *formCuts) of(rows, split int) {
	c.rows, c.split = rows, split
	first, second := rows, split
	if first <= 0 || second > 0 && second < first {
		first, second = second, first
	}
	for _, cut := range [2]int{first, second} {
		if cut > 0 && (c.n == 0 || c.at[c.n-1] != cut) {
			c.at[c.n] = cut
			c.n++
		}
	}
}

// pending is the next cut not yet taken, or -1.
func (c *formCuts) pending() int {
	if c == nil || c.next >= c.n {
		return -1
	}
	return c.at[c.next]
}

// launchCut launches the form's codes [lo, hi), taking each cut of c not
// yet taken at or before hi before the code it names: a cut at hi is taken
// after the codes, before whatever runs from hi on.
func (sv *servedPart) launchCut(g *devTier, lc *launcher, s backend.Session, bs *blockScratch, inst *partInst, c *formCuts,
	in, out []backend.Buf, lo, hi int) (unitLaunches, error) {
	var ran unitLaunches
	for cut := c.pending(); cut >= 0 && cut <= hi; cut = c.pending() {
		c.next++
		m, err := sv.launchPiece(g, lc, inst, in, out, lo, cut)
		if err != nil {
			return ran, err
		}
		ran.add(m)
		lo = cut
		if cut == c.rows {
			if err := sv.rowsIn(g, s, inst, c.l); err != nil {
				return ran, err
			}
		}
		if cut == c.split {
			sv.ahead = aheadRun{lo: cut, hi: cut, ran: cut}
			if c.ahead > cut {
				sv.ahead.hi = min(c.ahead, hi)
				if p := c.pending(); p >= 0 && p < sv.ahead.hi {
					sv.ahead.hi = p
				}
			}
			err := sv.pagesIn(g, s, bs, inst, c.l, c.uses, c.splits, lc, in, out)
			ran.add(sv.ahead.m)
			lo = sv.ahead.ran
			sv.ahead = aheadRun{}
			if err != nil {
				return ran, err
			}
		}
	}
	m, err := sv.launchPiece(g, lc, inst, in, out, lo, hi)
	ran.add(m)
	return ran, err
}

// pagesIn is cutRun's cut over banks in pages: the selection read back,
// its experts filled into block l's pages and the page table written -- or,
// where the step's misses cost less run on the host than uploaded
// (missUploads), the step split by where its pages are (splitIn), where
// a call of its rows splits (splits, partForm.splitRows).
func (sv *servedPart) pagesIn(g *devTier, s backend.Session, bs *blockScratch, inst *partInst, l *layer, uses []uint32, splits bool, lc *launcher, cin, cout []backend.Buf) error {
	f, st := sv.f, l.stream
	nExpert, k := st.nExpert, len(st.sel)
	// The read waits for the codes before it, so it is the drain too.
	tw := time.Now()
	if err := s.Read(inst.bufs[f.sel], u32b(st.sel)); err != nil {
		return err
	}
	g.MidReads++
	g.TStreamWait += time.Since(tw)
	st.count(uses)
	arm, pages, tm := 0, 0, time.Now()
	if st.cached() {
		union, _ := st.missed()
		if sv.rows <= 1 {
			st.noteMiss(union > 0)
		}
		if union > 0 {
			g.hits.tokMiss = true
			pages = union
		}
	}
	if pages > 0 && sv.rows <= 1 {
		defer func() {
			d := time.Since(tm).Seconds()
			g.MissArmSecs[arm] += d
			g.MissArmPages[arm] += pages
			g.MissArmSteps[arm]++
			m := min(pages, len(g.MissByN[arm])-1)
			g.MissBySecs[arm][m] += d
			g.MissByN[arm][m]++
		}()
	}
	if st.cached() {
		split, err := sv.byCost(g, s, bs, inst, l, splits, lc, cin, cout)
		if split || err != nil {
			arm = 1
			return err
		}
	}
	one := g.kb.pageFault == PageFaultSwap && len(st.sel) == 1 && nExpert > 1
	var picked uint32
	if one {
		picked, st.sel[0] = st.sel[0], (st.sel[0]+1)%uint32(nExpert)
	}
	tf := time.Now()
	var err error
	switch {
	case g.kb.pageFault != PageFaultStale:
		err = st.fill(g, s, l, nExpert)
		if n := len(st.items); err == nil && n > 0 {
			g.noteUpload(sv.phase(), float64(n*st.pageBytes()), time.Since(tf).Seconds())
		}
	case st.cached():
		st.items = st.items[:0]
		st.lookup(g)
	}
	if err != nil && st.cached() {
		st.forget()
	}
	g.fillDone(time.Since(tf))
	if err != nil {
		return err
	}
	g.StreamFills++
	if f.selN > k && sv.rows > 1 {
		g.StreamRowFills++
	}
	st.tab = growU32(st.tab, nExpert)
	if st.cached() {
		// An expert the space does not hold names its first slot: a row
		// past the call's live rows may read it, and a form's bound is the
		// sheets the space was formed at, not the slots it holds.
		for e, slot := range st.slotOf {
			st.tab[e] = uint32(max(slot, 0))
		}
	} else {
		for j, e := range st.sel {
			st.tab[e] = uint32(j)
		}
	}
	switch {
	case g.kb.pageFault == PageFaultSwap && len(st.sel) > 1:
		a, b := st.sel[0], st.sel[1]
		st.tab[a], st.tab[b] = st.tab[b], st.tab[a]
	case one:
		st.tab[picked] = st.tab[st.sel[0]]
	}
	return s.WriteAt(inst.bufs[f.table], 0, u32b(st.tab))
}

// byCost is pagesIn's choice for a step of block l: its missed pages
// uploaded or run on the host where they are, whichever costs less
// (missUploads), counted by phase. A step whose form or session does not
// split (partForm.splits, splitRows, nn.SplitOut) and one the split hands back
// (splitIn) upload, counted where the cost would have run their misses on
// the host (MissUnoffered). A one-row step missing nothing splits where it
// may, as one the card runs whole. true where the step split: the rest of
// pagesIn is done.
func (sv *servedPart) byCost(g *devTier, s backend.Session, bs *blockScratch, inst *partInst, l *layer, splits bool, lc *launcher, cin, cout []backend.Buf) (bool, error) {
	out := g.split
	offered := splits && out != nil && sv.f.splits && l.share >= 0
	union, rows := l.stream.missed()
	if union == 0 {
		if offered && sv.rows <= 1 {
			return sv.splitIn(g, s, bs, inst, l, out, lc, cin, cout)
		}
		return false, nil
	}
	ph := sv.phase()
	if g.kb.missAdmit && offered && sv.rows <= 1 && g.kb.missRates == [2]float64{} && !g.kb.missAlternate {
		return sv.admitSplit(g, s, bs, inst, l, out, ph, lc, cin, cout)
	}
	if g.missUploads(l.stream.sp, union, rows, sv.rows <= 1) {
		g.MissUploads[ph]++
		return false, nil
	}
	split := false
	var err error
	if offered {
		split, err = sv.splitIn(g, s, bs, inst, l, out, lc, cin, cout)
	}
	switch {
	case err != nil:
	case split:
		g.MissHosted[ph]++
	default:
		g.MissUnoffered[ph]++
		g.MissUploads[ph]++
	}
	return split, err
}

// phase is the call's phase as the miss counters and rates keep it: 0 a
// one-row call, 1 one of several rows.
func (sv *servedPart) phase() int {
	if sv.rows > 1 {
		return 1
	}
	return 0
}

// admitSplit is byCost's step where nothing pins the choice: the missed
// pages worth a slot (streamBank.admits) are uploaded, and the host runs the
// rest where they are, so the space keeps the experts that serve many steps
// and a page one step selects costs a host run and no upload. true where the
// step split.
func (sv *servedPart) admitSplit(g *devTier, s backend.Session, bs *blockScratch, inst *partInst, l *layer, out *nn.SplitOut, ph int, lc *launcher, cin, cout []backend.Buf) (bool, error) {
	st := l.stream
	tf := time.Now()
	st.admit = true
	err := st.fill(g, s, l, st.nExpert)
	st.admit = false
	if err != nil {
		st.forget()
		return false, err
	}
	g.fillDone(time.Since(tf))
	st.filled = len(st.items)
	if st.filled > 0 {
		g.MissUploads[ph]++
		g.noteUpload(ph, float64(st.filled*st.pageBytes()), time.Since(tf).Seconds())
		g.StreamFills++
	}
	left, _ := st.missed()
	split, err := sv.splitIn(g, s, bs, inst, l, out, lc, cin, cout)
	st.filled = 0
	if split && left > 0 {
		g.MissHosted[ph]++
	}
	return split, err
}

// splitIn is pagesIn's split of a step by where its pages are
// (nn.SplitOut): each row's selected experts the space holds run here, the
// rest on the host, over what the routed experts read of the row, read
// back. Each miss is pointed at a page the space holds, so its pair reads
// finite bytes, and masked to nothing; each row's host sum of its misses
// is added to the card's (graph.SplitAdd), both written to the rows of the
// block's split input the codes after the selection read (layer.share). No
// page is read or sent. The stand-in is one of the block's own pages, laid
// out by its formats: another block's bytes read by this block's layout
// need not be finite. false, having done nothing, where the space holds
// none of the block's pages or the host made another selection: the step
// fills as an unsplit one.
func (sv *servedPart) splitIn(g *devTier, s backend.Session, bs *blockScratch, inst *partInst, l *layer, out *nn.SplitOut, lc *launcher, cin, cout []backend.Buf) (bool, error) {
	f, st := sv.f, l.stream
	sp, k, w := st.sp, l.shareK, l.shareW
	if k <= 0 || len(st.sel)%k != 0 {
		return false, fmt.Errorf("tier: a split of %d picks a row over a selection of %d", k, len(st.sel))
	}
	rows := len(st.sel) / k
	if g.kb.selTrace != nil {
		g.kb.selTrace(st.li, rows, st.sel)
	}
	stand, misses := int32(-1), false
	for _, e := range st.sel {
		if at := st.slotOf[e]; at >= 0 && stand < 0 {
			stand = at
		} else if at < 0 {
			misses = true
		}
	}
	if stand < 0 {
		stand = st.pages.head
	}
	if stand < 0 {
		g.SplitFills++
		return false, nil
	}
	n := 0
	for _, hw := range f.hinW {
		n += hw
	}
	hits := 0
	if misses {
		if out.Rest == nil || bs == nil {
			return false, fmt.Errorf("tier: a split of %d rows with no host to run its misses or no scratch to write them to", rows)
		}
		if err := g.shareOnScratch(bs, rows*w*4); err != nil {
			return false, err
		}
		in := n + k
		out.Rows = rows
		out.Sel, out.Picks = growU32(out.Sel, rows*k), growU32(out.Picks, rows*k)
		out.Row, out.Sum = growF32(out.Row, rows*in), growF32(out.Sum, rows*(w-k))
		if cap(out.Ran) < rows {
			out.Ran = make([]bool, rows)
		}
		out.Ran = out.Ran[:rows]
		at := 0
		for j, i := range f.hin {
			hw := f.hinW[j]
			st.stage = growF32(st.stage, rows*hw)
			if err := s.Read(inst.bufs[i], f32b(st.stage)); err != nil {
				return false, err
			}
			g.MidReads++
			for r := range rows {
				copy(out.Row[r*in+at:r*in+at+hw], st.stage[r*hw:(r+1)*hw])
			}
			at += hw
		}
		st.share = growF32(st.share, rows*w)
		for r := range rows {
			sel := st.sel[r*k : (r+1)*k]
			miss := int32(-1)
			for _, e := range sel {
				if st.slotOf[e] < 0 {
					miss = int32(e)
					break
				}
			}
			out.Ran[r] = miss >= 0
			cw, hm := st.share[r*w:r*w+k], out.Row[r*in+n:(r+1)*in]
			for j, e := range sel {
				out.Sel[r*k+j], out.Picks[r*k+j], hm[j], cw[j] = e, e, 1, 0
				if st.slotOf[e] >= 0 {
					hm[j], cw[j] = 0, 1
					if miss >= 0 {
						out.Picks[r*k+j] = uint32(miss)
					}
					hits++
				}
			}
			if miss < 0 {
				clear(st.share[r*w+k : (r+1)*w])
			}
		}
		out.Hits, out.Misses = hits, rows*k-hits
		// The table first: the codes past the cut that read neither the
		// share nor its sum run on the card while the host runs its share.
		if err := sv.writeTable(s, inst, st, stand); err != nil {
			return false, err
		}
		ah := &sv.ahead
		ahead := lc != nil && ah.hi > ah.lo
		if ahead {
			m, err := sv.launchPiece(g, lc, inst, cin, cout, ah.lo, ah.hi)
			if err != nil {
				return false, err
			}
			ah.m = m
		}
		th := time.Now()
		agreed, err := out.Rest.SplitRest(st.li, out)
		if err != nil {
			return false, err
		}
		if g.kb.pageFault == PageFaultHandBack && (g.SplitSteps+g.SplitFills)%2 == 0 {
			agreed = false
		}
		if !agreed {
			// The step fills as an unsplit one and runs its codes from the
			// cut again: the ones launched ahead finish first.
			if ahead {
				if err := s.Sync(); err != nil {
					return false, err
				}
			}
			g.SplitFills++
			return false, nil
		}
		if ahead {
			ah.ran = ah.hi
			g.SplitAhead++
		}
		g.noteHost(sv.phase(), float64((rows*k-hits)*st.pageBytes()), time.Since(th).Seconds())
		if rows > 1 {
			union, _ := st.missed()
			g.MissHostExperts += union
		} else {
			g.MissHostExperts += k - hits
		}
		sk := w - k
		for r := range rows {
			if out.Ran[r] {
				copy(st.share[r*w+k:(r+1)*w], out.Sum[r*sk:(r+1)*sk])
			}
		}
		if err := s.WriteAt(bs.shareOn, 0, f32b(st.share)); err != nil {
			return false, err
		}
		sv.in[l.share] = bs.shareOn
	} else {
		hits = rows * k
	}
	st.calls++
	for _, e := range st.sel {
		if slot := st.slotOf[e]; slot >= 0 {
			sp.touch(st, slot)
		}
	}
	g.SplitSteps++
	if rows > 1 {
		g.SplitRowSteps++
	}
	hits = max(hits-st.filled, 0)
	g.StreamCacheHits += hits
	g.SplitHits += hits
	g.SplitMisses += rows*k - hits - st.filled
	if misses {
		return true, nil
	}
	return true, sv.writeTable(s, inst, st, stand)
}

// writeTable writes a split step's page table: each expert the space holds
// its slot, every other the stand-in's.
func (sv *servedPart) writeTable(s backend.Session, inst *partInst, st *streamBank, stand int32) error {
	st.tab = growU32(st.tab, st.nExpert)
	for e, slot := range st.slotOf {
		if slot < 0 {
			slot = stand
		}
		st.tab[e] = uint32(slot)
	}
	return s.WriteAt(inst.bufs[sv.f.table], 0, u32b(st.tab))
}

// headSpec is what a head graph binds, whatever its ops compute: its one
// matrix, the projection to the vocabulary, and its vectors by role, each
// read as wide as its binding (K). Its input is the rows, its outputs the
// logits and, where it writes them too, the rows it read them from
// (graph.Head.Hidden). It reads the graph's ops in place: reading it
// allocates nothing.
type headSpec struct {
	out jlm.Role
	ops []graph.Op
}

// eachVec calls f with each vector the head binds, once a role, and whether
// the op reading it reads the projection too (an f32 operand beside it).
func (hs headSpec) eachVec(f func(b graph.Binding, beside bool)) {
	for i, o := range hs.ops {
		beside := false
		for _, w := range o.Weight {
			beside = beside || w.Rows > 0
		}
		for j, w := range o.Weight {
			if w.Rows == 0 && !hs.seen(i, j, w.Role) {
				f(w, beside)
			}
		}
	}
}

// seen says a vector binding of role r comes before op i's binding j.
func (hs headSpec) seen(i, j int, r jlm.Role) bool {
	for k := 0; k <= i; k++ {
		ws := hs.ops[k].Weight
		if k == i {
			ws = ws[:j]
		}
		for _, w := range ws {
			if w.Rows == 0 && w.Role == r {
				return true
			}
		}
	}
	return false
}

// hasVec says the head binds a vector of b's role at b's width.
func (hs headSpec) hasVec(b graph.Binding) bool {
	for _, o := range hs.ops {
		for _, w := range o.Weight {
			if w.Rows == 0 && w.Role == b.Role && w.K == b.K {
				return true
			}
		}
	}
	return false
}

// same says two heads bind alike: one projection, the same vectors.
func (hs headSpec) same(o headSpec) bool {
	eq := hs.out == o.out
	hs.eachVec(func(b graph.Binding, _ bool) { eq = eq && o.hasVec(b) })
	o.eachVec(func(b graph.Binding, _ bool) { eq = eq && hs.hasVec(b) })
	return eq
}

// headShape is what gr binds, false for a graph the tier holds no buffers
// for: other than one input and one or two outputs, an output that is its
// input, or a matrix other than one projection; the stream mix's weights
// are the mix's, not the head's.
func headShape(gr *graph.Graph, mix *nn.RowsPart) (headSpec, bool) {
	var hs headSpec
	if gr == nil || len(gr.In) < 1 || len(gr.Out) < 1 || len(gr.Out) > 2 || len(gr.Ops) < 1 {
		return hs, false
	}
	for _, v := range gr.Out {
		if slices.Contains(gr.In, v) {
			return hs, false
		}
	}
	return headBinds(gr.Ops, mix)
}

// headBinds is what ops bind (headSpec), false for none or more than one
// matrix.
func headBinds(ops []graph.Op, mix *nn.RowsPart) (headSpec, bool) {
	hs := headSpec{ops: ops}
	matrix := false
	for _, o := range ops {
		for _, w := range o.Weight {
			if mixHolds(mix, w.Role) {
				continue
			}
			if w.Rows > 0 {
				if matrix && w.Role != hs.out {
					return hs, false
				}
				hs.out, matrix = w.Role, true
			}
		}
	}
	return hs, matrix
}

// vecOf is the buffer vecs holds under r, nil for none.
func vecOf(vecs []roleBuf, r jlm.Role) backend.Buf {
	for _, v := range vecs {
		if v.role == r {
			return v.buf
		}
	}
	return nil
}

// headForm is a head as the tier serves it: its graph (nn.Head.Graph), the
// graph writing its normed rows too (nn.Head.HiddenGraph) and the tensors
// the graph binds past its own (nn.Head.Mix), nil for none.
type headForm struct {
	graph, hidden *graph.Graph
	mix           *nn.RowsPart
}

// headOf is the form h asks for, the zero form for none.
func headOf(h *nn.Head) headForm {
	if h == nil {
		return headForm{}
	}
	return headForm{graph: h.Graph, hidden: h.HiddenGraph, mix: h.Mix}
}

// holdHead records h's form among the heads bs serves, once a graph.
func (bs *blockScratch) holdHead(h *nn.Head) {
	if !bs.holdsHead(h) {
		bs.heads = append(bs.heads, headOf(h))
	}
}

// holdsHead says a placement recorded h's form (holdHead).
func (bs *blockScratch) holdsHead(h *nn.Head) bool {
	for _, f := range bs.heads {
		if f.graph == h.Graph && f.hidden == h.HiddenGraph {
			return true
		}
	}
	return false
}

// headsServe is nil where every head bs holds serves (serves), and the first
// one's why not otherwise.
func (bs *blockScratch) headsServe(vecs []roleBuf) error {
	if len(bs.heads) == 0 {
		return errors.New("no head was placed")
	}
	for _, f := range bs.heads {
		if err := f.serves(vecs); err != nil {
			return err
		}
	}
	return nil
}

// serves is nil where the composer serves a step's head as f's graph states
// it -- the graph read as what it binds (headShape), the hidden rows' graph
// binding the same, and every vector it names held in vecs -- and why not
// where it does not.
func (f headForm) serves(vecs []roleBuf) error {
	hs, ok := headShape(f.graph, f.mix)
	hh, hok := headShape(f.hidden, f.mix)
	switch {
	case !ok || !hok:
		return errors.New("the head's graph binds a matrix other than its one projection")
	case !hh.same(hs) || len(f.hidden.Out) != 2:
		return errors.New("the head's hidden rows graph binds other than its head, or writes no rows")
	}
	var missing jlm.Role
	lacks := false
	hs.eachVec(func(b graph.Binding, _ bool) {
		if vecOf(vecs, b.Role) == nil {
			missing, lacks = b.Role, true
		}
	})
	if lacks {
		return fmt.Errorf("the head's graph names %v, which the tier did not upload", missing)
	}
	return nil
}

// runHead launches the served head sv on in, its logits into out and its
// normed rows into h.
func (sv *servedPart) runHead(g *devTier, lc *launcher, ins []backend.Buf, out, h backend.Buf) error {
	return sv.run(g, lc, sv.inst, ins, []backend.Buf{out, h}[:sv.m])
}

// servedHead is head f's graph served at a step of rows: its
// projection bound to the head's weight and each vector it names to the
// tier's under that role (vecs), under the roles the graph names (the
// embedding's where the model ties them). A form a row count: a decode
// step's one row, a ragged step's or a chunk's wanted rows. The graph is the
// one that writes the norm's rows too (nn.Head.HiddenGraph), into the
// scratch's normed rows as the tier's own head does (runHead): what a call's
// hidden readback reads (nn.Head.Hidden).
func (g *devTier) servedHead(bs *blockScratch, f headForm, vecs []roleBuf, rows int) (*servedPart, error) {
	gr, w := f.hidden, bs.head
	if g.rowsFaulted("nohidden") {
		gr = f.graph
	}
	hs, ok := headShape(gr, f.mix)
	if !ok {
		return nil, errors.New("the composed head: a graph binding a matrix other than its one projection")
	}
	t, ok := jlmType(w.t)
	if !ok {
		return nil, fmt.Errorf("the composed head: format %d has no container type", w.t)
	}
	bind := func(sl *composedPart) {
		sl.weights[hs.out] = w
		hs.eachVec(func(b graph.Binding, _ bool) { sl.vectors[b.Role] = vecOf(vecs, b.Role) })
	}
	sk := servedKey{kind: nn.PartHead, graph: gr, rows: rows, t: t}
	sv, err := g.servedFor(sk, func() (composedPart, error) {
		sl := composedPart{kind: nn.PartHead, graph: gr, formats: map[jlm.Role]jlm.Type{hs.out: t},
			weights: map[jlm.Role]*resident{}, vectors: map[jlm.Role]backend.Buf{}}
		if f.mix != nil {
			mp, err := g.mixParts(f.mix)
			if err != nil {
				return composedPart{}, err
			}
			maps.Copy(sl.formats, mp.formats)
			maps.Copy(sl.weights, mp.weights)
			maps.Copy(sl.vectors, mp.vectors)
		}
		hs.eachVec(func(b graph.Binding, beside bool) {
			if beside {
				sl.formats[b.Role] = jlm.TypeF32
			}
		})
		bind(&sl)
		return sl, nil
	})
	if err != nil {
		return nil, err
	}
	bind(&sv.sl)
	return sv, nil
}

// servedPickHead is the head projecting the picked rows alone
// (nn.Head.PickHead): the head's norm, its weight and its bias bound as
// servedHead binds them, the ids its second input. One form for the head's
// label bound, the labels a run-time input.
func (g *devTier) servedPickHead(bs *blockScratch, vecs []roleBuf) (*servedPart, error) {
	gr, w := bs.pickHead, bs.head
	if gr == nil || len(gr.In) != 2 || len(gr.Out) != 1 || len(gr.Ops) < 2 || len(gr.Ops[0].Weight) < 1 ||
		gr.Ops[1].Kind != graph.OpMatVec || len(gr.Ops[1].In) != 2 || len(gr.Ops[1].Weight) < 1 || len(gr.Ops[1].Weight) > 2 {
		return nil, errors.New("the composed pick head: a graph that is not a norm and a row-selected projection")
	}
	t, ok := jlmType(w.t)
	if !ok {
		return nil, fmt.Errorf("the composed pick head: format %d has no container type", w.t)
	}
	mv := gr.Ops[1].Weight
	out := mv[0].Role
	hs, _ := headBinds(gr.Ops, nil)
	var missing jlm.Role
	lacks := false
	hs.eachVec(func(b graph.Binding, _ bool) {
		if vecOf(vecs, b.Role) == nil {
			missing, lacks = b.Role, true
		}
	})
	if lacks {
		return nil, fmt.Errorf("the composed pick head: its graph names %v, which the tier does not hold", missing)
	}
	bind := func(sl *composedPart) {
		sl.weights[out] = w
		hs.eachVec(func(b graph.Binding, _ bool) { sl.vectors[b.Role] = vecOf(vecs, b.Role) })
	}
	sk := servedKey{kind: nn.PartHead, graph: gr, rows: 1, t: t}
	sv, err := g.servedFor(sk, func() (composedPart, error) {
		sl := composedPart{kind: nn.PartHead, graph: gr, formats: map[jlm.Role]jlm.Type{out: t},
			weights: map[jlm.Role]*resident{}, vectors: map[jlm.Role]backend.Buf{}}
		hs.eachVec(func(b graph.Binding, beside bool) {
			if beside {
				sl.formats[b.Role] = jlm.TypeF32
			}
		})
		bind(&sl)
		return sl, nil
	})
	if err != nil {
		return nil, err
	}
	bind(&sv.sl)
	return sv, nil
}

// tableName is the table gr writes: rope.cs, or rope.cs.i past the first.
func ropeIndex(gr *graph.Graph) (int, bool) {
	if gr == nil || len(gr.Out) != 1 {
		return 0, false
	}
	for _, o := range gr.Ops {
		if o.Kind == graph.OpRopeTable {
			return o.Attr.Rotary, true
		}
	}
	return 0, false
}

// servedTable is a call's rotary table gr served at R rows: writing cs, its
// planes those the tier folded for it and its positions pos, the live row
// count and then each row's (four a row over several axes).
func (g *devTier) servedTable(gr *graph.Graph, R, marks int, cs, planes, rows backend.Buf) (*servedPart, error) {
	sk := servedKey{kind: nn.PartTable, graph: gr, rows: R, keys: marks}
	sv, err := g.servedFor(sk, func() (composedPart, error) {
		i, ok := ropeIndex(gr)
		if !ok {
			return composedPart{}, errors.New("the composed table is not a rotary table")
		}
		return composedPart{kind: nn.PartTable, part: composer.PartTable, graph: gr, formats: map[jlm.Role]jlm.Type{}, marks: marks,
			tables: map[composer.TableKey]backend.Buf{{Table: composer.TableAngles, Instance: i}: cs, {Table: composer.TablePlanes, Instance: i}: planes,
				tableKey(composer.TableRopeRows): rows, tableKey(composer.TableRopeMarks): g.marks.buf}}, nil
	})
	if err != nil {
		return nil, err
	}
	// Bound again every step, by the keys the build gave them: the arena
	// moves where a sequence's marks outgrow it.
	for k := range sv.sl.tables {
		switch k.Table {
		case composer.TableAngles:
			sv.sl.tables[k] = cs
		case composer.TablePlanes:
			sv.sl.tables[k] = planes
		case composer.TableRopeRows:
			sv.sl.tables[k] = rows
		case composer.TableRopeMarks:
			sv.sl.tables[k] = g.marks.buf
		}
	}
	return sv, nil
}

// tableServes is nil where the composer serves the tables of a call of R
// rows (rag's, a ragged step's) at cache position pos: a graph for each
// table bs holds (scratchTable), as wide as its rows, and the planes and
// positions each reads held. The front end states every table a rotating
// model turns by and the placement holds their buffers, so a table missing
// either is the step's error, named. Callers hold g.mu.
func (g *devTier) tableServes(bs *blockScratch, p *nn.LayerPlan, pos, R int, rag *ragStep) error {
	for i := range bs.tableCount() {
		gr := scratchTable(bs, p, i)
		if gr == nil {
			return fmt.Errorf("the plan states no graph for rotary table %d", i)
		}
		if w := gr.Values[gr.Out[0]].Width; w != bs.p.RopeW() {
			return fmt.Errorf("rotary table %d's graph is %d wide, its rows %d", i, w, bs.p.RopeW())
		}
		if cs, planes, at := g.tableBinds(bs, i); cs == nil || planes == nil || at == nil {
			return fmt.Errorf("rotary table %d's buffers are not held (table %v, planes %v, positions %v)", i, cs != nil, planes != nil, at != nil)
		}
	}
	return nil
}

// tableCount is how many tables bs holds: cs, then each of csAt the plan
// carries.
func (bs *blockScratch) tableCount() int {
	n := 1
	for n < nn.MaxRopeTables && bs.csAt[n] != nil {
		n++
	}
	return n
}

// scratchTable is the graph of bs's table i (cs, then csAt's) among the
// plan's tables, nil where the plan states none for it. A scratch set of one
// geometry of a model of mixed geometry (scratchPlanOf) holds its own layers'
// table in cs: the plan's table its blocks rotate by (LayerPlan.Rotary), the
// model's one where it carries one.
func scratchTable(bs *blockScratch, p *nn.LayerPlan, i int) *graph.Graph {
	if bs.p.MixedGeom {
		if i > 0 || bs.p.Rotary >= len(p.Tables) {
			return nil
		}
		return p.Tables[bs.p.Rotary]
	}
	if len(p.Tables) != bs.tableCount() || i >= len(p.Tables) {
		return nil
	}
	return p.Tables[i]
}

// tableBinds is what table i of bs writes and reads: the first table cs or
// a further one, its planes (folded over its axes where it has several),
// and its rows.
func (g *devTier) tableBinds(bs *blockScratch, i int) (cs, planes, rows backend.Buf) {
	if i > 0 {
		return bs.csAt[i], bs.ropeTabAt[i], bs.ropeRows
	}
	return bs.cs, bs.ropeTab, bs.ropeRows
}

// formTables forms bs's tables at its rows where the composer serves them,
// at a placement or where a width's scratch is built: a table met first at
// a step formed inside it. Callers hold g.mu.
func (g *devTier) formTables(bs *blockScratch) {
	if g.NoPromptPrewarm || bs == nil || bs.cs == nil {
		return
	}
	if bs.p.NonCausal && bs.gridGraph != nil {
		if _, err := g.servedGridTable(bs, bs.rows); err != nil && !errors.Is(err, errFormedAhead) {
			g.fail("the composed grid table: " + err.Error())
		}
		return
	}
	if bs.p.NRot <= 0 {
		return
	}
	for i := range bs.tableCount() {
		gr := scratchTable(bs, &bs.p, i)
		cs, planes, at := g.tableBinds(bs, i)
		if gr == nil || cs == nil || planes == nil || at == nil {
			continue
		}
		if _, err := g.servedTable(gr, bs.rows, bs.p.RopeMarks, cs, planes, at); err != nil && !errors.Is(err, errFormedAhead) {
			g.fail("the composed table: " + err.Error())
		}
	}
}

// prewarmComposedTables forms the step's tables where the composer serves
// them, at placement, in the decode scratch and every width's of every
// scratch set. Callers hold g.mu.
func (g *devTier) prewarmComposedTables() {
	was := g.prewarming
	g.prewarming = true
	defer func() { g.prewarming = was }()
	g.formTables(g.bs)
	for _, bb := range g.bbs {
		g.formTables(bb)
	}
	for _, gs := range g.geoSets {
		g.formTables(gs.bs)
		for _, bb := range gs.bbs {
			g.formTables(bb)
		}
	}
}

// embedServes is nil where the composer serves a step's or a prompt chunk's
// input rows: the front end's graph of the input rows, each of whose weights
// is a table the device holds in a format the composer reads -- the token
// embedding (the head where it is the embedding, nn.Head.TokEmbd otherwise),
// a learned position table (nn.Head.PosEmbd) and every other tensor the graph
// names (nn.Head.Streams). Where their room was short it is errEmbedRoom, and
// the host writes the rows; otherwise it names what the card was not handed.
func (bs *blockScratch) embedServes() error {
	switch {
	case bs.embedGraph == nil:
		return errors.New("the input rows: the head was offered with no graph of them")
	case bs.embErr != nil:
		return bs.embErr
	}
	role, vector, ok := bs.embedGap()
	switch {
	case ok:
		return nil
	case vector:
		return fmt.Errorf("the input rows' graph names %v, a vector the head did not carry", role)
	}
	return fmt.Errorf("the input rows' graph names %v, a table the card does not hold", role)
}

// embedServed is embedServes without its reason, allocating nothing: a step
// asks it every token.
func (bs *blockScratch) embedServed() bool {
	if bs.embedGraph == nil || bs.embErr != nil {
		return false
	}
	_, _, ok := bs.embedGap()
	return ok
}

// embedGap is the first weight the input rows' graph names that the card
// was not handed, and whether it is a vector rather than a table; ok where
// there is none.
func (bs *blockScratch) embedGap() (role jlm.Role, vector, ok bool) {
	for _, o := range bs.embedGraph.Ops {
		for _, w := range o.Weight {
			if w.Rows == 0 {
				if bs.embSV[w.Role] == nil {
					return w.Role, true, false
				}
				continue
			}
			if r := bs.embTable(w.Role); r == nil || !r.ok {
				return w.Role, false, false
			}
		}
	}
	return 0, false, true
}

// errEmbedRoom is input rows whose tables found no room beside the head and
// the blocks placed (prepEmbed): the host writes the rows.
const errEmbedRoom tierError = "the input rows' tables have no room on the card"

// embTable is the resident table of role the input rows read, nil for a
// role the device holds none of.
func (bs *blockScratch) embTable(role jlm.Role) *resident {
	switch role {
	case jlm.RoleTokenEmbd:
		return bs.embW
	case jlm.RolePosEmbd:
		return bs.posW
	}
	return bs.embSW[role]
}

// servedEmbed is the input rows served at R rows: the token embedding and a
// position table where the graph reads one, each row's token in embTok and
// its position in embPos (the live row count, then a word a row).
func (g *devTier) servedEmbed(bs *blockScratch, R int) (*servedPart, error) {
	gr, w := bs.embedGraph, bs.embW
	if gr == nil || w == nil {
		return nil, errors.New("the composed input rows: no graph, or no token embedding on the device")
	}
	t, ok := jlmType(w.t)
	if !ok {
		return nil, fmt.Errorf("the composed input rows: format %d has no container type", w.t)
	}
	sk := servedKey{kind: nn.PartEmbed, graph: gr, rows: R, t: t}
	sv, err := g.servedFor(sk, func() (composedPart, error) {
		formats := map[jlm.Role]jlm.Type{}
		weights := map[jlm.Role]*resident{}
		vectors := map[jlm.Role]backend.Buf{}
		for _, o := range gr.Ops {
			for _, w := range o.Weight {
				if w.Rows == 0 {
					v := bs.embSV[w.Role]
					if v == nil {
						return composedPart{}, fmt.Errorf("the composed input rows read %v, which the device does not hold", w.Role)
					}
					formats[w.Role], vectors[w.Role] = jlm.TypeF32, v
					continue
				}
				r := bs.embTable(w.Role)
				if r == nil {
					return composedPart{}, fmt.Errorf("the composed input rows read %v, which the device does not hold", w.Role)
				}
				t, ok := jlmType(r.t)
				if !ok {
					return composedPart{}, fmt.Errorf("the composed input rows: format %d has no container type", r.t)
				}
				formats[w.Role], weights[w.Role] = t, r
			}
		}
		cp := composedPart{kind: nn.PartEmbed, part: composer.PartEmbed, graph: g.embedFault(gr), formats: formats, weights: weights,
			vectors: vectors, tables: map[composer.TableKey]backend.Buf{tableKey(composer.TableTokens): bs.embTok}}
		if bs.embPos != nil {
			cp.tables[tableKey(composer.TablePos)] = bs.embPos
		}
		return cp, nil
	})
	if err != nil {
		return nil, err
	}
	// Bound again every step: a rebuilt scratch holds buffers of its own.
	for role := range sv.sl.weights {
		sv.sl.weights[role] = bs.embTable(role)
	}
	for role := range sv.sl.vectors {
		sv.sl.vectors[role] = bs.embSV[role]
	}
	sv.sl.tables[tableKey(composer.TableTokens)] = bs.embTok
	if _, ok := sv.sl.tables[tableKey(composer.TablePos)]; ok {
		sv.sl.tables[tableKey(composer.TablePos)] = bs.embPos
	}
	return sv, nil
}

// embedFault is gr with its scale dropped under ScaleFaultEmbd: the input
// rows formed unscaled, the violation Granite's gate must see.
func (g *devTier) embedFault(gr *graph.Graph) *graph.Graph {
	if g.kb.scaleFault != ScaleFaultEmbd {
		return gr
	}
	f := *gr
	f.Ops = nil
	alias := map[graph.ValueID]graph.ValueID{}
	for _, o := range gr.Ops {
		o.In = slices.Clone(o.In)
		for i, v := range o.In {
			if a, ok := alias[v]; ok {
				o.In[i] = a
			}
		}
		if o.Kind == graph.OpMap && o.Attr.Fn == graph.MapMul && len(o.In) == 1 && len(o.Out) == 1 {
			alias[o.Out[0]] = o.In[0]
			continue
		}
		f.Ops = append(f.Ops, o)
	}
	f.Out = slices.Clone(gr.Out)
	for i, v := range f.Out {
		if a, ok := alias[v]; ok {
			f.Out[i] = a
		}
	}
	return &f
}

// servedSample is the step's greedy token, gr, served over one row's logits.
func (g *devTier) servedSample(gr *graph.Graph) (*servedPart, error) {
	return g.servedSampleAt(gr, 1)
}

// servedSampleAt is servedSample over rows rows of logits, a token each.
func (g *devTier) servedSampleAt(gr *graph.Graph, rows int) (*servedPart, error) {
	if gr == nil || !(len(gr.In) == 1 && len(gr.Out) == 1 || len(gr.In) == 3 && len(gr.Out) == 2 || len(gr.In) == 2 && len(gr.Out) == 1 ||
		len(gr.In) == 4 && len(gr.Out) == 1 || len(gr.In) == 5 && len(gr.Out) == 1) {
		return nil, errors.New("the composed sample: a graph that is not logits in and a token out, the sampler's candidates, its walk, the whole row's or the label pick")
	}
	sk := servedKey{kind: nn.PartSample, graph: gr, rows: rows}
	return g.servedFor(sk, func() (composedPart, error) {
		return composedPart{kind: nn.PartSample, part: composer.PartSample, graph: gr, formats: map[jlm.Role]jlm.Type{}}, nil
	})
}

// expertsOwnWidth reports that gr's routed experts write rows of a width of
// their own, not the residual's embd: their down bank's output.
func expertsOwnWidth(gr *graph.Graph, embd int) bool {
	if gr != nil {
		for _, o := range gr.Ops {
			for _, b := range o.Weight {
				if b.Role == jlm.RoleExpDownBank && b.Rows != embd {
					return true
				}
			}
		}
	}
	return false
}

// attendSoftcap is the cap gr's attention puts on its scores, 0 for none.
func attendSoftcap(gr *graph.Graph) float64 {
	if gr != nil {
		for _, o := range gr.Ops {
			if o.Kind == graph.OpAttend {
				return o.Attr.Softcap
			}
		}
	}
	return 0
}

// graphAttends reports that gr's attention runs: it appends to a history of
// its own, or reads another block's (KV sharing).
func graphAttends(gr *graph.Graph) bool {
	if gr == nil {
		return false
	}
	for _, o := range gr.Ops {
		if o.Kind == graph.OpKVAppend && len(o.Writes) == 1 && o.Writes[0].Hist == 0 {
			return true
		}
		for _, r := range o.Reads {
			if r.State == graph.StateKV && r.From != 0 {
				return true
			}
		}
	}
	return false
}

// apart says a form of n residual streams (one where n < 2) writes some
// stream's output before it last reads that stream's input: its outputs are
// written apart, in bs.h, and copied over x after (servedCopy).
func (f *partForm) apart(n int) bool { return f.apartAt(n, 0) }

// apartAt is apart at a call of rows rows, of the codes that call launches
// alone: a form of bands writes over x at a call whose band reads x before
// it writes the output, though a later band reads x. Zero rows is every
// code.
func (f *partForm) apartAt(n, rows int) bool {
	for k := range max(n, 1) {
		if !f.inPlace(k, k, rows) {
			return true
		}
	}
	return false
}

// inPlace says the form may write output out over input in at a call of
// rows rows (zero: every code) at any history: every kernel the call may
// launch that reads in launches before the first that writes out. One kernel that reads in
// at the elements it writes out at is not enough: a launch clamps its
// surplus threads to the last element, and every lane storing an element
// may store before another lane reads it, adding twice (RULE 13).
func (f *partForm) inPlace(in, out, rows int) bool {
	lastRead, firstWrite := -1, len(f.codes)
	for i, args := range f.args {
		if rows > 0 && !f.codes[i].geom.RunsAtSome(rows) {
			continue
		}
		for _, a := range args {
			if a.kind == partIn && a.i == in && a.read {
				lastRead = i
			}
			if a.kind == partOut && a.i == out && a.writes {
				firstWrite = min(firstWrite, i)
			}
		}
	}
	return lastRead < firstWrite
}

// roleWeight is the block's matrix its graph binds under role, nil for one
// the tier does not hold.
func (l *layer) roleWeight(r jlm.Role) *resident {
	if t := rowTableOf(l.rowTabs, r); t != nil && len(t.ranges) > 0 {
		return &t.ranges[0].rows
	}
	for _, x := range l.mats {
		if x.role == r {
			return x.r
		}
	}
	return nil
}

// expertsHeld says block l's routed experts are where its form reads them:
// every bank its graph binds held whole on the card, or a streamed block's
// in pages -- its cache's slots or its compact bank, each expert reached
// through the step's table (cutRun) -- at a call of no more rows than its
// pages hold the selections of (pagedRows), its experts sent to the card
// rather than run on the host.
func (l *layer) expertsHeld() bool {
	held, banks := true, false
	for _, o := range l.graph.Ops {
		for _, w := range o.Weight {
			if jlm.ExpertBank(w.Role) {
				r := l.roleWeight(w.Role)
				banks, held = true, held && r != nil && w.Rows > 0 && r.nrows%w.Rows == 0
			}
		}
	}
	return !banks || held
}

// pagedCall is the rows a composed call over blocks [lo, hi) takes at a
// time, at most w: no more than every streamed block's pages hold.
func (g *devTier) pagedCall(lo, hi, w int) int {
	for li := lo; li < hi; li++ {
		if l := g.layers[li]; l != nil && l.stream != nil {
			w = min(w, max(l.pagedRows(), 1))
		}
	}
	return w
}

// ins is the inputs block l's graph reads but a split's (layer.share).
func (l *layer) ins() int {
	if l.share >= 0 {
		return len(l.graph.In) - 1
	}
	return len(l.graph.In)
}

// writes is the outputs block l's graph writes at a step of n residual
// streams: one each, or the crossing row alone where l is the first half of a
// block cut in two, which still reads every stream.
func (l *layer) writes(n int) int {
	if l.cut > 0 {
		return 1
	}
	return n
}

// pagedRows is the most rows of a call whose selections a streamed block's
// pages hold whatever its rows choose: any number where the space holds
// every expert of the block (a call fills each expert once, however many
// rows select it), else its slots over a row's selection.
func (l *layer) pagedRows() int {
	st := l.stream
	if st == nil || len(st.sel) == 0 {
		return 0
	}
	if st.cached() {
		if st.sp.slots() >= st.nExpert {
			return math.MaxInt32
		}
		return st.sp.slots() / len(st.sel)
	}
	return 1
}

// paged is each bank of block l's graph a streamed block holds in pages,
// and the sheets it holds of it; nil for a block whose banks are whole.
func (l *layer) paged() map[jlm.Role]int {
	if l.stream == nil {
		return nil
	}
	pg := map[jlm.Role]int{}
	for _, o := range l.graph.Ops {
		for _, w := range o.Weight {
			if r := l.roleWeight(w.Role); jlm.ExpertBank(w.Role) && r != nil && w.Rows > 0 {
				pg[w.Role] = l.sheets(r, w.Rows)
			}
		}
	}
	return pg
}

// sheets is the sheets block l's forms read its bank r of rows rows a sheet
// in: the sheets its page space was formed at where it is in one
// (expSpace.formed), else the bank's.
func (l *layer) sheets(r *resident, rows int) int {
	if st := l.stream; st != nil && st.cached() {
		return st.sp.formed
	}
	return r.nrows / rows
}

// spaceStride is the words from one sheet of block l's banks to the next
// where they lie in the card's page space, a slot apart; 0 on its own bank.
func (l *layer) spaceStride() int {
	if l.stream == nil || !l.stream.cached() {
		return 0
	}
	return l.stream.sp.stride / 4
}

// strides is each bank block l holds in pages at spaceStride, nil on its
// own bank.
func (l *layer) strides() map[jlm.Role]int {
	w := l.spaceStride()
	if w == 0 {
		return nil
	}
	st := map[jlm.Role]int{}
	for r := range l.paged() {
		st[r] = w
	}
	return st
}

// pagedHeld is the most sheets block l holds of any bank in pages (paged's
// largest), 0 for a block whose banks are whole: per step, with nothing made.
func (l *layer) pagedHeld() int {
	if l.stream == nil {
		return 0
	}
	n := 0
	for _, o := range l.graph.Ops {
		for _, w := range o.Weight {
			if r := l.roleWeight(w.Role); jlm.ExpertBank(w.Role) && r != nil && w.Rows > 0 {
				n = max(n, l.sheets(r, w.Rows))
			}
		}
	}
	return n
}

// weightsHeld says block l holds every matrix and vector its graph binds,
// as servedBlock binds them.
func (l *layer) weightsHeld() bool {
	_, missing := l.missingWeight()
	return !missing
}

// missingWeight is the first weight or vector the block's graph binds that
// the tier does not hold, and whether there is one.
func (l *layer) missingWeight() (jlm.Role, bool) {
	for _, o := range l.graph.Ops {
		for _, w := range o.Weight {
			if l.roleVector(w.Role) == nil && (w.Rows == 0 || l.roleWeight(w.Role) == nil) {
				return w.Role, true
			}
		}
	}
	return 0, false
}

// roleBuf is one of a block's vectors on the card.
type roleBuf struct {
	role jlm.Role
	buf  backend.Buf
}

// roleVector is the block's vector its graph binds under role, nil for one
// the tier does not hold.
func (l *layer) roleVector(r jlm.Role) backend.Buf {
	for _, v := range l.vecs {
		if v.role == r {
			return v.buf
		}
	}
	// A vector the block holds as a float matrix too (a convolution's taps)
	// is the matrix's plane, its rows as the file stores them (heldAsMatrix).
	if m := l.roleWeight(r); m != nil && m.ok && m.t == layout.Float32 {
		return m.qs
	}
	return nil
}

// heldAsMatrix says w holds vector v as a float matrix too, the same floats
// row by row, and the block's graph g binds it as that matrix: the card
// uploads and charges it once, as the matrix. A role the graph binds as a
// vector keeps its vector.
func heldAsMatrix(g *graph.Graph, w *nn.LayerWeights, v nn.RoleVector) bool {
	m := w.Mat(v.Role)
	q, ok := quantOf(m.T)
	return ok && q == layout.Float32 && len(m.Data) != 0 && m.Rows*m.K == len(v.V) && bindsMatrix(g, v.Role)
}

// bindsMatrix says graph g binds role r as a matrix: a weight of rows.
func bindsMatrix(g *graph.Graph, r jlm.Role) bool {
	if g == nil {
		return false
	}
	for _, o := range g.Ops {
		for _, w := range o.Weight {
			if w.Role == r && w.Rows > 0 {
				return true
			}
		}
	}
	return false
}

// blockServes is nil where the composer serves block li of this step whole,
// and what is missing where it does not: a graph from the front end, its
// experts where its form reads them (expertsHeld), every weight and vector
// its graph binds held (weightsHeld), a recurrent block's state where the
// form steps it (recHeld), the residual streams and the rows' per-layer
// inputs it reads, and the paged history -- which a step builds, so that is
// the step's own condition (errStepCond).
func (g *devTier) blockServes(l *layer, li int, p *nn.LayerPlan, bs *blockScratch, prompt bool) error {
	pk := bs.pkv
	switch {
	case l.graph == nil:
		return errors.New("the block has no graph from the front end")
	case !l.expertsHeld():
		return errors.New("a bank its graph binds is neither whole on the card nor in a streamed block's pages")
	case !l.weightsHeld():
		r, _ := l.missingWeight()
		return fmt.Errorf("its graph binds %v, which the block does not hold", r)
	case l.linear && !g.recHeld(l, bs):
		return errors.New("its recurrent state is not where the form steps it")
	case l.writes(p.Streams()) != len(l.graph.Out) || l.ins() > p.Streams() && (l.ins() != p.Streams()+1 || bs.pleIn == nil):
		// A block reads each residual stream and, past them, the rows'
		// per-layer inputs, then a split's input (blockIO); it writes each
		// stream, or the crossing row alone where it is a first half.
		return fmt.Errorf("its graph reads %d inputs and writes %d streams, where the step holds %d streams and per-layer inputs %v",
			l.ins(), len(l.graph.Out), p.Streams(), bs.pleIn != nil)
	case l.linear && !l.withAttn:
		return nil
	case l.nonCausal:
		return g.runServes(l, li, p, bs)
	case pk == nil || g.kvp == nil || g.kvp.layers[g.viewKey(l.kvSrc)] == nil:
		// A block sharing another's history reads its source's pool.
		return fmt.Errorf("%w: no paged history on the device", errStepCond)
	}
	return nil
}

// errStepCond marks what a step stages itself -- the paged history it
// builds, a call's windows -- which no placement decides on (unserved).
const errStepCond tierError = "a step's own condition"

// unserved is why placed block li is one the composer does not serve on
// this device, "" where it does: prepLayer declines it, so it runs on the
// CPU device's composed form, never on the tier's own kernels. A step's own
// conditions (the caller's keep, the pool a step builds) are not a
// placement's to decide.
func (g *devTier) unserved(li int) string {
	defer g.useGeom(g.enterGeomOf(li))
	bs, l := g.bs, g.layers[li]
	if bs == nil || l == nil {
		return ""
	}
	if err := g.blockServes(l, li, &bs.p, bs, false); err != nil && !errors.Is(err, errStepCond) {
		return fmt.Sprintf("block %d: the composer does not serve it on this device (%v)", li, err)
	}
	return ""
}

// recHeld says linear block l's recurrent state is where the composer's
// form steps it: in the block's pool of slots of the delta rule's state
// and any tail its graph states, at the block's own slot (layer.recS, not
// the scratch's plan, which is its set's first block's), the step's recurrent descriptor naming
// each run's slots -- a decode's one row, a prompt chunk's rows as one run, a ragged step's
// sequences a run each. A pool of two halves is read in one and written in
// the other; a pool of one shared half is stepped in place, through the
// composer's own descriptor (bs.cRows).
func (g *devTier) recHeld(l *layer, bs *blockScratch) bool {
	return l.pool != nil && bs.dRows != nil && (l.pool.s[1] != nil || g.recShared && bs.cRows != nil) &&
		slotsArePools(l.graph, l.recS)
}

// slotsArePools says every op of graph gr over the recurrent state that
// states its slot (its Span, floats a sequence) states the pool's, n: the
// composer steps a slot of max(rule, Span) floats (composer.slotLen), so a
// slot stated otherwise reads another sequence's row.
func slotsArePools(gr *graph.Graph, n int) bool {
	if gr == nil {
		return true
	}
	for _, o := range gr.Ops {
		if o.Attr.Span != 0 && slices.ContainsFunc(o.Reads, func(r graph.StateRef) bool { return r.State == graph.StateRecState }) &&
			o.Attr.Span != n {
			return false
		}
	}
	return true
}

// bindRec binds linear block l's step in sv to session sid's half of its
// pool, read, and the other half, written, as emitLinear does -- in the
// shared form the one half both, through the composer's descriptor -- or
// says it cannot: the session holds no seat in the pool.
func (g *devTier) bindRec(sv *servedPart, bs *blockScratch, sid uint64, l *layer) bool {
	par, has := g.stepPar(sid, l)
	if !has || l.pool == nil {
		return false
	}
	t := sv.sl.tables
	if g.keeping {
		k := g.kept
		if k == nil || k.s[l] == nil {
			return false
		}
		t[tableKey(composer.TableRecKeep)], t[tableKey(composer.TableRecConvKeep)] = k.s[l], k.c[l]
	}
	t[tableKey(composer.TableRecConv)], t[tableKey(composer.TableRecConvOut)] = l.pool.c[par], l.pool.c[1-par]
	if g.recShared {
		if bs.cRows == nil {
			return false
		}
		t[tableKey(composer.TableRecState)], t[tableKey(composer.TableRecStateOut)], t[tableKey(composer.TableRecRows)] = l.pool.s[0], l.pool.s[0], bs.cRows
		return true
	}
	t[tableKey(composer.TableRecState)], t[tableKey(composer.TableRecStateOut)] = l.pool.s[par], l.pool.s[1-par]
	return true
}

// servedStep is block li's served part at this step of R rows and the
// lane's instance it launches in, nil where the budget does not hold the
// instance of a prompt's form.
// A form that reads x in the kernel writing its output is written apart, in
// bs.h, and copied over x after (servedCopy): cp is that copy, nil where the
// form writes over x.
func (g *devTier) servedStep(bs *blockScratch, l *layer, li int, p *nn.LayerPlan, R int, one bool) (sv *servedPart, inst *partInst, cp *servedPart, err error) {
	if l.nonCausal {
		return g.runStep(bs, l, li, p, R)
	}
	rcs := bs.cs
	qOff := bs.zero
	if R > 1 {
		qOff = bs.roff
	}
	var run []backend.Buf
	keys := p.MaxSeq
	if bs.inPasses(l) {
		if run, err = g.runBufs(bs, l, li); err != nil {
			if !g.prewarming {
				g.noteRoom(err)
			}
			return nil, nil, nil, fmt.Errorf("%w: %w", errStreamForm, err)
		}
		keys = g.passKeys(bs, keys)
	}
	sv, err = g.servedBlockAs(l, li, rcs, g.kvp.layers[g.viewKey(l.kvSrc)], bs.pkv.pRow, g.windowDesc(bs.pkv, l), qOff, bs.calls, bs.dRows, keys, g.kvp.p, R,
		rowSeqs(R, one), run, bs)
	if err != nil {
		if run != nil {
			err = fmt.Errorf("%w: %w", errStreamForm, err)
		}
		return nil, nil, nil, err
	}
	if sv.f.apart(len(l.graph.Out)) {
		if cp, err = g.servedCopy(bs, R); err != nil {
			return nil, nil, nil, err
		}
	}
	if R == 1 && run == nil {
		return sv, sv.inst, cp, nil
	}
	return sv, g.promptInst(bs, sv.f), cp, nil
}

// blockIO is what block l's served part sv reads and writes at a step of R
// rows on bs: x and the rows' per-layer inputs (blockServes) in, from the
// element sv's form reads them at (sideFrom), x out -- h where a
// copy follows (apart) -- the cut where l is a first half, each stream's
// rows at its offset in x where its graph has several, and the rows of ones
// then zeros a split's input reads where the card runs the step whole
// (layer.share). A step and the placement's persistent plan (persistPlace)
// both bind from here, so the plan is composed over what the step binds. in
// and out are the caller's, and bs.shareIn is grown once, so a step
// allocates nothing. Callers hold g.mu.
func (g *devTier) blockIO(s backend.Session, bs *blockScratch, l *layer, sv *servedPart, apart bool, R int, in *[2]backend.Buf, out *[1]backend.Buf) ([]backend.Buf, []backend.Buf, error) {
	*in = [2]backend.Buf{bs.x, bs.pleIn}
	*out = [1]backend.Buf{bs.x}
	if apart {
		out[0] = bs.h
	}
	if l.cut > 0 {
		if err := g.cutScratch(bs, R*l.cut*4); err != nil {
			return nil, nil, err
		}
		out[0] = bs.cut
	}
	ins, outs := in[:], out[:]
	streams := len(l.graph.Out)
	if l.cut > 0 {
		streams = bs.p.Streams()
	}
	if streams > 1 {
		var err error
		if apart {
			ins, outs, err = bs.servedStreamsApart(R, streams)
		} else {
			ins, outs, err = bs.servedStreams(R, streams)
		}
		if err != nil {
			return nil, nil, err
		}
		if l.cut > 0 {
			outs = out[:]
		}
	}
	if sv != nil && sv.sl.sideAt > 0 {
		v, err := bs.sideView(sv.sl.sideAt)
		if err != nil {
			return nil, nil, err
		}
		bs.sideIns = append(bs.sideIns[:0], ins...)
		bs.sideIns[streams] = v
		ins = bs.sideIns
	}
	if l.share < 0 {
		return ins, outs, nil
	}
	if err := g.shareScratch(s, bs, l.shareK, l.shareW); err != nil {
		return nil, nil, err
	}
	bs.shareIn = append(bs.shareIn[:0], ins[:min(len(ins), l.share)]...)
	for len(bs.shareIn) < l.share {
		bs.shareIn = append(bs.shareIn, nil)
	}
	bs.shareIn = append(bs.shareIn, bs.shareOff)
	return bs.shareIn, outs, nil
}

// shareScratch makes bs hold a split's input of w floats a row, its first k
// the mask (graph.SplitAdd), at every row bs runs: shareOff, the rows a
// step the card runs whole reads, each k ones then zeros, written through
// s where a session is open. Allocated at the first block reading one, and
// again where a block's widths differ, outside a capture (errServedCold).
func (g *devTier) shareScratch(s backend.Session, bs *blockScratch, k, w int) error {
	n := max(bs.rows, 1) * w * 4
	if bs.shareOff != nil && bs.shareK == k && bs.shareW == w && bs.shareBytes >= n {
		return nil
	}
	if g.capturing {
		// Its rows' upload has no place in a capture: the call is issued
		// unrecorded, and the next captured.
		return errServedCold
	}
	if bs.shareOff != nil {
		bs.shareOff.Free()
		bs.shareOff = nil
	}
	bs.shareBytes, bs.shareK, bs.shareW = 0, 0, 0
	b, err := g.alloc(n)
	if err != nil {
		g.NoRoom++
		return fmt.Errorf("tier: a split's input of %d rows: %w", max(bs.rows, 1), err)
	}
	off := make([]float32, n/4)
	for r := 0; r < len(off); r += w {
		for j := range k {
			off[r+j] = 1
		}
	}
	if s != nil {
		err = s.WriteAt(b, 0, f32b(off))
	} else {
		err = b.Write(f32b(off))
	}
	if err != nil {
		b.Free()
		return err
	}
	bs.shareOff, bs.shareBytes, bs.shareK, bs.shareW = b, n, k, w
	return nil
}

// shareOnScratch makes bs's shareOn, the rows of a split's input a split
// step writes (splitIn), hold n bytes: allocated at the first split and
// grown at a wider one.
func (g *devTier) shareOnScratch(bs *blockScratch, n int) error {
	if bs.shareOnBytes >= n {
		return nil
	}
	if bs.shareOn != nil {
		bs.shareOn.Free()
		bs.shareOn, bs.shareOnBytes = nil, 0
	}
	b, err := g.alloc(n)
	if err != nil {
		g.NoRoom++
		return fmt.Errorf("tier: a split step's input: %w", err)
	}
	bs.shareOn, bs.shareOnBytes = b, n
	return nil
}

// errStreamForm names a block whose form over passes did not form: its step
// fails with it, as any form's that does not build.
const errStreamForm tierError = "the composed block over passes"

// servedCopy is the copy of a block's output from bs.h over x at a step of
// rows, formed through the composer like any other part, for a form that
// cannot write its output over x (partForm.apart). bs.h holds every step
// row at the residual's width, its streams laid out as x's
// (servedStreamsApart), so one copy of rows rows of that width moves them
// all.
func (g *devTier) servedCopy(bs *blockScratch, rows int) (*servedPart, error) {
	if rows > bs.rows {
		return nil, fmt.Errorf("tier: a block output of %d rows apart from x, where the scratch holds %d", rows, bs.rows)
	}
	return g.servedRowCopy(bs.p.ResidW(), rows)
}

// prewarmComposed forms every placed block's part and the head's at
// placement, as prewarmDecodePlans builds the decode plans: a form met first
// at a token compiles inside it. Callers hold g.mu.
func (g *devTier) prewarmComposed() {
	g.prewarmComposedTables()
	for li := range g.layers {
		g.eachHistType(li, func() { g.prewarmComposedBlock(li, false) })
	}
	g.prewarmComposedHead(false)
	g.prepRowsReserved()
}

// prewarmComposedBlock forms block li's part where the composer serves it:
// at the placement, and at every placement of the block after it (a move, a
// seam grown back), which a step would otherwise meet first. A form that
// does not build, or does not fit, is the block's reason to be declined,
// named in LastErr; the other blocks still form.
// Callers hold g.mu.
func (g *devTier) prewarmComposedBlock(li int, narrow bool) (roomless string) {
	if l := g.layers[li]; l != nil && l.nonCausal {
		g.prewarming = true
		defer func() { g.prewarming = false }()
		return g.prewarmNonCausal(li)
	}
	// A sliding block of a split model forms over the sliding set's table.
	defer g.useGeom(g.enterGeomOf(li))
	bs, l := g.bs, g.layers[li]
	if g.NoPromptPrewarm || bs == nil || bs.pkv == nil || l == nil {
		return ""
	}
	// A model with no attention block has no pool from its placement
	// (pagedLayer); its first step would make one and form there.
	g.kvPages()
	g.prewarming = true
	defer func() { g.prewarming = false }()
	if g.blockServes(l, li, &bs.p, bs, false) == nil {
		rcs := bs.cs
		serve := func() (*servedPart, error) {
			return g.servedBlock(l, li, rcs, g.kvp.layers[g.viewKey(l.kvSrc)], bs.pkv.pRow, g.windowDesc(bs.pkv, l), bs.zero, bs.calls, bs.dRows, bs.p.MaxSeq,
				g.kvp.p, 1, 0, bs)
		}
		sv, err := serve()
		// At a placement the prompt's reserved width gives way first, as it
		// does to the prompt part (fitReserved).
		for narrow && err != nil && errors.As(err, new(partRoomError)) && g.narrowReserved(fmt.Sprintf("block %d's composed buffers", li)) {
			sv, err = serve()
		}
		if errors.Is(err, errFormedAhead) {
			// Asked ahead: its copy and its forms over passes beside it, and
			// the prompt's below.
			g.servedCopy(bs, 1)
			if l.stream != nil && bs.rows == 1 {
				g.servedRowCopy(bs.p.ResidW(), 1)
			}
			g.passesRoomless(l, li, bs, false, "")
		} else if err != nil {
			g.fail("the composed block: " + err.Error())
			if errors.As(err, new(partRoomError)) {
				return fmt.Sprintf("block %d: its composed part does not fit beside the blocks placed (%s)", li, err)
			}
			return fmt.Sprintf("block %d: its composed part does not build on this device (%s)", li, err)
		} else {
			if sv.f.apart(len(l.graph.Out)) {
				if _, err := g.servedCopy(bs, 1); err != nil {
					g.fail("the composed block's copy: " + err.Error())
				}
			}
			g.prewarmChain(bs)
			if l.stream != nil {
				g.prewarmCard(bs)
			}
			if why := g.passesRoomless(l, li, bs, narrow, "the composed block over passes: "); why != "" {
				return why
			}
			if !g.codeOnly {
				g.persistPlace(bs, l, li)
			}
		}
	}
	// Every prompt width the lane holds a scratch for, and a ragged step's:
	// its first chunk or step forms and allocates nothing.
	for _, bb := range g.bbs {
		g.prewarmPromptBlock(bb, li)
		g.prewarmChain(bb)
	}
	if g.ahead != nil {
		return ""
	}
	// A block formed from its plan narrows nothing: its prompt part that
	// does not fit is its reason to hold no code here.
	if g.codeOnly {
		for _, bb := range g.bbs {
			if bb.instNoRoom {
				return fmt.Sprintf("block %d: its composed prompt part at %d rows does not fit beside the blocks placed", li, bb.rows)
			}
		}
	} else {
		g.fitReserved()
	}
	// Every other lane's instance too: a session's first step after a move
	// forms nothing.
	g.eachLane(func(o *lane) {
		if o == g.lane {
			return
		}
		if err := g.spreadParts(g.lane, o, l.graph); err != nil {
			g.fail("a lane's composed block: " + err.Error())
		}
		if kg := g.keepGraphs[l.graph]; l.speculates && kg != nil {
			if err := g.spreadParts(g.lane, o, kg); err != nil {
				g.fail("a lane's composed keep form: " + err.Error())
			}
		}
		for _, gr := range g.copyGraphs {
			if err := g.spreadParts(g.lane, o, gr); err != nil {
				g.fail("a lane's composed copy: " + err.Error())
			}
		}
	})
	return ""
}

// prewarmPromptBlock forms block li's part at the rows of bb, a prompt
// width's scratch, where the composer serves it, and the scratch's instance
// of its form. Callers hold g.mu and say whether this is the placement's
// (g.prewarming).
func (g *devTier) prewarmPromptBlock(bb *blockScratch, li int) {
	l := g.layers[li]
	if l == nil || bb == nil {
		return
	}
	// Its form over passes too, as main's staged prefill holds its planes
	// from the placement: a chunk over evicted history forms nothing.
	if was := g.LastErr; g.promptServed(l, li, bb) && (!l.linear || l.withAttn) && !g.streamServed(l, li, bb) && g.LastErr != was {
		g.fail("the composed prompt block over passes: " + g.LastErr)
	}
}

// promptRoomless is why block li, which the composer serves, has no prompt
// part or no form over passes at the reserved width for want of room, or ""
// where it has both, the composer does not serve it, or what failed was not
// room. Callers hold g.mu.
func (g *devTier) promptRoomless(li int) string {
	defer g.useGeom(g.enterGeomOf(li))
	// A placement's: what promptServed forms here is formed at it.
	was := g.prewarming
	g.prewarming = true
	defer func() { g.prewarming = was }()
	bb, l := g.bbs[g.promptW], g.layers[li]
	if bb == nil || l == nil || g.blockServes(l, li, &bb.p, bb, true) != nil {
		return ""
	}
	bb.instNoRoom = false
	if g.promptServed(l, li, bb) {
		return g.passesRoomless(l, li, bb, true, "the composed prompt block over passes: ")
	}
	if !bb.instNoRoom {
		return ""
	}
	return fmt.Sprintf("block %d: its composed prompt part does not fit beside the blocks placed (%s)", li, g.LastErr)
}

// passesRoomless is why block l has no instance of its form over passes at
// bs's rows for want of room, or "" where it has one, it reads no history,
// or what failed was not room (named in LastErr after prefix). A step over
// evicted history meets the form and its instance as the placement made
// them, so a placement that cannot hold the instance declines the block as
// it does for its own part, the reserved width narrowing first where
// narrow. bs is the decode scratch or the reserved width's, which a
// narrowing builds again. Callers hold g.mu.
func (g *devTier) passesRoomless(l *layer, li int, bs *blockScratch, narrow bool, prefix string) string {
	if l.linear && !l.withAttn {
		return ""
	}
	reserved := bs != g.bs
	for {
		was := g.LastErr
		bs.instNoRoom = false
		if g.streamServed(l, li, bs) {
			return ""
		}
		// A form that failed earlier was named then: prefixed once.
		if g.LastErr != was {
			g.fail(prefix + g.LastErr)
		}
		if !bs.instNoRoom {
			return ""
		}
		why := g.LastErr
		if !narrow || !g.narrowReserved(fmt.Sprintf("block %d's composed buffers over passes", li)) {
			return fmt.Sprintf("block %d: its composed part over passes does not fit beside the blocks placed (%s)", li, why)
		}
		if reserved {
			if bs = g.bbs[g.promptW]; bs == nil {
				return ""
			}
		}
	}
}

// passesHeld reports whether bs holds an instance of each of block l's
// forms over passes streamServed makes at its rows, asking nothing of the
// composer. Callers hold g.mu.
func (g *devTier) passesHeld(l *layer, bs *blockScratch) bool {
	for _, seqs := range [...]int{1, 0} {
		if seqs == 1 && bs.rows == 1 || seqs == 0 && bs.rows > 1 && !g.raggedAt(bs) {
			continue
		}
		sv := g.served[g.blockKey(l, g.kvp.layers[g.viewKey(l.kvSrc)], g.passKeys(bs, bs.p.MaxSeq), g.kvp.p, bs.rows, seqs, true, bs)]
		if sv == nil || bs.prompt[sv.f] == nil {
			return false
		}
	}
	return true
}

// passesUnheld counts the placed blocks reading a history that hold no
// instance of their form over passes at the decode scratch's rows or the
// reserved width's (Stats.PassesUnheld). Callers hold g.mu.
func (g *devTier) passesUnheld() int {
	if g.kvp == nil || g.NoPromptPrewarm {
		return 0
	}
	defer g.useGeom(g.geoCur)
	n := 0
	for li, l := range g.layers {
		if l == nil || !l.ok || l.nonCausal || l.linear && !l.withAttn {
			continue
		}
		if g.geoUsed {
			g.useGeom(g.geomFor(li, li+1))
		}
		for _, bs := range [...]*blockScratch{g.bs, g.reservedFor(nn.ComposedPrompt)} {
			if bs == nil || bs.pkv == nil || g.blockServes(l, li, &bs.p, bs, bs != g.bs) != nil {
				continue
			}
			if !g.passesHeld(l, bs) {
				n++
				break
			}
		}
	}
	return n
}

// promptServed reports whether the composer serves block li of a prompt call
// or a ragged step at bb's rows (rowsForms, blockServes): its form formed and
// the scratch's instance of it held, both made here where they are not,
// outside the submission. Callers hold g.mu.
func (g *devTier) promptServed(l *layer, li int, bb *blockScratch) bool {
	if bb.rows < 2 || bb.pkv == nil || g.kvp == nil ||
		g.blockServes(l, li, &bb.p, bb, true) != nil {
		return false
	}
	rcs := bb.cs
	// A call's rows are one sequence's in position order (a prompt's
	// chunk), or at the ragged step's width any sequences': a form each,
	// both formed here.
	for _, seqs := range [...]int{1, 0} {
		if seqs == 0 && !g.raggedAt(bb) {
			continue
		}
		sv, err := g.servedBlock(l, li, rcs, g.kvp.layers[g.viewKey(l.kvSrc)], bb.pkv.pRow, g.windowDesc(bb.pkv, l), bb.roff, bb.calls, bb.dRows,
			bb.p.MaxSeq, g.kvp.p, bb.rows, seqs, bb)
		if errors.Is(err, errFormedAhead) {
			// Whether the form writes apart from x is known once it is
			// formed: the copy that would take its output is asked beside it.
			g.servedCopy(bb, bb.rows)
			continue
		}
		if err != nil {
			// A form that failed earlier was named then (servedFor).
			if !errors.Is(err, errFormedEarlier) {
				g.fail("the composed prompt block: " + err.Error())
			}
			bb.instNoRoom = bb.instNoRoom || errors.As(err, new(partRoomError))
			return false
		}
		if sv.f.apart(len(l.graph.Out)) {
			if _, err := g.servedCopy(bb, bb.rows); err != nil {
				g.fail("the composed prompt block's copy: " + err.Error())
				return false
			}
		}
		// A block's part formed from its plan holds no buffers (composeCode).
		if !g.codeOnly && g.promptInst(bb, sv.f) == nil {
			return false
		}
	}
	if l.speculates && bb == g.bbs[g.promptW] {
		g.prewarmKeepForm(bb, li)
	}
	if bb.inPasses(l) && !g.streamServed(l, li, bb) {
		return false
	}
	return true
}

// streamServed reports whether the composer serves block li at bb's rows
// over a history read in passes: its forms over passes (servedStep's where
// the call's history streams) formed, one a sequences form the rows take,
// and the scratch's instance of each held, made here where they are not.
// Callers hold g.mu, outside any submission.
func (g *devTier) streamServed(l *layer, li int, bb *blockScratch) bool {
	run, err := g.runBufs(bb, l, li)
	if err != nil {
		g.fail(err.Error())
		bb.instNoRoom = bb.instNoRoom || errors.As(err, new(partRoomError))
		return false
	}
	rcs, qOff := bb.cs, bb.zero
	if bb.rows > 1 {
		qOff = bb.roff
	}
	for _, seqs := range [...]int{1, 0} {
		if seqs == 1 && bb.rows == 1 || seqs == 0 && bb.rows > 1 && !g.raggedAt(bb) {
			continue
		}
		sv, err := g.servedBlockAs(l, li, rcs, g.kvp.layers[g.viewKey(l.kvSrc)], bb.pkv.pRow, g.windowDesc(bb.pkv, l), qOff, bb.calls, bb.dRows,
			g.passKeys(bb, bb.p.MaxSeq), g.kvp.p, bb.rows, seqs, run, bb)
		if errors.Is(err, errFormedAhead) {
			g.servedCopy(bb, bb.rows)
			continue
		}
		if err != nil {
			if !errors.Is(err, errFormedEarlier) {
				g.fail(err.Error())
			}
			bb.instNoRoom = bb.instNoRoom || errors.As(err, new(partRoomError))
			return false
		}
		if sv.f.apart(len(l.graph.Out)) {
			if _, err := g.servedCopy(bb, bb.rows); err != nil {
				g.fail(err.Error())
				bb.instNoRoom = bb.instNoRoom || errors.As(err, new(partRoomError))
				return false
			}
		}
		// A block's part formed from its plan holds no buffers (composeCode).
		if !g.codeOnly && g.promptInst(bb, sv.f) == nil {
			return false
		}
	}
	return true
}

// rowSeqs is the sequences a call of R rows is of as its form states them
// (composer.Step.Seqs): 1 where its rows are one sequence's in position order,
// else 0, a row each.
func rowSeqs(R int, one bool) int {
	if R > 1 && one {
		return 1
	}
	return 0
}

// rowsKind is the part a call of R rows asks of the composer for its
// blocks: a prompt's chunk, or a call of rows that is not a ragged step, is
// nn.ComposedPrompt's; a ragged decode step's rows and a one-row step are
// nn.ComposedBlock's.
func (g *devTier) rowsKind(R int, rag bool) nn.Part {
	if (R > 1 || g.prompt) && (!rag || g.prompt) {
		return nn.PartPrompt
	}
	return nn.PartBlock
}

// promptForms forms every placed block's part at bb's rows where the
// composer serves it, with bb's instance of its form: a scratch built for a
// chunk (keepExact) allocates here, outside the submission, and a block
// placed after the placement's width loop (a seam grown back) forms here, as
// the walk compiles the tier's own kernels for it. At a placement
// (reserveScratch) that is the placement's forming. Callers hold g.mu.
func (g *devTier) promptForms(bb *blockScratch) {
	if bb == nil || bb.rows < 2 {
		return
	}
	was := g.prewarming
	g.prewarming = was || g.reserving
	defer func() { g.prewarming = was }()
	g.formTables(bb)
	// The input rows at bb's rows, where the composer gathers a chunk's.
	if bs := g.bs; bs != nil && bs.embedServes() == nil && g.embedBufs(bs) {
		if _, err := g.servedEmbed(bs, bb.rows); err != nil && !errors.Is(err, errFormedAhead) {
			g.fail("the composed input rows: " + err.Error())
		}
	}
	for li := range g.layers {
		// A block of another geometry forms at its own set's scratch of
		// these rows: the current set's holds this set's rotary alone, and
		// a sliding block's second table would bind nothing.
		if g.geoUsed && g.geomFor(li, li+1) != g.geoCur {
			prev := g.enterGeomOf(li)
			g.eachHistType(li, func() { g.prewarmPromptBlock(g.bbs[bb.rows], li) })
			g.useGeom(prev)
			continue
		}
		g.eachHistType(li, func() { g.prewarmPromptBlock(bb, li) })
	}
}

// raggedAt says the composer serves a ragged step's rows, any sequences'
// mixed, at batched scratch bb's rows: the server's step width, or the
// reserved width a ragged step runs in (reserveScratch).
func (g *devTier) raggedAt(bb *blockScratch) bool {
	return bb != nil && (g.stepW > 0 && bb.rows == g.stepW || bb == g.reservedFor(nn.ComposedBlock))
}

// keyBound is a block form's key bound for a session of maxSeq positions.
func keyBound(maxSeq int) int { return (maxSeq + scoreGrain - 1) / scoreGrain * scoreGrain }

// prewarmComposedHead forms the head's part where the composer serves it,
// at placement and again at PrepHead, which a model calls after placing its
// blocks: a head met first at a token formed inside it. Callers hold g.mu.
func (g *devTier) prewarmComposedHead(narrow bool) (roomless string) {
	bs := g.bs
	// The sampler's parts are the head's: a scratch the head left keeps its
	// graphs, and a block placed there forms none of them.
	sampled := bs != nil && bs.head != nil
	if !g.NoPromptPrewarm && sampled && bs.sampleGraph != nil && g.argmaxOut != nil {
		g.prewarming = true
		if _, err := g.servedSample(bs.sampleGraph); err != nil {
			g.fail("the composed sample: " + err.Error())
		}
		g.prewarming = false
	}
	// A ragged step's tokens at each width the lane holds a scratch for,
	// where the caller states ragged steps (Config.StepRows).
	if !g.NoPromptPrewarm && g.StepRows > 0 && sampled && bs.sampleGraph != nil {
		g.prewarming = true
		for w, bb := range g.bbs {
			// Over the rows the per-row logits hold (headRows), as the step
			// samples them (bs.ragRows).
			if bb != nil {
				w = g.headRows(bb, bs.head.nrows)
			}
			if _, err := g.servedSampleAt(bs.sampleGraph, w); err != nil {
				g.fail("the composed rows sample: " + err.Error())
			}
			if g.argmaxOut != nil {
				g.prepRowWalk(w)
			}
		}
		g.prewarming = false
	}
	// The sampler's walk and the label pick, one form each whatever k, the
	// cuts, the history and the labels.
	if !g.NoPromptPrewarm && sampled && g.argmaxOut != nil {
		g.prewarming = true
		for _, gr := range [...]*graph.Graph{bs.sampleWalk, bs.pickGraph} {
			if gr == nil {
				continue
			}
			if _, err := g.servedSample(gr); err != nil {
				g.fail("the composed sampler's walk or the label pick: " + err.Error())
			}
		}
		g.prewarming = false
	}
	// The input rows at one row, at every prompt width the lane holds a
	// scratch for, and at every exact width a chunk's scratch is cut to
	// (keepExact), as prewarmPromptWidths forms the blocks'.
	if !g.NoPromptPrewarm && bs != nil && bs.embedServes() == nil && g.embedBufs(bs) {
		g.prewarming = true
		form := func(rows int) {
			if _, err := g.servedEmbed(bs, rows); err != nil {
				g.fail("the composed input rows: " + err.Error())
			}
		}
		form(1)
		for w := range g.bbs {
			form(w)
		}
		if g.promptsReserved() && g.bbs[batchWidth] == nil {
			form(batchWidth)
		}
		if grain := g.promptGrain(); !g.NoExactPrompt && grain > 0 && !g.promptsReserved() {
			for w := grain; w < g.promptW; w += grain {
				form(w)
			}
		}
		g.prewarming = false
	}
	if g.NoPromptPrewarm || bs == nil || bs.head == nil ||
		bs.headsServe(bs.hVecs) != nil {
		return
	}
	g.prewarming = true
	defer func() { g.prewarming = false }()
	for _, f := range bs.heads {
		_, err := g.servedHead(bs, f, bs.hVecs, 1)
		for narrow && err != nil && errors.As(err, new(partRoomError)) && g.narrowReserved("the composed head's buffers") {
			_, err = g.servedHead(bs, f, bs.hVecs, 1)
		}
		if err != nil {
			g.fail("the composed head: " + err.Error())
			if errors.As(err, new(partRoomError)) {
				return fmt.Sprintf("the composed head does not fit beside the blocks placed (%s)", err)
			}
		}
	}
	if bs.pickHead != nil {
		if _, err := g.servedPickHead(bs, bs.hVecs); err != nil {
			g.fail("the composed pick head: " + err.Error())
		}
	}
	// A head over rows at each width the lane holds a scratch for, its rows
	// a call's (composer.CallRows) and no more than the per-row logits hold
	// (headRows): a step of any count of wanted rows forms nothing.
	// A width past them takes its wanted rows a chunk at a time into a
	// staging set of the head's rows (headChunk), the take formed here too.
	for w, bb := range g.bbs {
		H := w
		if bb != nil {
			H = g.headRows(bb, bs.head.nrows)
		}
		for _, f := range bs.heads {
			if _, err := g.servedHead(bs, f, bs.hVecs, H); err != nil {
				g.fail("the composed rows head: " + err.Error())
				return
			}
		}
		// The greedy tokens of those rows (ragTokens). A tier whose steps are
		// not stated (Config.StepRows) builds the rows' logits at the first
		// chunk that wants them (prepRowsHead), and forms nothing then.
		if g.ragSampleServes() {
			if _, err := g.servedSampleAt(bs.sampleGraph, H); err != nil {
				g.fail("the composed rows sample: " + err.Error())
				return
			}
		}
		if bb != nil && H < bb.rows {
			if bb.headReq == nil {
				w := g.scratchWin()
				var err error
				bb.headReq, err = g.alloc(4 * (composer.RequestRows + H))
				w.close()
				if err != nil {
					g.fail(fmt.Sprintf("the composed take of %d of %d rows: its request: %v", H, bb.rows, err))
					return
				}
			}
			if _, err := g.servedRowTakeOf(bb.headReq, bs.p.NEmbd, bb.rows, H); err != nil {
				g.fail(fmt.Sprintf("the composed take of %d of %d rows: %v", H, bb.rows, err))
				return
			}
		}
	}
	return
}

// poolHistory is how a pool layer of geometry k lays out its pages for the
// composer: keys by dimension and values by position, binary16 where the
// layer holds them so; a latent layer's one row a position, its value the
// row itself; a typed layer's rows by position as the type's words.
func poolHistory(k kvGeom) composer.History {
	switch {
	case k.typed():
		return composer.History{Keys: k.pool, Values: k.pool, ValuesInKeys: k.mla}
	case k.mla:
		return composer.History{ValuesInKeys: true}
	}
	return composer.History{Keys: composer.Pool{ByDim: true}, Values: composer.Pool{}}
}

// entryHistory is how a pool of a history past a block's rows lays out its
// pages for the composer: an entry's row a position, its values beside its
// keys where they are not its keys, as historyMigrate reads them.
func entryHistory(k kvGeom) composer.History {
	return composer.History{Keys: k.pool, Values: k.pool, ValuesInKeys: k.mla, Period: k.period}
}

// bindHists binds into t every history block src keeps past its rows,
// history h's keys, values and pages as the composer's tables of instance h.
// Callers hold g.mu.
func (g *devTier) bindHists(t map[composer.TableKey]backend.Buf, src int) {
	if g.kvp == nil {
		return
	}
	for h := 1; h < g.kvp.blockHists(src); h++ {
		pe := g.kvp.layers[histKey(g.viewKey(src), h)]
		if pe == nil {
			continue
		}
		t[composer.TableKey{Table: composer.TableKeys, Instance: h}] = pe.k
		t[composer.TableKey{Table: composer.TablePages, Instance: h}] = pe.tab
		if !pe.geom.mla {
			t[composer.TableKey{Table: composer.TableValues, Instance: h}] = pe.v
		}
	}
}

// moreOf is the pool of the history r names, nil where the tier holds none.
func (g *devTier) moreOf(r graph.HistoryRead) *kvLayerPool {
	if g.kvp == nil {
		return nil
	}
	return g.kvp.layers[histKey(g.viewKey(r.Block), r.Hist)]
}

// bindMore binds into t every other block's history block l reads past
// its history block's (layer.kvMore), read j's keys, values and pages as
// the composer's tables of instance nh+j, nh the histories its history
// block keeps (composer.Request.Bound). Callers hold g.mu.
func (g *devTier) bindMore(t map[composer.TableKey]backend.Buf, l *layer, nh int) {
	for j, r := range l.kvMore {
		pe := g.moreOf(r)
		if pe == nil {
			continue
		}
		t[composer.TableKey{Table: composer.TableKeys, Instance: nh + j}] = pe.k
		t[composer.TableKey{Table: composer.TablePages, Instance: nh + j}] = pe.tab
		if !pe.geom.mla {
			t[composer.TableKey{Table: composer.TableValues, Instance: nh + j}] = pe.v
		}
	}
}

// servedBlock is block li served whole at a step of R rows: its graph formed
// as one unit on the block's weights and vectors by role, its rotary table
// cs and its history in the tier's pool layer pl, through the rows'
// descriptors, a windowed attention through rowsW
// (pagedScratch.windowDesc), for a session of maxSeq positions.
//
// The form is the session's: its attention runs as many trips as each row's
// live positions need, a count it reads at run time (composer.Trips), so the
// session's capacity is its key bound and no position compiles a form. A
// prompt chunk's form is its width's, as the tier's kernels are.
func (g *devTier) servedBlock(l *layer, li int, cs backend.Buf, pl *kvLayerPool, rows, rowsW, qOff, calls, rec backend.Buf, maxSeq, page, R, seqs int,
	bs *blockScratch) (*servedPart, error) {
	return g.servedBlockAs(l, li, cs, pl, rows, rowsW, qOff, calls, rec, maxSeq, page, R, seqs, nil, bs)
}

// servedBlockAs is servedBlock, its history read in passes where run, the
// running partial's buffers, is set (composer.History.Passes).
func (g *devTier) servedBlockAs(l *layer, li int, cs backend.Buf, pl *kvLayerPool, rows, rowsW, qOff, calls, rec backend.Buf, maxSeq, page, R, seqs int,
	run []backend.Buf, bs *blockScratch) (*servedPart, error) {
	sk := g.blockKey(l, pl, maxSeq, page, R, seqs, run != nil, bs)
	kind, bg, keys, context := sk.kind, sk.graph, sk.keys, sk.context
	// A linear block holds no history, unless it attends too: its state is
	// its pool's (bindRec).
	var kk, kv, tab backend.Buf
	var geom kvGeom
	if pl != nil && (!l.linear || l.withAttn) {
		kk, kv, tab, geom = pl.k, pl.v, pl.tab, pl.geom
	}
	// A block reads each history its history's block keeps past its rows
	// as that history's index.
	nh := 1
	if g.kvp != nil {
		nh = g.kvp.blockHists(l.kvSrc)
	}
	build := func() (composedPart, error) {
		// The request names no block: blocks of one structure and formats
		// share a form, each launched on its own bindings, one after
		// another on the device's queue -- the piece of the side inputs a
		// block reads among them (sideFrom).
		gr := *bg
		gr.Block = 0
		at := 0
		if bs != nil && bs.pleIn != nil {
			gr.Ops, at = sideFrom(bg)
		}
		sl := composedPart{kind: kind, graph: &gr, sideAt: at, formats: map[jlm.Role]jlm.Type{},
			weights: map[jlm.Role]*resident{}, vectors: map[jlm.Role]backend.Buf{},
			tables: map[composer.TableKey]backend.Buf{tableKey(composer.TableAngles): cs, tableKey(composer.TableKeys): kk, tableKey(composer.TableValues): kv, tableKey(composer.TablePages): tab, tableKey(composer.TableRows): rows,
				tableKey(composer.TableWindows): rowsW, tableKey(composer.TableQOff): qOff, tableKey(composer.TableCall): calls},
			history: poolHistory(geom), rowTabs: l.rowTabs,
			keys: keys, page: page, seqs: seqs, paged: l.paged(), strides: l.strides(), context: context}
		for h := 1; h < nh; h++ {
			var eh composer.History
			if pe := g.kvp.layers[histKey(g.viewKey(l.kvSrc), h)]; pe != nil {
				eh = entryHistory(pe.geom)
			}
			sl.more = append(sl.more, eh)
		}
		for _, r := range l.kvMore {
			var eh composer.History
			if pe := g.moreOf(r); pe != nil && r.Hist == 0 {
				eh = poolHistory(pe.geom)
			} else if pe != nil {
				eh = entryHistory(pe.geom)
			}
			sl.bound = append(sl.bound, eh)
		}
		g.bindHists(sl.tables, l.kvSrc)
		g.bindMore(sl.tables, l, nh)
		if run != nil {
			sl.history.Passes = true
			for i := range sl.more {
				sl.more[i].Passes = true
			}
			for i := range sl.bound {
				sl.bound[i].Passes = true
			}
			sl.tables[tableKey(composer.TableRunIn)], sl.tables[tableKey(composer.TableRunOut)] = run[0], run[1]
			if context > 0 {
				sl.tables[tableKey(composer.TableSelIn)], sl.tables[tableKey(composer.TableSelOut)] = bs.pkv.sel[0], bs.pkv.sel[1]
			}
		}
		g.bindRowTables(sl.tables, bs)
		if bs != nil {
			sl.rotaries = bs.p.Rotaries
		}
		g.bindRotaries(sl.tables, bs, cs, readsPlanes(l.graph))
		if l.linear && l.pool != nil {
			t := sl.tables
			// The shared form holds one half, stepped in place (bindRec).
			out := l.pool.s[1]
			if out == nil {
				out = l.pool.s[0]
			}
			t[tableKey(composer.TableRecState)], t[tableKey(composer.TableRecStateOut)], t[tableKey(composer.TableRecConv)], t[tableKey(composer.TableRecConvOut)] = l.pool.s[0], out, l.pool.c[0], l.pool.c[1]
			t[tableKey(composer.TableRecRows)] = rec
		}
		// A keep form formed at the placement holds the block's state where
		// a session's slots will be: every step keeping its rows binds the
		// session's (bindRec).
		if g.keeping && l.linear {
			ks, kc := sl.tables[tableKey(composer.TableRecState)], sl.tables[tableKey(composer.TableRecConv)]
			if k := g.kept; k != nil && k.s[l] != nil {
				ks, kc = k.s[l], k.c[l]
			}
			sl.tables[tableKey(composer.TableRecKeep)], sl.tables[tableKey(composer.TableRecConvKeep)] = ks, kc
		}
		for _, o := range l.graph.Ops {
			for _, w := range o.Weight {
				// A row table is read in its stated format, a call's
				// rows at a time (rowTable).
				if t := rowTableOf(l.rowTabs, w.Role); t != nil {
					sl.formats[w.Role] = t.typ
					continue
				}
				// A bank's bias is a row an expert, held as one vector.
				if w.Rows > 0 && (l.roleVector(w.Role) == nil || l.roleWeight(w.Role) != nil) {
					r := l.roleWeight(w.Role)
					if r == nil {
						return sl, fmt.Errorf("the composed block %d binds %v, which the tier holds no matrix for", li, w.Role)
					}
					t, ok := jlmType(r.t)
					if !ok {
						return sl, fmt.Errorf("the composed block %d: format %d of %v has no container type", li, r.t, w.Role)
					}
					sl.weights[w.Role], sl.formats[w.Role] = r, t
					continue
				}
				b := l.roleVector(w.Role)
				if b == nil {
					return sl, fmt.Errorf("the composed block %d binds %v, which the tier holds no vector for", li, w.Role)
				}
				// The tier holds every vector as float32, whatever the file.
				sl.vectors[w.Role], sl.formats[w.Role] = b, jlm.TypeF32
			}
		}
		return sl, nil
	}
	sv, err := g.servedFor(sk, build)
	if err == nil && sv.plan && !g.codeOnly {
		sv, err = g.boundAsFormed(li, sk, sv, build)
	}
	if err != nil {
		return nil, err
	}
	// Bound again every step: a page-in or a move replaces a block's buffers.
	for r := range sv.sl.weights {
		sv.sl.weights[r] = l.roleWeight(r)
	}
	sv.sl.rowTabs = l.rowTabs
	for r := range sv.sl.vectors {
		sv.sl.vectors[r] = l.roleVector(r)
	}
	// A kernel reading as a vector a role the part bound as a matrix (a map
	// over a 2-D vector) reads the block's vector of it.
	for _, args := range sv.f.args {
		for _, a := range args {
			if a.kind == partVector && sv.sl.vectors[a.role] == nil {
				if v := l.roleVector(a.role); v != nil {
					sv.sl.vectors[a.role] = v
				}
			}
		}
	}
	t := sv.sl.tables
	t[tableKey(composer.TableAngles)], t[tableKey(composer.TableKeys)], t[tableKey(composer.TableValues)], t[tableKey(composer.TablePages)], t[tableKey(composer.TableRows)], t[tableKey(composer.TableWindows)], t[tableKey(composer.TableQOff)] = cs, kk, kv, tab, rows, rowsW, qOff
	t[tableKey(composer.TableCall)] = calls
	g.bindHists(t, l.kvSrc)
	g.bindMore(t, l, nh)
	if run != nil {
		t[tableKey(composer.TableRunIn)], t[tableKey(composer.TableRunOut)] = run[0], run[1]
		if context > 0 {
			t[tableKey(composer.TableSelIn)], t[tableKey(composer.TableSelOut)] = bs.pkv.sel[0], bs.pkv.sel[1]
		}
	}
	if l.linear {
		t[tableKey(composer.TableRecRows)] = rec
	}
	g.bindRowTables(t, bs)
	g.bindRotaries(t, bs, cs, readsPlanes(l.graph))
	return sv, nil
}

// sideAlign is the elements a block's view of the rows' side inputs starts
// at a multiple of: 256 bytes, the most minStorageBufferOffsetAlignment
// the Vulkan specification allows, and a multiple of every other backend's.
const sideAlign = 64

// sideFrom is g's ops reading its side inputs (the input past its streams,
// nn.LayerPlan.SideW) from at, and at: where every reader of the side
// inputs is a slice, the piece the block reads (Gemma's per-layer inputs,
// one block's at its own offset) is bound as a view from at (blockIO), so
// the blocks that differ only in their piece share one form. g's ops and 0
// where the side inputs are read otherwise or from their start.
func sideFrom(g *graph.Graph) ([]graph.Op, int) {
	if len(g.In) != len(g.Out)+1 {
		return g.Ops, 0
	}
	v := g.In[len(g.Out)]
	if slices.Contains(g.Out, v) || g.Values[v].Elem != graph.ElemF32 || g.Values[v].Rows != 0 {
		return g.Ops, 0
	}
	at := -1
	for _, o := range g.Ops {
		if !slices.Contains(o.In, v) {
			continue
		}
		if o.Kind != graph.OpSlice || len(o.In) != 1 || len(o.Weight) != 0 || o.Attr.HeadDim != 0 {
			return g.Ops, 0
		}
		if at < 0 || o.Attr.Offset < at {
			at = o.Attr.Offset
		}
	}
	if at -= at % sideAlign; at <= 0 {
		return g.Ops, 0
	}
	ops := slices.Clone(g.Ops)
	for i, o := range ops {
		if len(o.In) == 1 && o.In[0] == v {
			ops[i].Attr.Offset -= at
		}
	}
	return ops, at
}

// blockKey is the key servedBlockAs serves block l under at R rows of seqs
// sequences, over pl's history of maxSeq positions, read in passes where
// stream.
func (g *devTier) blockKey(l *layer, pl *kvLayerPool, maxSeq, page, R, seqs int, stream bool, bs *blockScratch) servedKey {
	kind := nn.PartBlock
	if R > 1 {
		kind = nn.PartPrompt
	}
	// A selection over a history read in passes ranks the whole history's
	// blocks: its form is told the positions the history holds, bounded as
	// its keys are.
	context := 0
	if stream && bs != nil && selectsBlocks(l.graph) {
		context = keyBound(bs.p.MaxSeq)
	}
	var geom kvGeom
	if pl != nil && (!l.linear || l.withAttn) {
		geom = pl.geom
	}
	// A step that keeps its rows runs a linear block's keep form.
	bg := l.graph
	if g.keeping && l.linear {
		bg = g.keepGraph(l)
	}
	return servedKey{kind: kind, graph: bg, rows: R, keys: keyBound(maxSeq), page: page, latent: geom.mla, pool: geom.pool, seqs: seqs,
		stream: stream, held: l.pagedHeld(), stride: l.spaceStride(), context: context}
}

// bindRotaries binds a block's rotary tables into t by instance, as its rope
// ops pick them (composer.Request.Rotaries): the first table cs and each
// further one the model states, with their planes where the block's graph
// reads them. Callers hold g.mu.
func (g *devTier) bindRotaries(t map[composer.TableKey]backend.Buf, bs *blockScratch, cs backend.Buf, planes bool) {
	// A set of blocks of a model of mixed geometry holds the table they
	// rotate by in cs (scratchTable).
	first := 0
	if bs != nil && bs.p.MixedGeom {
		first = bs.p.Rotary
	}
	t[composer.TableKey{Table: composer.TableAngles, Instance: first}] = cs
	if bs == nil {
		return
	}
	for i := range bs.tableCount() {
		tab, pl, _ := g.tableBinds(bs, i)
		k := first + i
		if k > first {
			t[composer.TableKey{Table: composer.TableAngles, Instance: k}] = tab
		}
		if planes && pl != nil {
			t[composer.TableKey{Table: composer.TablePlanes, Instance: k}] = pl
		}
	}
}

// readsPlanes reports whether a form of g reads the rotary's planes: a
// rotary value at windows.
func readsPlanes(g *graph.Graph) bool {
	return slices.ContainsFunc(g.Ops, func(o graph.Op) bool { return o.Kind == graph.OpRopeTable })
}
