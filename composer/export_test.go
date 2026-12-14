package composer

import (
	"errors"
	"maps"
	"slices"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// What the external tests reach of the package's internals.

func EntryName(s string) string { return entryName(s) }

func LiveUnits(rows, units, live, tile int) int { return liveUnits(rows, units, live, tile) }

func GPULowering() Lowering { return gpuLowering{} }

func RopePosOracle(p uint32, marks []ropeMark) [4]uint32 { return ropePosOracle(p, marks) }

type RopeMark = ropeMark

func TextMark(at, base uint32) RopeMark { return textMark(at, base) }

func GridMark(at, base, h, w, stride uint32) RopeMark { return gridMark(at, base, h, w, stride) }

func XDMark(at, ends, h, w, idx uint32) RopeMark { return xdMark(at, ends, h, w, idx) }

// WeightLoads is the weight words a launch of req's form at its capacity
// loads: each live load of a weight operand a thread makes, times the trips
// of every loop it varies with, times the threads that make it.
func WeightLoads(r *Registry, req Request) (int, error) {
	ks, err := r.formKernels(req)
	if err != nil {
		return 0, err
	}
	n := 0
	for _, k := range ks {
		threads := k.Elements()
		if k.Work {
			threads *= k.Group
		}
		live := k.Live()
		for i, nd := range k.Nodes {
			if !live[i] || nd.Op != OpLoad || k.Bufs[nd.Buf].Operand.Kind != OperandWeight {
				continue
			}
			trips := 1
			for l, lp := range k.Loops {
				if k.Varies(i, l) {
					trips *= lp.Trip
				}
			}
			n += threads * trips
		}
	}
	return n, nil
}

// VectorBand is a band of a request's calls (bands): the vector form at a
// tile of Rows rows by Outs outputs, or, where Rows is 0, the matrix unit
// at Tile, at calls of at most Upto rows.
type VectorBand struct {
	Rows, Outs int
	Tile       MatrixTile
	Upto       int
}

// Bands is the bands req's projections run in by a call's rows, past the
// last the form of its capacity.
func Bands(r *Registry, req Request) ([]VectorBand, error) {
	ks, _, err := r.formCodes(req)
	if err != nil {
		return nil, err
	}
	bs, err := r.bands(ks, req)
	if err != nil {
		return nil, err
	}
	var out []VectorBand
	for _, b := range bs {
		out = append(out, VectorBand{Rows: b.vec, Outs: b.out, Tile: b.tile, Upto: b.upto})
	}
	return out, nil
}

// ActivationLoads is the activation words a launch of req's form at its
// capacity loads in the kernels reading a weight, as WeightLoads counts
// the weight's: each live load of an input a kernel reads that is not a
// weight, a table or workgroup memory.
func ActivationLoads(r *Registry, req Request) (int, error) {
	ks, err := r.formKernels(req)
	if err != nil {
		return 0, err
	}
	n := 0
	for _, k := range ks {
		if !readsMatrix(k) {
			continue
		}
		threads := k.Elements()
		if k.Work {
			threads *= k.Group
		}
		live := k.Live()
		for i, nd := range k.Nodes {
			if !live[i] || nd.Op != OpLoad {
				continue
			}
			b := k.Bufs[nd.Buf]
			if b.Kind != BufIn || b.Operand.Kind == OperandWeight || b.Operand.Kind == OperandTable || b.Operand.Kind == OperandConsts {
				continue
			}
			trips := 1
			for l, lp := range k.Loops {
				if k.Varies(i, l) {
					trips *= lp.Trip
				}
			}
			n += threads * trips
		}
	}
	return n, nil
}

func Q8RowsCase(R, W int) []float32 { return q8RowsCase(R, W) }

func BlockFmts() []graph.BlockFmt { return blockFmts() }

func HalvesWithinAnUlp(a, b uint32) bool { return halvesWithinAnUlp(a, b) }

// FlashFits reports whether the default profile's flash form holds an
// attention of rows rows, heads heads over kvh key heads, dk and dv wide
// (latent: the values its keys' rows), within d's workgroup memory.
func FlashFits(rows, heads, kvh, dk, dv int, latent bool, d Device) bool {
	for _, p := range gpuProfile().Passes {
		if f, ok := p.(Flash); ok {
			g, _ := f.geom(rows, heads, kvh, dk, dv, latent, d)
			return g.TR > 0
		}
	}
	return false
}

// PartitionsInOrder reports whether the default profile's split of an
// attention of rows rows, heads heads over kvh key heads, dim wide, runs
// its partitions in order on d (Running): its rows' and heads' workgroups
// alone fill d's slots (Workgroups.sequential).
func PartitionsInOrder(rows, heads, kvh, dim int, d Device) bool {
	for _, p := range gpuProfile().Passes {
		if s, ok := p.(SplitRange); ok {
			h := Heads{Rows: rows, Query: heads, Key: kvh, Dim: dim}
			return s.Work.sequential(s.Work.geometry(h, d), h, d.Slots)
		}
	}
	return false
}

// SplitWave is the workgroups of the default profile's split of an
// attention of rows rows, heads heads over kvh key heads, dim wide, that d
// holds at once (Workgroups.wave).
func SplitWave(rows, heads, kvh, dim int, d Device) int {
	for _, p := range gpuProfile().Passes {
		if s, ok := p.(SplitRange); ok {
			h := Heads{Rows: rows, Query: heads, Key: kvh, Dim: dim}
			return s.Work.wave(s.Work.geometry(h, d), h, d)
		}
	}
	return 0
}

// VectorCounted reports whether the model holds vector counts for role in
// req (vectorCounts).
func VectorCounted(r *Registry, req Request, role jlm.Role) bool {
	counts, err := r.vectorCounts(req)
	_, ok := counts[role]
	return ok && err == nil
}

// unformedWithoutMatrix fails a form of a device with no matrix unit, as
// vectorCounts forms its requests.
type unformedWithoutMatrix struct{}

func (unformedWithoutMatrix) Name() string { return "unformedwithoutmatrix" }

func (unformedWithoutMatrix) Apply(ks []*Kernel, d Device) ([]*Kernel, error) {
	if d.Matrix == [3]int{} {
		return nil, errors.New("composer: no form without a matrix unit")
	}
	return ks, nil
}

// WithUnformedVectorCounts is r with device kind's vector form failing to
// form where vectorCounts forms it: a pass before RowTiles that fails a
// device with no matrix unit.
func WithUnformedVectorCounts(r *Registry, kind DeviceKind) *Registry {
	fr := *r
	fr.Profiles = maps.Clone(r.Profiles)
	p := fr.Profiles[kind]
	i := slices.IndexFunc(p.Passes, func(x Pass) bool {
		_, ok := x.(RowTiles)
		return ok
	})
	p.Passes = slices.Insert(slices.Clone(p.Passes), i, Pass(unformedWithoutMatrix{}))
	fr.Profiles[kind] = p
	return &fr
}
