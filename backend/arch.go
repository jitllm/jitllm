package backend

import (
	"cmp"
	_ "embed"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
)

// Arch is what an architecture states of every part built on it, from its
// vendor's documentation (archs.json names the source): never a product's
// name, whose unit count, L2 and memory are the part's (Target).
type Arch struct {
	Lanes         int `json:"lanes"`
	UnitRegs      int `json:"unitRegs"`
	ThreadRegs    int `json:"threadRegs"`
	GroupThreads  int `json:"groupThreads"`
	RegGranule    int `json:"regGranule"`
	SubPartitions int `json:"subPartitions"`
	RegsAllocated int `json:"regsAllocated"`
	UnitThreads   int `json:"unitThreads"`
	UnitGroups    int `json:"unitGroups"`
	UnitShared    int `json:"unitShared"`
	// GroupShared is the most workgroup memory one workgroup may declare,
	// its dynamic memory opted in; 0 where the vendor documents none.
	GroupShared int `json:"groupShared"`
	// UnitL1 is the data cache one unit reads through, where the vendor
	// documents one; 0 where it documents none.
	UnitL1        int `json:"unitL1"`
	SharedGranule int `json:"sharedGranule"`
	GroupReserve  int `json:"groupReserve"`
	// Ops is the results one unit retires a clock of each kind of
	// instruction and Delays the clocks an instruction of a kind takes
	// before one using its result issues, both as the vendor documents them
	// for this architecture (the source names which table); an entry is
	// absent where nothing states it. The keys are the classes a cost
	// estimate counts instructions in, lower-cased.
	Ops    map[string]float64 `json:"ops"`
	Delays map[string]float64 `json:"delays"`
}

//go:embed archs.json
var archsJSON []byte

type apiArchs struct {
	Arch
	Source string                     `json:"source"`
	Archs  map[string]json.RawMessage `json:"archs"`
}

func archFile() (map[string]apiArchs, error) {
	var f map[string]apiArchs
	if err := json.Unmarshal(archsJSON, &f); err != nil {
		return nil, fmt.Errorf("backend: archs.json: %w", err)
	}
	return f, nil
}

// ArchOf is architecture arch of api as archs.json states it: the API's
// common figures, and the architecture's own over them.
func ArchOf(api, arch string) (Arch, error) {
	f, err := archFile()
	if err != nil {
		return Arch{}, err
	}
	a, ok := f[api]
	if !ok {
		return Arch{}, fmt.Errorf("backend: no %s architecture is described (archs.json: %v)", api, Archs())
	}
	raw, ok := a.Archs[arch]
	if !ok {
		return Arch{}, fmt.Errorf("backend: %s architecture %q is not described (archs.json: %v)", api, arch, Archs()[api])
	}
	out := a.Arch
	if err := json.Unmarshal(raw, &out); err != nil {
		return Arch{}, fmt.Errorf("backend: archs.json: %s %s: %w", api, arch, err)
	}
	// An architecture's own throughputs replace the API's rather than
	// merging into them: a figure the API states and the architecture
	// restates is the architecture's, and json.Unmarshal into a non-nil map
	// would leave the API's other keys beside it.
	if len(out.Ops) == 0 {
		out.Ops = a.Ops
	}
	if len(out.Delays) == 0 {
		out.Delays = a.Delays
	}
	return out, nil
}

// Archs is every described architecture, by API.
func Archs() map[string][]string {
	f, err := archFile()
	if err != nil {
		return nil
	}
	out := map[string][]string{}
	for api, a := range f {
		out[api] = slices.SortedFunc(maps.Keys(a.Archs), func(x, y string) int {
			return cmp.Or(cmp.Compare(len(x), len(y)), cmp.Compare(x, y))
		})
	}
	return out
}

// Fit is how a kernel's compiled code fits a unit, as the occupancy
// calculator states it: the widest workgroup its registers let launch, and
// the workgroups of group threads one unit holds at once.
type Fit struct {
	MaxThreads, Resident int
}

// Fit is a kernel of regs registers a thread and shared bytes of workgroup
// memory a workgroup (static and dynamic) on a unit of a: the occupancy
// calculator's register, warp, block and shared memory limits, with
// partitioned caching off.
func (a Arch) Fit(regs, shared, group int) Fit {
	if a.RegGranule <= 0 || a.SharedGranule <= 0 || a.Lanes <= 0 {
		// An architecture whose vendor documents no occupancy figures states
		// no fit; a device of one cannot run a grid barrier (GridLimit).
		return Fit{}
	}
	perWarp := roundUp(regs*a.Lanes, a.RegGranule)
	most := a.GroupThreads
	if perWarp > 0 {
		warps := a.UnitRegs / perWarp
		most = min(most, warps/a.SubPartitions*a.SubPartitions*a.Lanes)
	}
	warps := (group + a.Lanes - 1) / a.Lanes
	if group <= 0 || group > most || regs > a.RegsAllocated {
		return Fit{MaxThreads: most}
	}
	n := min(a.UnitGroups, a.UnitThreads/a.Lanes/warps)
	if perWarp > 0 {
		n = min(n, a.UnitRegs/a.SubPartitions/perWarp*a.SubPartitions/warps)
	}
	if s := roundUp(shared+a.GroupReserve, a.SharedGranule); s > 0 {
		n = min(n, a.UnitShared/s)
	}
	return Fit{MaxThreads: most, Resident: n}
}
