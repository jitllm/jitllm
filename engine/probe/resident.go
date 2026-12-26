package probe

import (
	"fmt"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
)

// The residency probe: how many workgroups of a shape a device's units hold
// at once, and from that the workgroup memory a unit holds where the device's
// runtime states its units but not that (Vulkan's vendor extensions state the
// units; no structure states a unit's workgroup memory). A launch of
// composer.ResidentWalk at a number of workgroups each unit holds takes one
// walk's time; at one more a unit, every unit runs a second walk after the
// first.
const (
	// residentThreads is the unit-memory probe's workgroup: one subgroup,
	// so its workgroup memory, not its threads, bounds what a unit holds.
	residentThreads = 32
	// residentTrips is a walk's steps: about a millisecond at the latency
	// of a read of device memory, so the launch's own cost is small beside
	// it.
	residentTrips = 1 << 12
	// residentLines is the chain's lines, residentLine words each: 4 MiB,
	// past any unit's cache and inside a card's, so a step waits on the
	// card's cache however many workgroups walk.
	residentLines = 1 << 15
	residentLine  = 32
	// residentJump is the lines a step moves on, odd so the chain's steps
	// visit every line, and far so no prefetch follows them.
	residentJump = 20251
	// residentMost is the most workgroups a unit is asked to hold.
	residentMost = 64
	// residentStep is how much longer than one walk a launch takes before
	// it is two: one walk's time is the whole launch's at any count that
	// fits, a second walk doubles it.
	residentStep = 1.5
	// unitSharedStart is the workgroup memory the unit's count is first
	// taken at: half the 16 KiB every Vulkan device holds a workgroup (the
	// least maxComputeSharedMemorySize the specification allows).
	unitSharedStart = 8 << 10
	// unitSharedGrain is the bytes a workgroup's memory is resolved to.
	unitSharedGrain = 256
	// residentRounds is the launches a time is the median of.
	residentRounds = 5
)

type residentProbe struct {
	p     *gpuProbe
	units int
	chain backend.Buf
	ks    map[[2]int]residentKernel
}

type residentKernel struct {
	k       backend.Kernel
	name    string
	in, out backend.Buf
}

func newResident(d backend.Device) (*residentProbe, error) {
	m, ok := d.(backend.MultiprocessorDevice)
	if !ok || m.Multiprocessors() <= 0 {
		return nil, fmt.Errorf("probe: %s states no units to count its residency over", d.Name())
	}
	p, err := newGPUProbe(d)
	if err != nil {
		return nil, err
	}
	links := make([]uint32, residentLines*residentLine)
	for j := range residentLines {
		links[j*residentLine] = uint32((j + residentJump) % residentLines * residentLine)
	}
	chain, err := p.words(links)
	if err != nil {
		p.close()
		return nil, err
	}
	return &residentProbe{p: p, units: m.Multiprocessors(), chain: chain, ks: map[[2]int]residentKernel{}}, nil
}

// Resident is how many workgroups of threads threads, each holding bytes of
// workgroup memory, device d's units hold at once, measured: its units times
// the most a unit holds before a launch takes a second walk.
func Resident(d backend.Device, threads, bytes int) (int, error) {
	r, err := newResident(d)
	if err != nil {
		return 0, err
	}
	defer r.p.close()
	per, err := r.most(threads, bytes)
	return r.units * per, err
}

// UnitShared is the bytes of workgroup memory one of device d's units holds
// for the workgroups resident on it, measured: the workgroups of
// unitSharedStart bytes a unit holds, then the most bytes as many of them
// hold, to unitSharedGrain.
func UnitShared(d backend.Device) (int, error) {
	r, err := newResident(d)
	if err != nil {
		return 0, err
	}
	defer r.p.close()
	per, err := r.most(residentThreads, unitSharedStart)
	if err != nil {
		return 0, err
	}
	if per == 0 {
		return 0, fmt.Errorf("probe: %s holds no workgroup of %d bytes of workgroup memory beside another walk", d.Name(), unitSharedStart)
	}
	lo, hi := unitSharedStart, (per+1)*unitSharedStart/per
	for hi-lo > unitSharedGrain {
		mid := (lo + hi) / 2 / unitSharedGrain * unitSharedGrain
		if mid <= lo {
			break
		}
		ok, err := r.holds(residentThreads, mid, per)
		if err != nil {
			return 0, err
		}
		if ok {
			lo = mid
		} else {
			hi = mid
		}
	}
	return per * lo, nil
}

// most is the most workgroups of the shape a unit holds before a launch
// takes a second walk, up to residentMost.
func (r *residentProbe) most(threads, bytes int) (int, error) {
	for per := 2; per <= residentMost; per++ {
		ok, err := r.holds(threads, bytes, per)
		if err != nil {
			return 0, err
		}
		if !ok {
			return per - 1, nil
		}
	}
	return residentMost, nil
}

// holds reports whether a unit holds per workgroups of the shape at once: a
// launch of them takes no longer than residentStep walks, a walk the faster
// of one before it and one after, so a card whose clock rose under the
// probe does not stretch the walk it is held to. One that takes longer is
// measured again, so a launch another tenant of the card slowed is not
// read as two walks.
func (r *residentProbe) holds(threads, bytes, per int) (bool, error) {
	for range 2 {
		before, err := r.time(threads, bytes, 1)
		if err != nil {
			return false, err
		}
		all, err := r.time(threads, bytes, per)
		if err != nil {
			return false, err
		}
		after, err := r.time(threads, bytes, 1)
		if err != nil {
			return false, err
		}
		if all <= residentStep*min(before, after) {
			return true, nil
		}
	}
	return false, nil
}

// time is the seconds a launch of per workgroups a unit of the shape takes.
func (r *residentProbe) time(threads, bytes, per int) (float64, error) {
	k, err := r.kernel(threads, bytes)
	if err != nil {
		return 0, err
	}
	f := &gpuForm{ks: []backend.Kernel{k.k}, names: []string{k.name}, groups: []int{r.units * per},
		widths: []int{threads}, args: [][]backend.Buf{{k.in, r.chain, k.out}}}
	return r.p.time(f, residentRounds)
}

// kernel is the walk of the shape, compiled once: its workgroup memory
// bytes rounded up to a word for each of its threads.
func (r *residentProbe) kernel(threads, bytes int) (residentKernel, error) {
	key := [2]int{threads, bytes}
	if k, ok := r.ks[key]; ok {
		return k, nil
	}
	words := (bytes/4 + threads - 1) / threads * threads
	elements := threads * r.units * residentMost
	kern, err := composer.ResidentWalk(r.p.dev, threads, words, residentLines*residentLine, residentTrips, elements)
	if err != nil {
		return residentKernel{}, err
	}
	var k residentKernel
	k.name = kern.Name
	if k.k, err = r.p.compile(kern); err != nil {
		return residentKernel{}, err
	}
	if k.in, err = r.p.alloc(4 * words); err != nil {
		return residentKernel{}, err
	}
	if k.out, err = r.p.alloc(4 * elements); err != nil {
		return residentKernel{}, err
	}
	r.ks[key] = k
	return k, nil
}
