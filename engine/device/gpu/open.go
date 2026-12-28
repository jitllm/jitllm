package gpu

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/backend/metal"
	"github.com/jitllm/jitllm/backend/vulkan"
	"github.com/jitllm/jitllm/engine/cost"
	hw "github.com/jitllm/jitllm/engine/probe"
	"github.com/jitllm/jitllm/engine/tune"
)

// This file is the opening half of the tier: which devices, what each one may
// spend, and out of whose memory. The router in multi.go and the residency in
// layer.go take those answers as given. The decisions are options, not
// environment variables, so an embedder can make them without mutating the
// process environment; an explicit option wins over the variables.

// closeSlots releases devices the caller handed over. See OpenWith's ownership
// rule: every error path closes what it was given, exactly once.
func closeSlots(slots []Slot) {
	for _, s := range slots {
		if s.Dev != nil {
			s.Dev.Close()
		}
	}
}

// Option configures OpenWith.
type Option func(*openOpts)

type openOpts struct {
	spec    string
	budget  sched.Mem
	host    uint64
	hostSet bool
	// headroom is WithHeadroom's.
	headroom uint64
	slots    []Slot
	// keep, keepEvery, keepTicks and keepNoWatch are WithKeepFree's,
	// WithKeepFreeEvery's, WithKeepFreeTicks' and WithoutKeepFreeWatch's.
	keep        KeepFree
	keepEvery   time.Duration
	keepTicks   <-chan time.Time
	keepNoWatch bool
	// roomNote is WithRoomNotify's.
	roomNote chan<- struct{}
	// passed, where set, takes the refusal for memory of a backend auto
	// passed over (OpenWith's, for PassedForRoom).
	passed *error
	// floors is each opened device's floor and totals its total memory,
	// read once at open (0 unknown), in planSlots' order.
	floors, totals []uint64

	// The knobs that were environment variables; see knobs.go.
	kb          knobs
	vk          vulkan.Config
	cudaPosted  bool
	cudaRegs    int
	cudaAnyNode bool
	breakGrid   bool
	breakDep    bool
	metal       metal.Opts
	hip         backend.HIPConfig
	cfg         []func(*Config)
	// counters is what the devices count into (WithCounters).
	counters *backend.Counters
	// admit is asked before every device the tier reaches (WithAdmit).
	admit backend.Restriction
	// pools is the registry the tier's discrete cards take their pools from
	// (WithPoolRegistry); nil, each tier its own.
	pools *PoolRegistry
	// back is the device constructors; nil, the real backends'.
	back *hostBackends
	// links is WithLinkRates' statement.
	links LinkRates
	// faults is WithFaults' set, jitllmfault builds only.
	faults *tierFaults
}

// WithDevices names the devices to place blocks on, in the grammar the -devices
// flag takes (see ParseDevices).
func WithDevices(spec string) Option { return func(o *openOpts) { o.spec = spec } }

// WithBudget caps the resident weights on every device that the spec did not
// give a budget of its own (`cuda:0=3G`): bytes, or a share of each device's
// total memory. Zero, the default, asks each device how much memory it has;
// see budgetFor.
func WithBudget(m sched.Mem) Option { return func(o *openOpts) { o.budget = m } }

// WithHeadroom states the memory a device's budget leaves its driver beside
// the buffers the tier charges: free memory less this is the budget, where
// none is asked. Zero, the default, takes autoHeadroom's figure. A budget
// stated in bytes (WithBudget, a spec's =BYTES) is taken as it is and leaves
// what it leaves.
func WithHeadroom(bytes uint64) Option { return func(o *openOpts) { o.headroom = bytes } }

// WithHostBudget states the host's weight budget, out of which the devices whose
// memory is the host's are carved. An integrated GPU reports the host's free
// memory as its own, so the tier caps the unified devices at a share of this
// budget, and HostReserved reports what they actually hold for the host to
// subtract.
// Unset (or zero), it asks sched.MemBudget; zero never means "unlimited".
func WithHostBudget(bytes uint64) Option {
	return func(o *openOpts) { o.host, o.hostSet = bytes, true }
}

// WithSlots hands the tier devices the caller opened itself, with whatever
// budgets and pools it decided, without describing them in a string first.
// It is exclusive with WithDevices.
func WithSlots(slots ...Slot) Option { return func(o *openOpts) { o.slots = slots } }

// OpenWith opens the devices an option set names, budgets them, pools them and
// returns the tier.
//
// OpenWith owns what it is given and what it opens, and closes both on every
// error, so `if err != nil` never leaks; the Closes are idempotent, so a caller
// that also closes defensively is safe.
//
// "auto" means the device measured best and the other cards of its backend
// (cardsBeside), and a bare "gpu" every GPU; a host with no GPU
// is an error from both, and the caller decides whether that means "a CPU
// machine" (auto) or a refusal (gpu).
func OpenWith(options ...Option) (*GPU, error) {
	var o openOpts
	for _, f := range options {
		f(&o)
	}
	if o.counters == nil && len(o.slots) == 0 {
		// New parses the options again: it is handed these counters too. A
		// tier over WithSlots devices takes theirs (slotCounters).
		o.counters = &backend.Counters{}
		options = append(options[:len(options):len(options)], WithCounters(o.counters))
	}
	if len(o.slots) > 0 {
		if o.spec != "" {
			// OpenWith owns WithSlots devices from the moment it is called
			// and closes them on this error too, the same rule as New's error
			// path: two errors with opposite ownership rules leaked a device.
			closeSlots(o.slots)
			return nil, fmt.Errorf("tier: WithSlots and WithDevices(%q) both name the devices; "+
				"pass one of them", o.spec)
		}
		return New(o.slots, options...)
	}
	es, err := ParseDevices(o.spec)
	if err != nil {
		return nil, err
	}
	var passed error
	o.passed = &passed
	devs, asks, names, floors, err := openEntries(es, o)
	if err != nil {
		return nil, err
	}
	if len(devs) == 0 {
		return nil, fmt.Errorf("tier: -devices %q asks for no device at all", specText(o.spec))
	}
	err = noDuplicates(devs, o.spec)
	if err == nil {
		o.totals, o.floors, err = resolveFigures(devs, asks, floors, o.budget)
	}
	if err != nil {
		for _, d := range devs {
			d.Close()
		}
		return nil, err
	}
	slots := planSlots(devs, asks, o)
	for i := range slots {
		slots[i].Name = names[i]
	}
	g, err := New(slots, options...)
	if g != nil {
		g.passed = passed
	}
	return g, err
}

// PassedForRoom is the refusal of a backend auto prefers to the one it
// opened, where its driver refused the card a context for memory (a card
// another program held full, opened through a backend that needed less of
// it), and nil where auto passed none over or the tier was not auto's. The
// same open, once the card has room, opens the preferred backend.
func (g *GPU) PassedForRoom() error { return g.passed }

// ParseDevices parses the device spec and reports what is wrong with it. The
// grammar, one line per form:
//
//	auto                 the device measured best among the backends, and every
//	                     other discrete card of its backend (cardsBeside) --
//	                     and a machine with none is a CPU machine
//	all                  every distinct device on the host, fastest first
//	cpu                  no device; the host runs the whole model
//	gpu                  every GPU, as all; a machine with none is an error
//	gpu:N                the Nth device backend.Open reports, counting from 0
//	cuda[=MAX]           every CUDA device, fastest first
//	cuda:ORD[=MAX]       one CUDA device by driver ordinal
//	vulkan[=MAX]         every Vulkan GPU (software rasterisers left out),
//	                     fastest first; one alone when the Vulkan config pins it
//	vulkan:SEL[=MAX]     one Vulkan device by enumeration index or name substring
//	metal[=MAX]          the system default Metal device
//	hip[=MAX]            every AMD device ROCm reports, fastest first
//	hip:ORD[=MAX]        one AMD device by HIP ordinal (also rocm, amdgcn); an
//	                     ordinal ROCm does not have, or no ROCm, is an error
//
// =MAX is the most the device may hold; =MAX/FLOOR also keeps FLOOR of its
// memory free (KeepFree), and =/FLOOR keeps the floor without a maximum. cpu
// takes a floor alone (cpu=/4G): the host's maximum is -maxmem.
//
// A bare backend name is every device of that backend, and the router decides
// how many of them a model's blocks use (multi.go offers each block fastest
// first); a selector pins exactly one. A comma-separated list of the last
// three places blocks across all of them, in the order written, fastest first
// inside that order. The names jitllm's own reports print (ptx, spirv, msl)
// are accepted too.
//
// MAX and FLOOR are each a byte count with an optional unit (3G, 3GiB, 3.5g,
// 512M, 800000000) or a share of the device's total memory below 100% (80%,
// 12.5%), resolved once against the total the device reports at open
// (ParseMem).
//
// cpu lists the CPU as a device: alone it offers the model to no card, and
// beside cards it is one more device a block may be placed on. A list without
// it (and without auto) keeps every block on the cards it names, paging where
// they do not hold the model (engine.WithDevices, ListsCPU).
func ParseDevices(spec string) ([]Entry, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		spec = "auto"
	}
	var out []Entry
	for i, raw := range strings.Split(spec, ",") {
		text := strings.TrimSpace(raw)
		if text == "" {
			return nil, fmt.Errorf("tier: -devices %q: entry %d is empty; want %s",
				spec, i+1, grammar)
		}
		e := Entry{Text: text}
		body := text
		if j := strings.IndexByte(body, '='); j >= 0 {
			fig := body[j+1:]
			if most, floor, ok := strings.Cut(fig, "/"); ok {
				n, err := parseFloor(floor)
				if err != nil {
					return nil, fmt.Errorf("tier: -devices %q: %q: the floor after the slash: %w", spec, text, err)
				}
				e.Floor, fig = n, most
			}
			if strings.TrimSpace(fig) != "" || e.Floor.Zero() {
				n, err := ParseMem(fig)
				if err != nil {
					return nil, fmt.Errorf("tier: -devices %q: %w", spec, err)
				}
				e.Max = n
			}
			body = body[:j]
		}
		if j := strings.IndexByte(body, ':'); j >= 0 {
			e.Sel, e.HasSel, body = body[j+1:], true, body[:j]
		}
		switch strings.ToLower(body) {
		case "cpu", "auto", "all", "gpu":
			e.API = strings.ToLower(body)
		case "cuda", "ptx":
			e.API = "ptx"
		case "vulkan", "spirv":
			e.API = "spirv"
		case "metal", "msl":
			e.API = "msl"
		case "hip", "rocm", "amdgcn":
			e.API = "amdgcn"
		default:
			return nil, fmt.Errorf("tier: -devices %q: %q names no backend; want %s",
				spec, body, grammar)
		}
		if e.HasSel && e.Sel == "" {
			return nil, fmt.Errorf("tier: -devices %q: %q ends in a colon with no device after it; want %s",
				spec, text, grammar)
		}
		switch e.API {
		case "auto", "all":
			if e.HasSel {
				return nil, fmt.Errorf("tier: -devices %q: %q takes no device selector, got %q; want %s",
					spec, body, e.Sel, grammar)
			}
		case "cpu":
			if _, err := cpu.SpecOptions(e.Sel); err != nil {
				return nil, fmt.Errorf("tier: -devices %q: %w", spec, err)
			}
		case "msl":
			if e.HasSel {
				return nil, fmt.Errorf("tier: -devices %q: metal opens the system default device "+
					"and takes no selector, got %q; want %s", spec, e.Sel, grammar)
			}
		case "ptx", "gpu", "amdgcn":
			// An ordinal, always: the CUDA driver enumerates by number and
			// gpu:N indexes the list backend.Open reports.
			if e.HasSel {
				if _, err := strconv.Atoi(e.Sel); err != nil {
					return nil, fmt.Errorf("tier: -devices %q: %s takes a device ORDINAL, got %q; "+
						"a name substring selects a Vulkan device (vulkan:%s), not this one",
						spec, body, e.Sel, e.Sel)
				}
			}
		}
		if e.API == "cpu" && !e.Max.Zero() {
			return nil, fmt.Errorf("tier: -devices %q: %q gives the host a DEVICE budget; "+
				"the host's own budget is -maxmem", spec, text)
		}
		out = append(out, e)
	}
	// auto, all and gpu each mean "work the rest out", so a second device beside
	// one of them is two answers to one question. cpu is allowed anywhere.
	for _, e := range out {
		if e.API != "auto" && e.API != "all" && e.API != "gpu" {
			continue
		}
		for _, o := range out {
			if o.API == "cpu" || o.Text == e.Text {
				continue
			}
			return nil, fmt.Errorf("tier: -devices %q: %q already says which devices to use, "+
				"so it cannot be listed beside %q; name every device, or use %q alone",
				spec, e.Text, o.Text, e.Text)
		}
	}
	return out, nil
}

const grammar = "auto | all | cpu[:sse|novnni|nodotprod|perfmap[+...]][=/FLOOR] | gpu[:N] | (cuda|hip|vulkan|metal)[:DEVICE][=MAX[/FLOOR]], comma-separated"

// Entry is one parsed device spec.
type Entry struct {
	// API is "cpu", "auto", "all", "gpu", or one of the backend API names --
	// "ptx", "spirv", "msl" -- whichever spelling was written.
	API string
	// Sel is the device selector: an ordinal for CUDA and gpu:N, an index or a
	// name substring for Vulkan. HasSel separates "no selector" from ":0".
	Sel    string
	HasSel bool
	// Max is this device's weight budget from `=MAX`, zero for "not said".
	Max sched.Mem
	// Floor is the memory it keeps free, from `=MAX/FLOOR` or `=/FLOOR`, zero
	// for "not said".
	Floor sched.Mem
	// Text is the entry as written, so an error and a report can quote what the
	// caller actually typed.
	Text string
}

// name is what a placement calls the device this entry opened, or "" when the
// entry opened several (all, a bare gpu, cuda or vulkan on a host with more
// than one) or chose one itself (auto).
func (e Entry) name(opened int) string {
	if opened != 1 {
		return ""
	}
	switch e.API {
	case "ptx":
		if !e.HasSel {
			return "cuda:0"
		}
		return "cuda:" + e.Sel
	case "spirv":
		if !e.HasSel {
			return "vulkan"
		}
		return "vulkan:" + e.Sel
	case "msl":
		return "metal"
	case "amdgcn":
		if !e.HasSel {
			return "hip:0"
		}
		return "hip:" + e.Sel
	case "gpu":
		if e.HasSel {
			return "gpu:" + e.Sel
		}
	}
	return ""
}

// DeviceName is nn.DeviceName, here because the tier names its devices.
func DeviceName(s string) string { return nn.DeviceName(s) }

// Device reports whether this entry asks for a device at all: "cpu" does not.
func (e Entry) Device() bool { return e.API != "cpu" }

// ListsCPU reports whether a device spec lists the CPU among its devices:
// "auto", or a list that names cpu. The engine chooses the CPU for a block --
// one no card holds, one a relocation or a fault moves -- exactly when this is
// true (engine.WithDevices); a spec of cards alone is a caller keeping the
// model off the CPU.
func ListsCPU(spec string) (bool, error) {
	es, err := ParseDevices(spec)
	if err != nil {
		return false, err
	}
	for _, e := range es {
		if e.API == "auto" || !e.Device() {
			return true, nil
		}
	}
	return false, nil
}

// ParseBytes reads a byte count with an optional unit: 3G, 3GiB, 3.5g, 512M,
// 800000000. The units are powers of 1024, because every other byte figure
// jitllm prints is.
func ParseBytes(s string) (uint64, error) {
	t := strings.TrimSpace(s)
	if t == "" {
		return 0, fmt.Errorf("%q is not a byte count; want a number with an optional K/M/G/T", s)
	}
	shift := 0
	u := strings.ToUpper(t)
	u = strings.TrimSuffix(u, "B")
	u = strings.TrimSuffix(u, "I")
	if len(u) > 0 {
		switch u[len(u)-1] {
		case 'K':
			shift, u = 10, u[:len(u)-1]
		case 'M':
			shift, u = 20, u[:len(u)-1]
		case 'G':
			shift, u = 30, u[:len(u)-1]
		case 'T':
			shift, u = 40, u[:len(u)-1]
		}
	}
	f, err := strconv.ParseFloat(strings.TrimSpace(u), 64)
	if err != nil || f < 0 {
		return 0, fmt.Errorf("%q is not a byte count; want a number with an optional K/M/G/T", s)
	}
	n := f * float64(uint64(1)<<shift)
	if n < 1 {
		return 0, fmt.Errorf("%q rounds to zero bytes, which is not a budget", s)
	}
	return uint64(n), nil
}

// ParseMem reads a maximum: a byte count as ParseBytes reads one, or a share
// of the device's total memory ("80%", "12.5%") below 100%, which the device
// resolves once against the total it reports.
func ParseMem(s string) (sched.Mem, error) {
	if p, ok := strings.CutSuffix(strings.TrimSpace(s), "%"); ok {
		f, err := parsePercent(s, p)
		switch {
		case err != nil:
			return sched.Mem{}, err
		case f == 0:
			return sched.Mem{}, fmt.Errorf("%q is no memory at all, which is not a budget", s)
		case f >= 100:
			return sched.Mem{}, fmt.Errorf("%q is all of the device's memory or more, which leaves it no headroom; "+
				"a maximum is a share below 100%%, and none at all takes what the device has free", s)
		}
		return sched.Percent(f), nil
	}
	n, err := ParseBytes(s)
	if err != nil {
		return sched.Mem{}, err
	}
	return sched.Bytes(n), nil
}

// parsePercent is the number before a percent sign: s is the figure as
// written, p the number.
func parsePercent(s, p string) (float64, error) {
	f, err := strconv.ParseFloat(strings.TrimSpace(p), 64)
	if err != nil || f < 0 || math.IsNaN(f) {
		return 0, fmt.Errorf("%q is not a share of the device's memory; want a percent such as 10%% or 12.5%%", s)
	}
	return f, nil
}

// resolveFigures reads each device's total memory once and resolves the
// figures that are shares of it: the floors, to bytes, and the totals the
// maxima (asks, the -vram budget) are resolved against in planSlots. A floor
// at or above the total is refused: it would leave the device nothing, which
// is not keeping memory free but not using the device. A share of a device
// that reports no total is refused too, naming it.
func resolveFigures(devs []backend.Device, asks, floors []sched.Mem, vram sched.Mem) (totals, bytes []uint64, err error) {
	totals, bytes = make([]uint64, len(devs)), make([]uint64, len(devs))
	for i, d := range devs {
		fl := floors[i]
		fig := asks[i]
		if fig.Zero() {
			fig = vram
		}
		if fl.Zero() && !fig.Share() {
			continue
		}
		_, total, err := d.Mem()
		if err != nil {
			total = 0
		}
		for _, m := range []sched.Mem{fl, fig} {
			if m.Share() && total == 0 {
				return nil, nil, fmt.Errorf("tier: %s reports no total memory, so %s of it is no figure; give it in bytes",
					deviceRef(d), m)
			}
		}
		totals[i], bytes[i] = total, fl.Of(total)
		if total > 0 && bytes[i] >= total {
			return nil, nil, fmt.Errorf("tier: keeping %.2f GiB free on %s leaves it nothing: it has %.2f GiB",
				float64(bytes[i])/(1<<30), deviceRef(d), float64(total)/(1<<30))
		}
	}
	return totals, bytes, nil
}

// openEntries opens every device the entries name, in the order written, and
// closes the ones it did open if a later one fails: a half-opened list is a
// leak (a context, a locked OS thread, an owner goroutine), not a partial
// success.
func openEntries(es []Entry, o openOpts) ([]backend.Device, []sched.Mem, []string, []sched.Mem, error) {
	do := o.devOpts()
	b := realBackends()
	if o.back != nil {
		b = *o.back
	}
	var out []backend.Device
	var asks []sched.Mem
	var names []string
	var floors []sched.Mem
	fail := func(err error) ([]backend.Device, []sched.Mem, []string, []sched.Mem, error) {
		for _, d := range out {
			d.Close()
		}
		return nil, nil, nil, nil, err
	}
	// took records the entry's own `=BYTES` against every device it opened, so
	// `all=3G` gives three devices 3G each and `cuda:0=3G,vulkan:1=8G` gives one
	// each -- the budget follows the device it was written beside.
	took := func(e Entry, ds ...backend.Device) {
		for _, d := range ds {
			out = append(out, d)
			asks = append(asks, e.Max)
			names = append(names, e.name(len(ds)))
			floors = append(floors, floorOf(o, d, e.name(len(ds)), e.Floor))
		}
	}
	for _, e := range es {
		api := e.API
		if api == "gpu" && !e.HasSel {
			api = "all" // every GPU
		}
		switch api {
		case "cpu":
			continue
		case "auto", "gpu":
			devs, refused := b.openEach(do)
			if len(devs) == 0 {
				return fail(noneOpened(refused))
			}
			if o.passed != nil {
				for _, err := range refused {
					if backend.OutOfMemory(err) {
						*o.passed = fmt.Errorf("%w: %v", ErrNoRoom, err)
						break
					}
				}
			}
			if e.HasSel {
				n, _ := strconv.Atoi(e.Sel) // ParseDevices checked it
				if n < 0 || n >= len(devs) {
					names := make([]string, len(devs))
					for i, d := range devs {
						names[i] = fmt.Sprintf("%d:%s [%s]", i, d.Name(), d.API())
					}
					for _, d := range devs {
						d.Close()
					}
					return fail(fmt.Errorf("tier: -devices %q: device %d of %d; this host has %s",
						e.Text, n, len(devs), strings.Join(names, ", ")))
				}
				for i, d := range devs {
					if i != n {
						d.Close()
					}
				}
				took(e, devs[n])
				continue
			}
			first := choose(devs, o.kb)
			took(e, order(append([]backend.Device{first}, b.cardsBeside(first, do)...), o.kb)...)
		case "all":
			devs, err := b.allDevices(do)
			if err != nil {
				return fail(err)
			}
			took(e, order(devs, o.kb)...)
		case "ptx":
			if !e.HasSel {
				devs, err := b.everyCUDA(do)
				if err != nil {
					return fail(fmt.Errorf("tier: -devices %q: %w", e.Text, err))
				}
				took(e, order(devs, o.kb)...)
				continue
			}
			ord, _ := strconv.Atoi(e.Sel)
			d, err := b.openCUDA(ord, do)
			if err != nil {
				return fail(fmt.Errorf("tier: -devices %q: %w", e.Text, err))
			}
			took(e, d)
		case "spirv":
			if !e.HasSel && do.Vulkan.Device == "" {
				devs, err := b.everyVulkan(do)
				if err != nil {
					return fail(fmt.Errorf("tier: -devices %q: %w", e.Text, err))
				}
				took(e, order(devs, o.kb)...)
				continue
			}
			d, err := b.openVulkan(e.Sel, do)
			if err != nil {
				return fail(fmt.Errorf("tier: -devices %q: %w", e.Text, err))
			}
			took(e, d)
		case "amdgcn":
			if !e.HasSel {
				devs, err := b.everyHIP(do)
				if err != nil {
					return fail(fmt.Errorf("tier: -devices %q: %w", e.Text, err))
				}
				took(e, order(devs, o.kb)...)
				continue
			}
			ord, _ := strconv.Atoi(e.Sel)
			d, err := b.openHIP(ord, do)
			if err != nil {
				return fail(fmt.Errorf("tier: -devices %q: %w", e.Text, err))
			}
			took(e, d)
		case "msl":
			d, err := b.openMetal(do)
			if err != nil {
				return fail(fmt.Errorf("tier: -devices %q: %w", e.Text, err))
			}
			took(e, d)
		}
	}
	return out, asks, names, floors, nil
}

// noDuplicates refuses a spec that named the same device twice: two contexts
// on one card would each be budgeted the whole card's free memory, which fails
// halfway through a block rather than degrading.
func noDuplicates(devs []backend.Device, spec string) error {
	for i, a := range devs {
		for j := 0; j < i; j++ {
			b := devs[j]
			if a.API() == b.API() && a.Name() == b.Name() && ordinalOf(a) == ordinalOf(b) {
				return fmt.Errorf("tier: -devices %q names %s [%s] twice (entries %d and %d); "+
					"one device is one budget, and two contexts on it would each be given "+
					"the whole card", specText(spec), a.Name(), a.API(), j+1, i+1)
			}
		}
	}
	return nil
}

// ordinalOf is the device's index within its backend, or -1 when the backend
// does not say. It is what tells two identical cards apart, since their names
// are the same string.
func ordinalOf(d backend.Device) int {
	if o, ok := d.(backend.OrdinalDevice); ok {
		return o.Ordinal()
	}
	return -1
}

// canonicalName is the name a -devices entry naming d alone gives it: its
// backend and its ordinal, "cuda:1", "vulkan:0", "hip:0", or "metal"; "" for
// a device whose backend states no ordinal.
func canonicalName(d backend.Device) string {
	if d == nil {
		return ""
	}
	if d.API() == "msl" {
		return "metal"
	}
	n := ordinalOf(d)
	if n < 0 {
		return ""
	}
	return DeviceName(d.API() + ":" + strconv.Itoa(n))
}

// hostBackends is the backends' device constructors, held by the option set
// so a gate can put a fake host behind a spec and count what the spec
// resolves to.
type hostBackends struct {
	cudaCount     func() (int, error)
	openCUDA      func(int, backend.Opts) (backend.Device, error)
	vulkanDevices func(backend.Opts) ([]vulkan.Info, error)
	openVulkan    func(string, backend.Opts) (backend.Device, error)
	openMetal     func(backend.Opts) (backend.Device, error)
	hipCount      func(backend.HIPConfig) int
	openHIP       func(int, backend.Opts) (backend.Device, error)
	// openEach is one device of every backend that opens, auto's
	// candidates, and the error of every one that did not.
	openEach func(backend.Opts) ([]backend.Device, []error)
}

func realBackends() hostBackends {
	return hostBackends{
		cudaCount:     backend.CUDACount,
		openCUDA:      backend.OpenCUDAWith,
		vulkanDevices: backend.VulkanDevicesWith,
		openVulkan:    backend.OpenVulkanWith,
		openMetal:     backend.OpenMetalWith,
		hipCount:      backend.HIPCount,
		openHIP:       backend.OpenHIPWith,
		openEach:      backend.OpenEach,
	}
}

// cardsBeside is every other card of first's backend, which auto offers
// beside the device it measured best. Offering is not using: the router
// places a model over the fewest devices that hold it and leaves the rest
// empty (planShares), so a model that fits first stays on it, and one that
// does not takes the next card rather than paging through first's link or
// running on the host. A device whose memory is the host's adds no bandwidth
// (AGENTS.md, Scope), so none is added, and a unified first takes none beside
// it. Another backend's cards are not added either: CUDA_VISIBLE_DEVICES
// narrows CUDA's list and not Vulkan's, and auto must not reach a card the
// caller hid; all and a bare gpu ask for every backend.
func (b hostBackends) cardsBeside(first backend.Device, do backend.Opts) []backend.Device {
	if unified(first) {
		return nil
	}
	do.Enumerating = true
	at := ordinalOf(first)
	var out []backend.Device
	add := func(d backend.Device, err error) {
		if err != nil {
			return
		}
		if unified(d) || backend.IdentityOf(d).Same(backend.IdentityOf(first)) {
			d.Close()
			return
		}
		out = append(out, d)
	}
	switch first.API() {
	case "ptx":
		n, err := b.cudaCount()
		for i := 0; err == nil && i < n; i++ {
			if i != at {
				add(b.openCUDA(i, do))
			}
		}
	case "amdgcn":
		for i := 0; i < b.hipCount(do.HIP); i++ {
			if i != at {
				add(b.openHIP(i, do))
			}
		}
	case "spirv":
		if do.Vulkan.Device != "" {
			return nil
		}
		infos, err := b.vulkanDevices(do)
		for _, in := range infos {
			if err == nil && in.Compute && !in.Software && !in.Unified && in.Index != at {
				add(b.openVulkan(strconv.Itoa(in.Index), do))
			}
		}
	}
	return out
}

// ErrNoRoom is auto finding a card whose driver refused it a context for
// memory: the card is there and full, so the same open may succeed once
// another program frees some.
const ErrNoRoom tierError = "tier: a card is there with no room for a context"

// noneOpened is why auto opened no device, from what each backend's open
// refused: ErrNoRoom where a card's driver refused it a context for memory,
// else no backend at all.
func noneOpened(refused []error) error {
	for _, err := range refused {
		if backend.OutOfMemory(err) {
			return fmt.Errorf("%w: %v", ErrNoRoom, err)
		}
	}
	return fmt.Errorf("tier: no GPU backend on this host")
}

// allDevices opens every distinct device on this host. It enumerates rather
// than calling backend.Open, which returns one device per backend.
//
// Software rasterisers are skipped, as backend.openVulkan skips them: they are
// strictly worse than the CPU tier. Naming one explicitly still works
// (`-devices vulkan:llvmpipe`).
func (b hostBackends) allDevices(do backend.Opts) ([]backend.Device, error) {
	out := append(b.cudaDevices(do), b.hipDevices(do)...)
	out = append(out, b.vulkanGPUs(do)...)
	if d, err := b.openMetal(enumerating(do)); err == nil {
		out = append(out, d)
	}
	out = dropSecondAPI(out, do.Verbose)
	if len(out) == 0 {
		return nil, fmt.Errorf("tier: no GPU backend on this host")
	}
	return out, nil
}

// cudaDevices opens every CUDA device that opens, by ordinal.
func (b hostBackends) cudaDevices(do backend.Opts) []backend.Device {
	do.Enumerating = true
	var out []backend.Device
	if n, err := b.cudaCount(); err == nil {
		for i := 0; i < n; i++ {
			if d, err := b.openCUDA(i, do); err == nil {
				out = append(out, d)
			}
		}
	}
	return out
}

// hipDevices opens every HIP device that opens, by ordinal. No ROCm is none.
func (b hostBackends) hipDevices(do backend.Opts) []backend.Device {
	do.Enumerating = true
	var out []backend.Device
	for i := 0; i < b.hipCount(do.HIP); i++ {
		if d, err := b.openHIP(i, do); err == nil {
			out = append(out, d)
		}
	}
	return out
}

// everyHIP is a bare `hip`: every HIP device. With none, the error is the one
// ordinal 0 gives, which names why (no ROCm and where it was looked for, or no
// device).
func (b hostBackends) everyHIP(do backend.Opts) ([]backend.Device, error) {
	if out := b.hipDevices(do); len(out) > 0 {
		return out, nil
	}
	do.Enumerating = true
	d, err := b.openHIP(0, do)
	if err != nil {
		return nil, err
	}
	return []backend.Device{d}, nil
}

// vulkanGPUs opens every Vulkan device that computes and is not a software
// rasteriser.
func (b hostBackends) vulkanGPUs(do backend.Opts) []backend.Device {
	do.Enumerating = true
	var out []backend.Device
	if infos, err := b.vulkanDevices(do); err == nil {
		for _, in := range infos {
			if !in.Compute || in.Software {
				continue
			}
			if d, err := b.openVulkan(strconv.Itoa(in.Index), do); err == nil {
				out = append(out, d)
			}
		}
	}
	return out
}

// everyCUDA is a bare `cuda`: every CUDA device. With none open, the error is
// the one ordinal 0 gives, which says why (no driver, no device).
func (b hostBackends) everyCUDA(do backend.Opts) ([]backend.Device, error) {
	if out := b.cudaDevices(do); len(out) > 0 {
		return out, nil
	}
	do.Enumerating = true
	d, err := b.openCUDA(0, do)
	if err != nil {
		return nil, err
	}
	return []backend.Device{d}, nil
}

// everyVulkan is a bare `vulkan`: every Vulkan GPU. With none, it is the
// device the Vulkan backend picks on its own, or the error saying why there is
// none.
func (b hostBackends) everyVulkan(do backend.Opts) ([]backend.Device, error) {
	if out := b.vulkanGPUs(do); len(out) > 0 {
		return out, nil
	}
	do.Enumerating = true
	d, err := b.openVulkan("", do)
	if err != nil {
		return nil, err
	}
	return []backend.Device{d}, nil
}

// Merge records that one physical device was enumerated by two backends, and
// which of the two the default set kept. It is returned so a gate can assert
// what the dedupe did rather than infer it from a device count.
type Merge struct {
	Kept    string // the device label that stays in the default set
	Dropped string // the device label that does not
	KeptAPI string
	DropAPI string
	ID      string // the identity both of them reported
}

func (m Merge) String() string {
	return fmt.Sprintf("%s [%s] and %s [%s] are one device (%s); keeping %s",
		m.Kept, m.KeptAPI, m.Dropped, m.DropAPI, m.ID, m.KeptAPI)
}

// preferOnePerCard returns the index of one device per piece of physical
// hardware, and the merges it made. It closes nothing; the caller owns every
// device and closes by position (choose keeps one slot and closes the rest),
// which is why it returns indices. A set keyed on backend.Device would also
// panic on a non-comparable implementation.
//
// The key is the device UUID (backend.Identity), never the name: two identical
// cards share a name, and merging them would delete half the machine's VRAM. A
// device that cannot supply an identity stays distinct.
//
// The one kept is the preferred backend (backend.APIRank: CUDA or Metal over
// Vulkan for the same card), not the first enumerated; a tie keeps the earlier
// entry.
func preferOnePerCard(devs []backend.Device) ([]int, []Merge) {
	keep := make([]int, 0, len(devs))
	var merges []Merge
	for i, d := range devs {
		id := backend.IdentityOf(d)
		dup := -1
		if id.Known() {
			for n, j := range keep {
				if backend.IdentityOf(devs[j]).Same(id) {
					dup = n
					break
				}
			}
		}
		if dup < 0 {
			keep = append(keep, i)
			continue
		}
		k := devs[keep[dup]]
		if backend.APIRank(d.API()) > backend.APIRank(k.API()) {
			keep[dup] = i
			merges = append(merges, Merge{Kept: d.Name(), Dropped: k.Name(),
				KeptAPI: d.API(), DropAPI: k.API(), ID: id.Key})
			continue
		}
		merges = append(merges, Merge{Kept: k.Name(), Dropped: d.Name(),
			KeptAPI: k.API(), DropAPI: d.API(), ID: id.Key})
	}
	return keep, merges
}

// dropSecondAPI keeps one device per card and closes the rest. Pooling keeps
// the accounting right (planSlots); this also saves the slower second context
// and its driver overhead.
func dropSecondAPI(devs []backend.Device, verbose bool) []backend.Device {
	keep, merges := preferOnePerCard(devs)
	kept := make([]bool, len(devs))
	out := make([]backend.Device, 0, len(keep))
	for _, i := range keep {
		kept[i] = true
		out = append(out, devs[i])
	}
	for i, d := range devs {
		if !kept[i] {
			d.Close()
		}
	}
	if verbose {
		for _, m := range merges {
			fmt.Fprintf(os.Stderr, "jitllm: %s\n", m)
		}
	}
	return out
}

// cardName strips the decoration jitllm's own backends add: cudaDev.Name is
// "#0 <card name> (sm_86)" and vkDev.Name is "<card name>" for the same
// card. It only names a pool; identity decides which devices share one
// (preferOnePerCard).
func cardName(s string) string {
	if strings.HasPrefix(s, "#") {
		if i := strings.IndexByte(s, ' '); i >= 0 {
			s = s[i+1:]
		}
	}
	if i := strings.LastIndex(s, " ("); i >= 0 && strings.HasSuffix(s, ")") {
		s = s[:i]
	}
	return strings.TrimSpace(s)
}

// hostPoolName is what a report calls the pool an integrated GPU spends from.
const hostPoolName = "host RAM"

// minBudget is the floor a derived budget lands on when the device says it has
// almost nothing left. It deliberately holds nothing useful, so the tier
// declines blocks in the ordinary way rather than claiming room the card does
// not have.
const minBudget = 64 << 20

// planSlots gives every device a budget and the pool it spends from. asks[i] is
// device i's own `=MAX` from the spec, zero when it said nothing, a share
// resolved against o.totals[i].
//
// The pool is the heap, not the device (see Pool): an integrated GPU's memory
// is system memory, so its budget and the host's are claims on the same bytes.
// Devices land on the host pool if they answer UnifiedMemory, a shared card
// pool when one card is reached through two APIs, and a pool of their own
// otherwise.
func planSlots(devs []backend.Device, asks []sched.Mem, o openOpts) []Slot {
	host := o.host
	if !o.hostSet {
		host = sched.GCPlan{}.BudgetLeaving(o.keep.Host())
	}
	if host == 0 {
		host = unifiedTotal(devs)
	}
	vram := o.budget.Bytes
	if o.budget.Share() {
		vram = o.budget.Of(unifiedTotal(devs))
	}
	share := hostShare(host, vram)
	slots := make([]Slot, len(devs))
	for i, d := range devs {
		var total uint64
		if i < len(o.totals) {
			total = o.totals[i]
		}
		fig, src := o.budget, "-vram"
		if i < len(asks) && !asks[i].Zero() {
			fig, src = asks[i], "the spec"
		}
		stated := fig.Bytes > 0 || fig.Share()
		ask := fig.Of(total)
		if fig.Share() {
			src = fmt.Sprintf("%s's %s of %.2f GiB", src, fig, float64(total)/(1<<30))
		}
		var floor uint64
		if i < len(o.floors) {
			floor = o.floors[i]
		}
		limit, why := budgetFor(d, ask, src, floor, o.headroom)
		if unified(d) && limit > share {
			// The carve-out is the ceiling: the device reports the host's free
			// memory, and a budget derived from that would hand one device most
			// of the machine.
			limit, why = share, whyShare(o)
		}
		slots[i] = Slot{Dev: d, Bytes: limit, Why: why, Floor: floor, Stated: stated}
	}
	// One pool per heap, in two passes: group the devices that share bytes
	// (every unified device shares the host's; devices reporting the same
	// backend.Identity share a card's), then size each group's pool from the
	// largest budget in it -- the members are claims on the same memory, so
	// the pool holds the largest of them and never their sum. A device with no
	// identity gets a pool of its own.
	group := make([]int, len(devs)) // which pool each device belongs to
	hostIdx := -1
	byID := map[string]int{}
	for i, d := range devs {
		group[i] = -1
		if unified(d) {
			if hostIdx < 0 {
				hostIdx = i
			}
			group[i] = hostIdx
			continue
		}
		if id := backend.IdentityOf(d); id.Known() {
			if j, ok := byID[id.Key]; ok {
				group[i] = j
			} else {
				byID[id.Key], group[i] = i, i
			}
		}
		if group[i] < 0 {
			group[i] = i
		}
	}
	pools := make([]*Pool, len(devs))
	for i := range devs {
		g := group[i]
		if pools[g] == nil {
			if g == hostIdx {
				pools[g] = NewHostPool(share)
			} else {
				// The card's name, or the device's own when it has no card
				// name to strip.
				n := cardName(devs[g].Name())
				if n == "" {
					n = devs[g].Name()
				}
				pools[g] = NewPool(n, slots[g].Bytes)
			}
		}
		// A later member with a bigger budget raises the heap's ceiling.
		if !pools[g].Host() && pools[g].Limit() < slots[i].Bytes {
			pools[g] = NewPool(pools[g].Name(), slots[i].Bytes)
		}
	}
	if r := o.pools; r != nil {
		// One pool per physical card across every tier opened with the
		// registry: what one model gives back, another takes. The card's
		// device limit is the pool's, so the pool is the gate.
		for g, p := range pools {
			if p == nil || p.Host() {
				continue
			}
			id := backend.IdentityOf(devs[g])
			if !id.Known() {
				continue
			}
			pools[g] = r.poolFor(id.Key, p)
		}
		for i := range devs {
			if p := pools[group[i]]; p != nil && !p.Host() && slots[i].Bytes < p.Limit() {
				slots[i].Bytes = p.Limit()
			}
		}
	}
	for i := range devs {
		slots[i].Pool = pools[group[i]]
	}
	return slots
}

// hostShare is how much of the host's weight budget devices whose memory is the
// host's may hold between them: all of it, less the headroom budgetFor leaves
// on a card (an eighth, at least 256 MiB, at most 1 GiB and at most half). The
// device and the host are one pool, so a model that fits the host budget
// belongs on the device. Nothing is counted twice: the host loses what the
// device actually holds (HostReserved), never this ceiling. The headroom is
// what the host side keeps when the device is full -- the pager's frames for
// the blocks the device declined, and its own scratch.
//
// A quarter of the host budget stood here; on a 16 GiB M4 it was 1.92 GiB and
// put the last block and the head of a 2.26 GiB model on the CPU by default.
//
// A per-device budget in the spec (`vulkan:1=8G`) overrides it. An explicit
// -vram (WithBudget) is taken at face value for the pool too, and unified
// devices share that number rather than each getting it.
func hostShare(host, budget uint64) uint64 {
	if budget > 0 {
		return budget
	}
	if host == 0 {
		// sched.MemBudget returns 0 when it cannot read a limit at all, which
		// is "unknown" and not "unlimited".
		return defaultBudget
	}
	return host - min(max(host/8, 256<<20), maxHeadroom, host/2)
}

// unifiedTotal is the memory the first unified device says the GPU may hold,
// or 0 for none: the host's own statement of it (Metal's
// recommendedMaxWorkingSetSize), taken when the host budget is unknown --
// sched.MemBudget is 0 on darwin, where a 2 GiB default would sit below a
// small model's blocks, head and prompt scratch once the scratch is charged.
func unifiedTotal(devs []backend.Device) uint64 {
	for _, d := range devs {
		if !unified(d) {
			continue
		}
		if _, total, err := d.Mem(); err == nil {
			return total
		}
	}
	return 0
}

func whyShare(o openOpts) string {
	if !o.budget.Zero() {
		return "-vram, shared by every device on the host's memory"
	}
	return "the host budget less its headroom, shared by every device on the host's memory"
}

// budgetFor is what one device may spend on resident weights, and why: free
// memory less headroom, unless the caller asked for a figure.
//
// The headroom is WithHeadroom's where asked. Otherwise it is an eighth of free,
// at least 256 MiB, at most half, and at most the backend's ceiling
// (autoHeadroom: 256 MiB on CUDA and on Vulkan, where the growth beyond the
// charged budget was measured, and 1 GiB where it was not). It covers the
// driver's memory for compiled modules and whatever else is allocated off the tier's ledger, and
// it is a fraction because `free` is a snapshot of a machine where others may
// allocate next; overshooting VRAM fails rather than degrades (KeepFree
// watches for that while a model runs). "At most half" is for a nearly full
// card, which then declines blocks per layer.
//
// A floor (KeepFree) is memory the device does not have: the rule runs on free
// less the floor, and a maximum asked caps what it gives.
func budgetFor(d backend.Device, ask uint64, src string, floor, headroom uint64) (uint64, string) {
	name := nn.BackendName(d.API())
	if ask > 0 && floor == 0 {
		return ask, src
	}
	free, total, err := d.Mem()
	if err != nil {
		if ask > 0 {
			return ask, src
		}
		return defaultBudget, fmt.Sprintf("the default: %v", err)
	}
	return budgetFrom(name, free, total, ask, src, floor, headroom)
}

// budgetFrom is budgetFor on a device that reports free of total.
func budgetFrom(backendName string, free, total, ask uint64, src string, floor, headroom uint64) (uint64, string) {
	if floor > 0 {
		limit, why := budgetFrom(backendName, sat(free, floor), total, 0, "", 0, headroom)
		why = fmt.Sprintf("%s, keeping %.2f GiB free", why, float64(floor)/(1<<30))
		if ask > 0 && ask < limit {
			return ask, fmt.Sprintf("%s (under the %.2f GiB %s leaves)", src, float64(limit)/(1<<30), why)
		}
		return limit, why
	}
	if free == 0 {
		return minBudget, fmt.Sprintf("the smallest budget: the device reports 0 of %.2f GiB free",
			float64(total)/(1<<30))
	}
	head := headroom
	if head == 0 {
		head = autoHeadroom(backendName, free)
	}
	if head > free/2 {
		head = free / 2
	}
	limit := free - head
	if limit < minBudget {
		limit = minBudget
	}
	what := "headroom"
	if headroom > 0 {
		what = "headroom asked"
	}
	return limit, fmt.Sprintf("%.2f GiB free less %.2f GiB %s",
		float64(free)/(1<<30), float64(head)/(1<<30), what)
}

// maxHeadroom caps the host's headroom (BudgetLeaving's), and a card's on a
// backend nobody has measured: Metal keeps it because nothing here says how
// much that driver takes beyond what the tier charges, not because it is right
// for it. Measure it as measuredHeadroom and measuredSPIRVHeadroom were, then
// give it its own.
const maxHeadroom = 1 << 30

// measuredHeadroom is what a CUDA card's default budget leaves the driver.
//
// What was measured: the card's growth beyond what the tier charged (VRAM's
// Grown, the driver's module memory for the kernels a run compiled) on a V100,
// with the CUDA driver of the box it was taken on, over a mixture of 40 blocks
// (354 kernels at depth 0, 733 at depth 8192: 15 and 66-72 MiB; 64.0 MiB at a
// context of 4096, 69.8 with a second instance of another context beside the
// first), a 30B-class mixture (102 MiB at depth 8192) and three smaller ones
// (10 to 32). And a budget 31 MiB under the card's free memory ran the 40-block
// mixture's 8192-token prompt and its decode in full without a decline, which
// bounds the peak under 165 MiB.
//
// What would invalidate it: growth follows the kernels compiled, so a model of
// more distinct block forms, a longer context (more key bounds a form is
// compiled at), more instances of distinct placements, or a driver that holds
// code differently moves it, and the figure here is only as good as the
// largest of those measured. TestHeadroomCoversTheCardsGrowth holds a model
// to it (JITLLM_HEADROOM_MODEL names a real one, JITLLM_HEADROOM_CTX the
// length), and a run that outgrows its headroom says so (VRAM.Over, printed
// by jitllm run) instead of failing in an allocation somewhere else.
const measuredHeadroom = 256 << 20

// measuredSPIRVHeadroom is what a Vulkan card's default budget leaves its
// driver. It is minHeadroom, the least the rule gives any backend, because
// what was measured is far below it.
//
// What was measured, as measuredHeadroom was (VRAM's Grown, read by jitllm
// run): on a V100-SXM2-16GB (sm_70), Phi-3.5-mini Q4_K_M at a context of 4096
// and of 16384 grew 4 MiB each and a hybrid mixture at 2048 grew 1 MiB; on an
// RTX 4070 (sm_89), Llama-3.2-3B Q4_K_M grew 8 MiB at 4096 and 34 MiB at 8192,
// Qwen3-1.7B 31 MiB at 8192, and a 4x0.6B mixture 0 at 4096. The largest over
// two architectures and five models is 34 MiB, against the 1 GiB this backend
// held back.
//
// What would invalidate it: the same as measuredHeadroom -- a model of more
// distinct block forms, a longer context, more instances, or a driver that
// holds pipelines differently. The figure is the rule's floor rather than the
// measurement, so it keeps 7x of margin over the largest growth read here, and
// a run that outgrows it says so (VRAM.Over).
//
// Why it is not left at 1 GiB: on a 16 GiB card the 768 MiB difference is
// eight pages of every layer of a 32-block model, and a 32670-token prompt
// whose history passed the budget sent its oldest pages to host memory and
// streamed them back every call -- with the card holding free memory the
// budget's guess said it did not have. The headroom is a reserve against the
// driver, so what is reserved has to be what the driver takes.
const measuredSPIRVHeadroom = minHeadroom

// minHeadroom is the least headroom the rule leaves any backend.
const minHeadroom = 256 << 20

// autoHeadroom is the memory a device's default budget leaves its driver when
// none was asked (WithHeadroom): an eighth of free at most the backend's
// ceiling, at least minHeadroom.
func autoHeadroom(backendName string, free uint64) uint64 {
	ceil := uint64(maxHeadroom)
	switch backendName {
	case "cuda":
		ceil = measuredHeadroom
	case "vulkan":
		ceil = measuredSPIRVHeadroom
	}
	return max(min(free/8, ceil), minHeadroom)
}

func unified(d backend.Device) bool {
	u, ok := d.(backend.Unified)
	return ok && u.UnifiedMemory()
}

func specText(s string) string {
	if strings.TrimSpace(s) == "" {
		return "auto"
	}
	return s
}

// Budget is one device's allowance and where it comes from, so a report can
// say "out of the card" or "out of the host's memory" beside the figure.
// Limit and Used count everything the tier holds on the device, not only
// weights: GPU.VRAM breaks Used down into weights and the buffers beside
// them, and names the blocks the device runs.
type Budget struct {
	Device string // the device label, ordinal included
	Name   string // the name -devices gave it (cuda:0, vulkan:1), as a placement names it
	// Limit is the bytes the tier may charge on this device: the blocks'
	// weights, the head, the history, the recurrent state, the scratches and
	// the driver's rounding of them.
	Limit uint64
	// Used is what it has charged against Limit now.
	Used uint64
	Why  string // where Limit came from, in words
	// Floor is the memory the device keeps free (KeepFree), 0 none.
	Floor uint64
	Pool  string // the heap Limit is spent from
	// PoolLimit is what that heap allows in total. It is smaller than the sum of
	// its devices' limits exactly when the devices share bytes.
	PoolLimit uint64
	// PoolUsed is what every device spending that heap has charged to it.
	PoolUsed uint64
	// Host is set when the pool is the host's memory, so these bytes come off
	// the host's own budget.
	Host bool
}

// DeviceFree is what each device's driver reports free, fastest device first,
// 0 where it cannot say. It asks the driver, where Budgets reads only the
// tier's own ledger: a buffer the ledger never charged still shows here.
func (g *GPU) DeviceFree() []uint64 {
	out := make([]uint64, len(g.devs))
	for i, d := range g.devs {
		if free, _, err := d.dev.Mem(); err == nil {
			out[i] = free
		}
	}
	return out
}

// Hardware is the physical device behind one device of the tier, whatever
// spec opened it: `cuda`, `cuda:1`, `gpu` and `vulkan:N` reaching one card all
// give the same Key.
type Hardware struct {
	// Key is the device's identity (backend.Identity: the UUID CUDA and
	// Vulkan both report for one card, so one card under two APIs is one
	// Key), or Ref when the backend cannot say.
	Key string
	// Ref is the backend and the device's ordinal in it, as -devices names it
	// ("cuda:1", "vulkan:0", "metal"); the backend name and the device name
	// when the backend reports no ordinal.
	Ref string
	// Name is what -devices called it (Budget.Name): "cuda:1", "gpu:0", or ""
	// when the entry opened several devices.
	Name string
}

// Hardware names the physical device behind each of the tier's devices,
// fastest first. It is what a caller sharing devices between tiers keys on (a
// server serialising sessions per card): two tiers' entries are equal exactly
// when they are one device.
func (g *GPU) Hardware() []Hardware {
	out := make([]Hardware, 0, len(g.devs))
	for _, d := range g.devs {
		h := Hardware{Ref: nn.BackendName(d.dev.API()) + ":" + d.dev.Name(), Name: d.name}
		if o := ordinalOf(d.dev); o >= 0 {
			h.Ref = DeviceName(d.dev.API() + ":" + strconv.Itoa(o))
		}
		h.Key = h.Ref
		if id := backend.IdentityOf(d.dev); id.Known() {
			h.Key = id.Key
		}
		out = append(out, h)
	}
	return out
}

// Priced is the hardware model device i of the tier is (probe.GPUName, as
// the hardware table keys it) and the profile the tier prices it with
// (Config.Profile), in Hardware's order; ok is false where it has none.
func (g *GPU) Priced(i int) (name string, p cost.Profile, ok bool) {
	d := g.devs[i].dev
	if g.Profile != nil {
		p, ok = g.Profile(d)
	}
	return hw.GPUName(d), p, ok
}

// TuneKey is tuner's key in the tune store, at revision rev and shape
// shape, for an answer measured on device i of the tier (tune.CardKey).
func (g *GPU) TuneKey(i int, tuner string, rev int, shape string) (tune.Key, bool) {
	return tune.CardKey(g.devs[i].dev, tuner, rev, shape)
}

// Budgets is every device's allowance, fastest first.
func (g *GPU) Budgets() []Budget {
	out := make([]Budget, 0, len(g.devs))
	for _, d := range g.devs {
		d.mu.Lock()
		b := Budget{Device: d.Stats.Device, Name: d.name, Limit: d.limit, Used: d.used, Why: d.why, Floor: d.floor}
		d.mu.Unlock()
		if d.pool != nil {
			b.Pool, b.PoolLimit, b.PoolUsed, b.Host = d.pool.Name(), d.pool.Limit(), d.pool.Used(), d.pool.Host()
		}
		out = append(out, b)
	}
	return out
}

// HostReserved is how many bytes of the host's memory this tier holds now: what
// the devices on the host's memory have charged to their pool (blocks, KV
// pages, scratch, the driver's rounding), plus what the packed arena retains.
// The host takes it off its own budgets (engine.Instance.SetPageBudget,
// engine.Instance.SetMemBudget, the host page cache's ceiling), and it moves
// with placement: an integrated GPU holding nothing costs the host nothing,
// however large the pool it may grow into. Zero when no device is on the
// host's memory and the arena holds nothing.
//
// A limit caps; it is not a charge on the host. Charging the pool's limit was
// a quarter of the host budget taken from the pager for an iGPU that held no
// block (TestHostLosesOnlyWhatAUnifiedDeviceHolds), and charging the arena's
// was every byte a streamed container's pages had to stay resident in, for an
// arena that holds no container weight (TestStreamedPagesAreReadOnce).
func (g *GPU) HostReserved() uint64 {
	if g == nil {
		return 0
	}
	// The cards' frames keep host memory beyond their staging: the banks of
	// the blocks they stream.
	var frames uint64
	for _, d := range g.devs {
		frames += d.framesHeld()
	}
	if g.hostPool == nil {
		// No device on the host's memory, but the arena is still host memory.
		return g.arenaHeld() + frames
	}
	return g.hostPool.Used() + g.arenaHeld() + frames
}

// arenaHeld is the host memory the packed arena retains now. It is host RAM
// the tier spends, so HostReserved includes it; it grows only up to the
// arena's limit, and the host's budgets follow it as it does (followSystem
// and the host page cache re-read HostReserved). A unified device that wraps
// arena bytes charges nothing to its own budget or pool (resident.bytes)
// because those bytes are counted here, once.
func (g *GPU) arenaHeld() uint64 {
	if g == nil || g.Config == nil {
		return 0
	}
	return g.Config.arena.Used()
}

// enumerating is do marked as part of a device search.
func enumerating(do backend.Opts) backend.Opts {
	do.Enumerating = true
	return do
}
