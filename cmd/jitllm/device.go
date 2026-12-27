package main

import (
	"fmt"
	"strings"
	"sync"

	"github.com/jitllm/jitllm/backend/vulkan"
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/sched"
)

// One binary: importing engine/device/gpu costs only libc and libdl, since the CUDA,
// Vulkan and Metal drivers are dlopen'd. The no-cgo property is untouched:
// goffi reaches the drivers through dlopen.

// deviceDefault is the -devices a subcommand runs on when none is given.
func deviceDefault(cmd string) string {
	switch cmd {
	case "batch":
		return "gpu:0"
	case "share":
		return "cuda:0"
	}
	return "auto"
}

// reachesVulkan reports whether the command args name can open a Vulkan
// device: one that lists every backend's devices, or one whose -devices (its
// default when the flag is absent) holds auto, all, gpu or a vulkan entry.
func reachesVulkan(args []string) bool {
	if len(args) == 0 {
		return false
	}
	switch args[0] {
	case "hardware", "doctor", "probe":
		return true
	case "run", "speed", "batch", "share", "embed", "tag", "redact", "decide", "verify":
	default:
		return false
	}
	spec := deviceDefault(args[0])
	for i := 1; i < len(args); i++ {
		if args[i] == "--" {
			break
		}
		name, val, hasVal := strings.Cut(strings.TrimLeft(args[i], "-"), "=")
		if !strings.HasPrefix(args[i], "-") || name != "devices" {
			continue
		}
		switch {
		case hasVal:
			spec = val
		case i+1 < len(args):
			i++
			spec = args[i]
		}
	}
	es, err := gpu.ParseDevices(spec)
	if err != nil {
		return true // the subcommand refuses the spec; until then nothing changes
	}
	for _, e := range es {
		switch e.API {
		case "auto", "all", "gpu", "spirv":
			return true
		}
	}
	return false
}

// vulkanDriver loads the Vulkan driver beside the start, to be held for the
// process's life (vulkan.Driver), when the command can open a Vulkan device.
// Loading it brings up every card the driver sees, 0.3 to 5 s on a V100 box of
// eight, and on NVIDIA an instance holds a context on the box's first card for
// as long as it lives, so a command that cannot open a Vulkan device makes
// none. A nil channel is a driver never loaded.
func vulkanDriver(args []string) chan *vulkan.Driver {
	if !reachesVulkan(args) {
		return nil
	}
	keep := make(chan *vulkan.Driver, 1)
	go func() {
		d, _ := vulkan.NewDriver()
		keep <- d
	}()
	return keep
}

// openedDevices is what openDevices returned, handed across a goroutine.
type openedDevices struct {
	dev   device.Card
	close func()
	name  string
	err   error
}

// openDevicesBeside starts openDevices on a goroutine of its own and returns
// the wait for what it opened: a card's driver takes up to seconds to bring
// it up, and the caller composes meanwhile.
func openDevicesBeside(spec string, vram sched.Mem, hostBudget uint64, streamGroups, stepRows int, extra ...gpu.Option) func() openedDevices {
	ch := make(chan openedDevices, 1)
	go func() {
		var o openedDevices
		o.dev, o.close, o.name, o.err = openDevices(spec, vram, hostBudget, streamGroups, stepRows, extra...)
		ch <- o
	}()
	return sync.OnceValue(func() openedDevices { return <-ch })
}

// openDevices resolves -devices. The flag is plural because a host can have
// several cards and the placement question is "which of them", not "GPU or
// not". gpu.ParseDevices is the grammar:
//
//	auto                 the device measured best and every other card of its
//	                     backend, with the CPU -- and no GPU is a CPU machine
//	all, gpu             every distinct device on the host, fastest first
//	cpu                  no device at all
//	gpu:N                the Nth device backend.Open reports
//	cuda, vulkan         every device of that backend, fastest first
//	cuda:0, vulkan:1     one named device, by ordinal (CUDA) or index/name (Vulkan)
//	...=3G               that device's weight budget, overriding -vram
//
// Each change of device costs the residual stream a round trip home, so the
// router places a model on the fewest cards that hold it, fastest first: a
// model that fits one card stays on it, and auto's other cards take only what
// it could not hold. A selector pins exactly one device.
//
// -vram 0 (the default) asks each device what it has free and leaves headroom.
// See tier.budgetFor.
//
// streamGroups is the container's own answer (jlm.streamGroupsFor), or 0 to let
// the tier choose; the environment override in gpuOptions runs after this and
// wins.
//
// extra is options the caller adds, such as -keep-free's (gpu.WithKeepFree).
func openDevices(spec string, vram sched.Mem, hostBudget uint64, streamGroups, stepRows int, extra ...gpu.Option) (device.Card, func(), string, error) {
	if hostBudget == 0 {
		hostBudget = gcPlan().Budget()
	}
	es, err := gpu.ParseDevices(spec)
	if err != nil {
		return nil, nil, "", err
	}
	// cpu alone is the one spec that opens nothing. Beside a device it lists
	// the CPU as one more device the engine may choose (engine.WithCPU).
	device := false
	for _, e := range es {
		device = device || e.Device()
	}
	if !device {
		return nil, func() {}, "cpu", nil
	}
	base := []gpu.Option{
		gpu.WithDevices(spec),
		gpu.WithBudget(vram),
		gpu.WithHostBudget(hostBudget),
	}
	if streamGroups > 0 {
		base = append(base, gpu.WithConfig(func(c *gpu.Config) { c.StreamGroupsStart = streamGroups }))
	}
	if stepRows > 0 {
		base = append(base, gpu.WithConfig(func(c *gpu.Config) { c.StepRows = stepRows }))
	}
	base = append(base, extra...)
	g, err := gpu.OpenWith(append(base, gpuOptions()...)...)
	if err != nil {
		// auto is the only spec for which a missing GPU is not an error:
		// anything that names a device asked for that device.
		if len(es) == 1 && es[0].API == "auto" {
			return nil, func() {}, "cpu (" + err.Error() + ")", nil
		}
		return nil, nil, "", err
	}
	return g, g.Close, g.Name(), nil
}

// relocatable refuses -relocate on a device spec that leaves the CPU out.
// Relocating moves blocks to the CPU, and a spec that names only cards asked
// for them and nothing else (engine.WithDevices).
func relocatable(spec string) error {
	ok, err := gpu.ListsCPU(spec)
	if err != nil || ok {
		return err
	}
	return fmt.Errorf("-relocate moves blocks to the CPU, and -devices %q leaves it out: "+
		"use auto, or add cpu (-devices %s,cpu)", spec, spec)
}

// deviceStats is what the tier will admit about a run, which matters because
// "over the configured budget" and "the card is full" are opposite facts.
func deviceStats(d device.Card) string {
	g, ok := d.(*gpu.GPU)
	if !ok {
		return ""
	}
	st := g.Stats()
	s := fmt.Sprintf("%.2f GiB resident", float64(g.Bytes())/(1<<30))
	// Where the budget went: a footprint above another build's is read here
	// before anything is guessed.
	const gib = 1 << 30
	// "composed" named an ACTION for a BUFFER and read as composition at a
	// step, which does not happen (composeseal's gates): these are the formed
	// parts' own buffers, a prompt part's sized at its rows and key bound.
	// The history figure is what the SESSIONS hold of that pool. It is not a
	// real allocation the moment a block is taken, which is what the clause it
	// replaces used to say: a card's text history is paged (devTier.pagedPlan;
	// initKVCap sets it for every text plan), its pages belong to a sequence
	// and are taken as that sequence's rows are written. So where this line is
	// printed at placement it reads zero however much history the cards are
	// about to hold. It is printed at zero all the same -- the clause it
	// replaces was printed only above zero, and a clause that disappears reads
	// as "the card holds no history", which is how it was read against a
	// 40-block model whose every block was on the cards.
	s += fmt.Sprintf(" (scratch %.2f, part buffers %.2f, history pool %.2f GiB holding %.2f GiB of session history so far)",
		float64(st.ScratchBytes)/gib, float64(st.ComposedBytes)/gib, float64(st.KVPoolBytes)/gib,
		float64(st.KVBytes)/gib)
	// What ran on the matrix unit: "it made no difference" and "it never
	// ran" are otherwise the same number.
	if m, a := st.MatrixPart(device.EveryPart), st.AttendPart(device.EveryPart); m > 0 || a > 0 {
		s += fmt.Sprintf(", %d launches on the matrix unit (%d of them attention)", m, a)
	}
	// Whether the decode replayed a captured graph or issued its launches one
	// by one: the same tokens either way, a different per-token cost.
	if st.Captures > 0 {
		s += fmt.Sprintf(", %d graph capture(s)", st.Captures)
	}
	// With more than one device, say what each took: the total cannot tell
	// "both took half" from "the second took nothing".
	if g.Devices() > 1 {
		per := g.DevStats()
		for i, n := range g.Placed() {
			served, _ := per[i].ServedPart(device.EveryPart)
			s += fmt.Sprintf("\n          %-30s %d block(s), %d composed part step(s)",
				per[i].Device, n, served)
		}
		if c := g.Crossings(); c > 0 {
			s += fmt.Sprintf("\n          %d device change(s) per token: the residual stream "+
				"comes home and goes out again at each one", c)
		}
	}
	// A set change is not a device change, and reading one as the other sent a
	// session hunting a 40-block model's "20 device changes" on four cards
	// that held it in four contiguous runs. It still costs a submission each
	// unless the runs chain, so it is printed -- for one device too.
	if c := g.SetChanges(); c > 0 {
		s += fmt.Sprintf("\n          %d scratch-set change(s) per token: blocks attending at "+
			"another geometry, a submission each unless the runs chain", c)
	}
	if st.NoRoom > 0 {
		s += fmt.Sprintf("; %d tensors the DEVICE refused (out of memory), so those matvecs "+
			"ran on the CPU and this rate is not comparable with a run that had the card to itself",
			st.NoRoom)
	}
	// Device KV paging, which a rate alone cannot show: a history whose oldest
	// pages are at home is attended in passes of the pool's free ids, through
	// staged kernels instead of the flash form, so a row that streams is not
	// measuring the same attention path as one that does not. The width is
	// printed because a pass a page wide re-uploads the prefix a page at a
	// time (gpu.StreamPasses is what the pool reserves ids to hold it at).
	if st.KVEvictions > 0 || st.KVStreamPasses > 0 {
		s += fmt.Sprintf("; %d KV page(s) sent home (%d still there), %d streamed pass(es), "+
			"narrowest %d page(s) a pass, deepest prefix %d pass(es)",
			st.KVEvictions, st.KVHomePages, st.KVStreamPasses, st.KVStreamWidth, st.KVStreamDeepest)
	}
	// Load is pack-or-upload, so both terms are printed. The end-of-run
	// "device cost" line prints the same over the whole run; the difference is
	// what the tokens paid.
	if st.TPack > 0 || st.TUpload > 0 {
		s += fmt.Sprintf("; prep %.0f ms pack + %.0f ms upload",
			float64(st.TPack.Microseconds())/1000, float64(st.TUpload.Microseconds())/1000)
	}
	// Composition is most of a cold load: the forms the composer made, those
	// asked side by side ahead of the walk, the kernels compiled and those
	// taken from a card that held them, and the time the asks took summed
	// over the cards.
	if st.FormAsks > 0 {
		s += fmt.Sprintf("; composed %d form(s), %d ahead, %d kernel(s) compiled, %d taken from the card's, %.1f s asking",
			st.ComposerRuns, st.FormedAhead, st.PartKernels-st.KernelsShared, st.KernelsShared, st.FormTook.Seconds())
	}
	if st.Declined > 0 {
		s += fmt.Sprintf("; %d over the -vram budget (%s)", st.Declined, st.DeclineWhy)
	}
	// A paging device uploads blocks every token, which otherwise looks like a
	// slow kernel.
	if st.SessionDeclines > 0 {
		s += fmt.Sprintf("; %d refusal(s) of a later session's history (tier.Config.Sessions "+
			"reserves room for it)", st.SessionDeclines)
	}
	if st.PageIns > 0 || st.PageOuts > 0 {
		s += fmt.Sprintf("; %d slot(s), %d page-in(s), %d page-out(s)", st.Slots, st.PageIns, st.PageOuts)
	}
	return s
}

// historyHome names the part of a card's history that is not on the card: the
// pages HistoryRoom sent to host memory, read back in passes at every step
// (engine/historyroom.go).
//
// Printed at zero too. A clause that disappears when its figure is zero is
// the very trap this line exists to escape -- "the card holds all of it" and
// "this was not printed" then read the same, which is how a history figure
// that only ever printed above zero was taken for a card holding none. It
// also means every run exercises it, rather than only a run whose history
// outgrew its card.
func historyHome(s gpu.Stats) string {
	return fmt.Sprintf(", %d page(s) of it in host memory", s.KVHomePages)
}

// hostReserved is how much of the host's weight budget the tier may fill with
// device weights: nonzero only when a device's memory IS the host's.
func hostReserved(d device.Card) uint64 {
	if g, ok := d.(*gpu.GPU); ok {
		return g.HostReserved()
	}
	return 0
}

// deviceBudgets is one line per device: what it may hold, where that number came
// from, and which heap it comes out of.
//
// The pool is named on every line: two 6 GiB budgets are 12 GiB on two cards
// but come off the host's own budget for an integrated GPU.
func deviceBudgets(d device.Card) string {
	g, ok := d.(*gpu.GPU)
	if !ok {
		return ""
	}
	var b strings.Builder
	for _, x := range g.Budgets() {
		fmt.Fprintf(&b, "\n          %-30s budget %6.2f GiB  (%s)", x.Device,
			float64(x.Limit)/(1<<30), x.Why)
		if x.Floor > 0 {
			fmt.Fprintf(&b, "\n          %-30s   keeping %.2f GiB of it free, watched while it runs", "",
				float64(x.Floor)/(1<<30))
		}
		if x.Pool != "" {
			fmt.Fprintf(&b, "\n          %-30s   from pool %q, %.2f GiB", "",
				x.Pool, float64(x.PoolLimit)/(1<<30))
			if x.Host {
				fmt.Fprint(&b, " -- the HOST's own memory, taken off its weight budget")
			}
		}
	}
	return b.String()
}
