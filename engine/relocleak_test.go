//go:build linux

package engine

import (
	"bufio"
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"runtime/pprof"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
	"weak"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/offheap"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
	"github.com/jitllm/jitllm/sched"
)

// devMem is what one device holds, each count by the one who keeps it: the
// backend's buffers, the tier's ledger and its parts, the driver's free bytes.
type devMem struct {
	name string
	v    [devFields]uint64
}

const (
	devAllocated = iota
	devCharged
	devKV
	devKVPool
	devRec
	devHead
	devScratch
	devComposed
	devBank
	devFree
	devKVFree
	devFields
)

func devFieldName(f int) string {
	return [devFields]string{
		"buffers by the backend's count", "the tier's charge less the driver's rounding",
		"attention history", "the KV pool", "recurrent state", "the output projection",
		"scratch", "composed parts' scratch", "shared expert banks", "free by the driver",
		"free KV pool",
	}[f]
}

// hostMem is what the host holds of the engine's: the off-heap mappings by
// the kernel's count ([anon:jitllm], their size and what of them is
// resident), the generated code's executable mappings, the driver's device
// mappings, the Go live heap and goroutines.
type hostMem struct {
	mapped, resident, code, driver, heap uint64
	goroutines                           int
}

type relocMem struct {
	dev   []devMem
	host  hostMem
	owned backend.Owned
}

// relocMemNow reads every count after a collection: the heap is what is still
// reachable, and a code mapping whose owner was dropped has had its finalizer.
func relocMemNow(t *testing.T, g *gpu.GPU) relocMem {
	t.Helper()
	runtime.GC()
	runtime.GC()
	time.Sleep(20 * time.Millisecond)
	var r relocMem
	st, free := g.DevStats(), g.DeviceFree()
	for i, s := range st {
		d := devMem{name: s.Device}
		d.v[devAllocated] = s.Allocated
		d.v[devCharged] = s.BudgetUsed - min(s.RoundingBytes, s.BudgetUsed)
		d.v[devKV] = s.KVBytes
		d.v[devKVPool] = s.KVPoolBytes
		d.v[devRec] = s.RecBytes
		d.v[devHead] = s.HeadBytes
		d.v[devScratch] = s.ScratchBytes
		d.v[devComposed] = s.ComposedBytes
		d.v[devBank] = s.SharedBankBytes
		d.v[devFree] = free[i]
		d.v[devKVFree] = s.KVFreeBytes
		r.dev = append(r.dev, d)
	}
	r.host = hostMemNow(t)
	r.owned = g.Counters().OwnedNow()
	return r
}

func hostMemNow(t *testing.T) hostMem {
	t.Helper()
	h := hostMem{heap: liveHeap(), goroutines: runtime.NumGoroutine()}
	b, err := os.ReadFile("/proc/self/smaps")
	if err != nil {
		t.Fatalf("the host's mappings cannot be read: %v", err)
	}
	ours := false
	sc := bufio.NewScanner(bytes.NewReader(b))
	for sc.Scan() {
		f := strings.Fields(sc.Text())
		if len(f) >= 5 && strings.Contains(f[0], "-") && len(f[1]) == 4 {
			lo, hi, _ := strings.Cut(f[0], "-")
			a, err1 := strconv.ParseUint(lo, 16, 64)
			z, err2 := strconv.ParseUint(hi, 16, 64)
			if err1 != nil || err2 != nil {
				continue
			}
			path := strings.Join(f[5:], " ")
			ours = path == "[anon:"+offheap.MappingName+"]"
			switch {
			case ours:
				h.mapped += z - a
			case path == "" && f[1][2] == 'x':
				h.code += z - a
			case strings.HasPrefix(path, "/dev/nvidia"):
				h.driver += z - a
			}
			continue
		}
		if ours && len(f) == 3 && f[0] == "Rss:" {
			kb, _ := strconv.ParseUint(f[1], 10, 64)
			h.resident += kb << 10
		}
	}
	return h
}

// relocSlack is how far a count may sit past its baseline and still be the
// same state. The ledgers are exact: a byte more is a byte held. The driver's
// free bytes move in its own allocations' 2 MiB granules beside ours (a
// context's lazily grown heaps, a launch's local memory, the sub-allocator
// under small buffers, which keeps a few granules past their last buffer and
// gives them back: the streamed arm's card sat up to 6 MiB below its second
// cycle over twelve cycles, its buffers, kernels and recordings level, and
// came back), and the Go heap holds what the runtime and the test's own slices
// keep. The buffers, kernels and recordings are counted exactly beside it.
//
// driverMaps, across rounds only, is the NVIDIA Vulkan driver's own host
// mappings of /dev/nvidiactl: it maps them in 4 MiB chunks inside
// vkCreateComputePipelines and keeps them for the pipelines it makes next
// until the instance goes. Measured on the windowed arm on two cards over six
// rounds: 4 MiB more in round 1 and in round 2, then level through round 5,
// each later round making and destroying its 1220 pipelines in them, and
// every pipeline, layout, shader module and pool the backend made destroyed
// at each close (counted at libvulkan); two Vulkan cards took 8 MiB in round
// 1 and none after, and the CUDA cards alone map nothing past round 0.
type relocSlack struct {
	driverFree, driverMaps, heap uint64
}

// grew is every count of now past base by more than the slack, named by its
// device or the host's part and the bytes.
func (now relocMem) grew(base relocMem, sl relocSlack, final bool) []string {
	var out []string
	for i := range now.dev {
		if i >= len(base.dev) {
			break
		}
		d, b := now.dev[i], base.dev[i]
		// The KV pool keeps the pages a closed session gave back as free room
		// for the next (kvCompact returns it when something needs it): the
		// pool, and the buffers holding it, may grow by its free pages and by
		// nothing else.
		pool := d.v[devKVFree] - min(d.v[devKVFree], b.v[devKVFree])
		for f := 0; f < devFields; f++ {
			switch f {
			case devKVFree:
				continue
			case devFree:
				// The driver's free bytes swing as a pool grows and shrinks
				// beneath it, and come back: a drop is a leak once it holds
				// at the last cycle.
				if final && b.v[f] > d.v[f]+sl.driverFree+pool {
					out = append(out, fmt.Sprintf("%s: %d bytes fewer %s (%d -> %d)", d.name, b.v[f]-d.v[f], devFieldName(f), b.v[f], d.v[f]))
				}
				continue
			}
			slack := uint64(0)
			if f == devAllocated || f == devCharged || f == devKVPool {
				slack = pool
			}
			if d.v[f] > b.v[f]+slack {
				out = append(out, fmt.Sprintf("%s: %d bytes more %s (%d -> %d, %d more of free KV pool)", d.name, d.v[f]-b.v[f], devFieldName(f), b.v[f], d.v[f], pool))
			}
		}
	}
	host := func(what string, b, n, slack uint64) {
		if n > b+slack {
			out = append(out, fmt.Sprintf("host: %d bytes more %s (%d -> %d)", n-b, what, b, n))
		}
	}
	host("off-heap mapped", base.host.mapped, now.host.mapped, 0)
	host("off-heap resident", base.host.resident, now.host.resident, 0)
	host("generated code mapped", base.host.code, now.host.code, 0)
	host("driver device mappings", base.host.driver, now.host.driver, sl.driverMaps)
	host("Go live heap", base.host.heap, now.host.heap, sl.heap)
	if now.host.goroutines > base.host.goroutines {
		out = append(out, fmt.Sprintf("host: goroutines %d -> %d", base.host.goroutines, now.host.goroutines))
	}
	o, b := now.owned, base.owned
	if o.Devices != b.Devices || o.Queues != b.Queues || o.Kernels > b.Kernels || o.Recordings > b.Recordings {
		out = append(out, fmt.Sprintf("driver objects owned %+v -> %+v", b, o))
	}
	return out
}

func (r relocMem) String() string {
	var sb strings.Builder
	for _, d := range r.dev {
		fmt.Fprintf(&sb, "%s[alloc %d charged %d kv %d pool %d poolfree %d rec %d head %d scratch %d composed %d free %d] ",
			d.name, d.v[devAllocated], d.v[devCharged], d.v[devKV], d.v[devKVPool], d.v[devKVFree], d.v[devRec], d.v[devHead],
			d.v[devScratch], d.v[devComposed], d.v[devFree])
	}
	fmt.Fprintf(&sb, "host[mapped %d resident %d code %d driver %d heap %d goroutines %d] owned%+v",
		r.host.mapped, r.host.resident, r.host.code, r.host.driver, r.host.heap, r.host.goroutines, r.owned)
	return sb.String()
}

// leakArm is one model the relocation leak gate cycles: how it opens, its
// instance's and its tier's options, and the paths it takes.
type leakArm struct {
	name string
	path func(t *testing.T) string
	inst func(m *model.Model) []Option
	tier func(m *model.Model) []gpu.Option
	// prefix: a cached prompt each cycle, its sessions sharing a store;
	// restores: and its prefix restored from the second on.
	prefix, restores bool
	// selected names what the arm is for missing from what the card holds
	// once a cycle has run, "" when it is there.
	selected func(st gpu.Stats, in *Instance) string
}

func relocLeakArms() []leakArm {
	at := func(name string) func(t *testing.T) string {
		return func(t *testing.T) string { return jlmOf(t, testmodels.Path(name)) }
	}
	return []leakArm{
		// Dense, its host blocks paged under a budget below the model: every
		// move to the CPU faults frames in and evicts.
		{name: "paged", path: at("tinyllama-1.1b-q3_K_M.gguf"), prefix: true, restores: true,
			inst: func(m *model.Model) []Option { return []Option{WithPageBudget(sched.Bytes(4 * m.PageSize()))} }},
		// Windowed layers and KV-sharing groups read across the cards.
		{name: "windowed", path: at("gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf"), prefix: true},
		// Recurrent state beside attention.
		{name: "hybrid", path: at("qwen35/Qwen3.5-0.8B-Q4_K_M.gguf"),
			selected: func(st gpu.Stats, _ *Instance) string {
				return missingIf(st.RecBytes == 0, "no recurrent state on the card")
			}},
		// Latent attention's history, and a mixture.
		{name: "latent", path: at("synth-deepseek-lite" + q8Suffix),
			selected: func(_ gpu.Stats, in *Instance) string {
				return missingIf(!slices.ContainsFunc(in.kv.layers, func(l kvPages) bool { return l.latent }), "no latent history")
			}},
		// Experts streamed through the card's pages.
		{name: "streamed", path: at(mixedSpaceModel),
			inst: func(*model.Model) []Option { return []Option{WithSplitSelection(false)} },
			tier: func(m *model.Model) []gpu.Option { return streamedSpace(m.Cfg.NExpertUsed + 1) },
			selected: func(st gpu.Stats, _ *Instance) string {
				return missingIf(st.StreamFills == 0, "no streamed expert bank filled")
			}},
	}
}

// TestRelocationLeavesNothingBehind cycles every relocation a serving process
// makes, with sessions decoding between the moves, and requires every count
// of memory, on each side of each move, back at the second cycle's level
// after every later one (the first two warm what a first use grows: a pool,
// a driver's heaps): the cards' buffers by the backend's own count, the
// tier's ledger and its parts (history, its pool past its free pages,
// recurrent state, the projection, scratch, composed parts, expert banks),
// the driver's free bytes, and on the host the off-heap mappings
// ([anon:jitllm]) and what of them is resident, the generated code's
// mappings, the driver's mappings, the Go live heap and the goroutines. And
// at each close, the tier's ledgers back to before the model opened, and
// every host and driver count back to the first round's close.
//
// A cycle: two sequences decoding in one batch; every block to the CPU and
// back; the projection to the CPU and back; the upper half to the CPU
// prepared beside the decode and committed, and a move prepared and
// cancelled; a session parked while its blocks go to the CPU and back, then
// resumed; the seam shrunk and grown; the card's budget squeezed (its blocks
// demoted or paged out) and given back (offered again). With two cards: every
// block to the other card and back, the projection with it, the upper half
// split across the cards (a history read across them), a prepared move
// straight between the cards and one cancelled, and a second instance running
// a block on the other card, closed after its moves. The arms that share a
// prefix run a cached prompt each cycle whose card pages go home with their
// blocks and come back. The picture input arm moves the blocks a picture's rows cross between
// pictures.
//
// VIOLATION SIGNATURE: a free skipped on a move path fails the cycle after
// it, naming the device and the bytes ("cuda:1: 20971520 bytes more buffers
// by the backend's count", "host: 1048576 bytes more off-heap mapped").
func TestRelocationLeavesNothingBehind(t *testing.T) {
	if testing.Short() {
		t.Skip("cycles real models through every relocation")
	}
	for _, arm := range relocLeakArms() {
		for _, cards := range []int{1, 2} {
			t.Run(fmt.Sprintf("%s/%dcard", arm.name, cards), func(t *testing.T) { relocLeakRun(t, arm, cards) })
		}
	}
	for _, cards := range []int{1, 2} {
		t.Run(fmt.Sprintf("picture/%dcard", cards), func(t *testing.T) { relocLeakPictureInput(t, cards) })
	}
}

const relocLeakRoundsN = 2

const relocLeakCycles = 5

func relocLeakRun(t *testing.T, arm leakArm, cards int) {
	path := arm.path(t)
	var gopts []gpu.Option
	if arm.tier != nil {
		probe, err := model.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		gopts = arm.tier(probe)
		probe.Close()
	}
	if os.Getenv("JITLLM_TEST_FREE_IDLE_CODE") == "1" {
		gopts = append(gopts, gpu.WithIdleCodeFreed(true))
	}
	relocLeakRounds(t, cards, gopts, func(g *gpu.GPU, devs []string, sl relocSlack, watch relocWatch) {
		relocLeakRound(t, g, path, arm, devs, sl, watch)
	})
}

// relocLeakRounds opens a tier of cards devices and runs round on it
// relocLeakRoundsN times, each opening and closing its model: the tier's
// ledgers back to before the first after each, and every count back to the
// first round's close after the second.
func relocLeakRounds(t *testing.T, cards int, gopts []gpu.Option, round func(g *gpu.GPU, devs []string, sl relocSlack, watch relocWatch)) {
	t.Helper()
	var devs []string
	if cards == 2 {
		a, b := moveDevices(t)
		devs = []string{a, b}
	} else {
		devs = stepDevices()[:1]
	}
	gopts = append([]gpu.Option{gpu.WithDevices(strings.Join(devs, ",")), gpu.WithDeviceTune(gpu.TuneOff)}, gopts...)
	g, err := openGPU(t, gopts...)
	if err != nil || g == nil {
		noDevice(t, strings.Join(devs, ","), err)
	}
	defer g.Close()
	if cards == 2 {
		distinctCards(t, g)
	}
	sl := relocSlack{driverFree: 8 << 20, heap: 1 << 20}
	pre := relocMemNow(t, g)
	var firstClose relocMem
	for r := 0; r < relocLeakRoundsN; r++ {
		var watched []string
		var gone []func() bool
		round(g, devs, sl, func(what string, g func() bool) {
			watched, gone = append(watched, what), append(gone, g)
		})
		post := relocMemNow(t, g)
		for i, isGone := range gone {
			if !isGone() {
				t.Errorf("round %d closed: %s is still reachable, and everything it holds on the heap", r, watched[i])
			}
		}
		relocLeakProfile(t, "close"+strconv.Itoa(r))
		t.Logf("round %d closed: %v", r, post)
		for i := range post.dev {
			for _, f := range []int{devAllocated, devCharged, devKV, devKVPool, devRec, devHead, devScratch, devComposed, devBank} {
				if post.dev[i].v[f] > pre.dev[i].v[f] {
					t.Errorf("round %d closed: %s holds %d bytes more %s than before the model opened (%d -> %d)",
						r, post.dev[i].name, post.dev[i].v[f]-pre.dev[i].v[f], devFieldName(f), pre.dev[i].v[f], post.dev[i].v[f])
				}
			}
		}
		if post.host.mapped > pre.host.mapped {
			t.Errorf("round %d closed: the host maps %d bytes more off the heap than before the model opened (%d -> %d)",
				r, post.host.mapped-pre.host.mapped, pre.host.mapped, post.host.mapped)
		}
		if r == 0 {
			firstClose = post
			continue
		}
		rs := sl
		rs.driverMaps = 8 << 20
		for _, e := range post.grew(firstClose, rs, true) {
			t.Errorf("round %d closed, against round 0's close: %s", r, e)
		}
	}
}

// relocWatch is told an object a round makes and how to ask whether the
// collector has taken it.
type relocWatch func(what string, gone func() bool)

// goneOnce is whether p is unreachable, asked after a collection.
func goneOnce[T any](p *T) func() bool {
	w := weak.Make(p)
	return func() bool { return w.Value() == nil }
}

// relocLeakProfile writes the heap's profile as what into the directory
// JITLLM_LEAK_PROFILES names, if it names one.
func relocLeakProfile(t *testing.T, what string) {
	dir := os.Getenv("JITLLM_LEAK_PROFILES")
	if dir == "" {
		return
	}
	// Every allocation from here on is sampled: the model's open and
	// composition before the first profile are what a profile need not name.
	runtime.MemProfileRate = 1
	f, err := os.Create(filepath.Join(dir, strings.ReplaceAll(t.Name(), "/", "_")+"."+what+".heap"))
	if err != nil {
		t.Logf("no heap profile: %v", err)
		return
	}
	defer f.Close()
	pprof.Lookup("heap").WriteTo(f, 0)
}

// relocLeakCheck holds cycle c's counts to cycle 1's.
func relocLeakCheck(t *testing.T, g *gpu.GPU, sl relocSlack, base *relocMem, c int) {
	t.Helper()
	now := relocMemNow(t, g)
	t.Logf("cycle %d: %v", c, now)
	relocLeakProfile(t, strconv.Itoa(c))
	if c <= 1 {
		*base = now
		if now.host.mapped == 0 {
			t.Fatalf("no [anon:%s] mapping with a model open: the kernel names no mapping, and the host's off-heap bytes are not measured", offheap.MappingName)
		}
		return
	}
	for _, e := range now.grew(*base, sl, c == relocLeakCycles-1) {
		t.Errorf("cycle %d, against cycle 1: %s", c, e)
	}
}

// relocLeakRound opens the model, cycles it and closes it.
func relocLeakRound(t *testing.T, g *gpu.GPU, path string, arm leakArm, devs []string, sl relocSlack, watch relocWatch) {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	watch("the model", goneOnce(m))
	a := devs[0]
	var opts []Option
	if arm.inst != nil {
		opts = arm.inst(m)
	}
	opts = append(opts, WithPlacement(Placement{Rest: &Place{On: a}, Head: &Place{On: a}}))
	var prompts [2][]int32
	for i := range prompts {
		for j := 0; j < 12+4*i; j++ {
			prompts[i] = append(prompts[i], int32((17+i*7+j*131)%m.Cfg.NVocab))
		}
	}
	const gen = 160
	maxSeq := max(len(prompts[0]), len(prompts[1])) + gen
	in, err := NewInstance(m, maxSeq, opts...)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	watch("the instance", goneOnce(in))
	if err := in.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	placed := in.placedOn(a)
	if len(placed) != in.hi-in.lo {
		t.Fatalf("%s took %d of %d blocks: %s", a, len(placed), in.hi-in.lo, g.Err())
	}
	pool := NewPool()
	if err := pool.Serve(in, 0); err != nil {
		t.Fatal(err)
	}
	bt := NewBatcher(m, pool, 2, maxSeq)
	defer bt.Close()

	var px *Instance
	var store *SharedStore
	var prefix []int32
	if arm.prefix {
		const page = 256
		prefix = make([]int32, 0, 2*page+8)
		for j := 0; j < 2*page; j++ {
			prefix = append(prefix, int32((300+j*7)%m.Cfg.NVocab))
		}
		store = NewSharedStore()
		if px, err = NewInstance(m, 4*page, opts...); err != nil {
			t.Fatal(err)
		}
		defer px.Close()
		if err := px.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		mustKey(t, px, "reloc-leak")
		if err := px.ShareKV(store); err != nil {
			t.Fatal(err)
		}
	}

	var base relocMem
	for c := 0; c < relocLeakCycles; c++ {
		st0, c0, t0 := g.Stats(), g.Counters().Compiles(), time.Now()
		relocLeakCycle(t, g, m, in, bt, prompts, devs, c)
		took := time.Since(t0)
		if px != nil {
			relocLeakPrefix(t, px, prefix, devs, c, arm.restores)
		}
		if got := in.placedOn(a); len(got) != in.hi-in.lo || in.headOn() != a {
			t.Fatalf("cycle %d ends with %d of %d blocks and the projection on %q, not every one on %s: the cycles are not one state",
				c, len(got), in.hi-in.lo, in.headOn(), a)
		}
		if arm.selected != nil && c == 0 {
			if why := arm.selected(g.Stats(), in); why != "" {
				t.Fatalf("the %s arm ran with %s: it covers nothing of its own", arm.name, why)
			}
		}
		relocLeakCheck(t, g, sl, &base, c)
		relocCodeCheck(t, g, st0, c0, c, len(devs), took)
	}
}

// relocCodeCheck holds cycle c to the code its devices kept: from the second
// cycle on, every block moved back to a device that held it, and every part
// formed again, runs a form kept compiled there, and nothing compiles. With
// two cards the blocks leave each card and come back, so kept forms must
// have served them.
//
// VIOLATION SIGNATURE: JITLLM_TEST_FREE_IDLE_CODE=1 (gpu.WithIdleCodeFreed)
// fails it ("cycle 2 compiled 51 kernels again") beside the driver's
// mappings growing.
func relocCodeCheck(t *testing.T, g *gpu.GPU, st0 gpu.Stats, c0 int64, c, cards int, took time.Duration) {
	t.Helper()
	st := g.Stats()
	n, kept := g.Counters().Compiles()-c0, st.KernelsKept-st0.KernelsKept
	t.Logf("cycle %d took %v, %v of it forming: %d kernels compiled, %d served from kept forms (%d forms)",
		c, took.Round(time.Millisecond), (st.FormTook - st0.FormTook).Round(time.Millisecond), n, kept, st.FormsKept-st0.FormsKept)
	if c < 2 {
		return
	}
	if n > 0 {
		t.Errorf("cycle %d compiled %d kernels again: a device that held a block's code before compiled it again (last asked: %s)", c, n, st.AskedLast)
	}
	if cards == 2 && kept == 0 {
		t.Errorf("cycle %d served no part from a kept form: the blocks that came back to a card did not run its kept code", c)
	}
}

// missingIf is why when bad, else "".
func missingIf(bad bool, why string) string {
	if bad {
		return why
	}
	return ""
}

// headOn is the device the output projection is on, "" for the CPU.
func (s *Instance) headOn() string {
	nd, ok := s.named()
	if !ok {
		return ""
	}
	at, _ := nd.HeadDeviceName()
	return at
}

// relocLeakCycle runs two sequences through every move.
func relocLeakCycle(t *testing.T, g *gpu.GPU, m *model.Model, in *Instance, bt *Batcher, prompts [2][]int32, devs []string, c int) {
	t.Helper()
	a := devs[0]
	stop := false
	seqs := [2]*Seq{}
	for i := range seqs {
		seqs[i] = &Seq{Prompt: prompts[i], MaxTokens: 1 << 20, Stop: func(int32) bool { return stop }}
		bt.Submit(seqs[i])
	}
	step := func(what string, n int) {
		t.Helper()
		for k := 0; k < n; k++ {
			if _, err := bt.Step(); err != nil {
				t.Fatalf("cycle %d, after %s: %v", c, what, err)
			}
		}
		for i, s := range seqs {
			if s.Err != nil {
				t.Fatalf("cycle %d, after %s: sequence %d: %v", c, what, i, s.Err)
			}
			if s.Done && !stop {
				t.Fatalf("cycle %d, after %s: sequence %d ended at %d tokens before the moves did", c, what, i, len(s.Out))
			}
		}
	}
	settle := func() {
		t.Helper()
		for i, s := range seqs {
			if s.sess == nil || s.Done {
				continue
			}
			if err := in.Settle(s.sess); err != nil {
				t.Fatalf("cycle %d: settling sequence %d: %v", c, i, err)
			}
		}
	}
	place := func(what string, f func(in *Instance) error) {
		t.Helper()
		var err error
		if perr := in.Place(func(in *Instance) { err = f(in) }); perr != nil {
			err = perr
		}
		if err != nil {
			t.Fatalf("cycle %d: %s: %v", c, what, err)
		}
		settle()
		step(what, 2)
	}
	move := func(lo, hi int, to string) func(in *Instance) error {
		return func(in *Instance) error {
			_, err := in.MoveBlocks(lo, hi, to)
			return err
		}
	}
	head := func(to string) func(in *Instance) error {
		return func(in *Instance) error {
			_, err := in.MoveHead(to)
			return err
		}
	}
	prepared := func(lo, hi int, to string) func(in *Instance) error {
		return func(in *Instance) error {
			pm, err := in.PrepareMove(lo, hi, to)
			if err != nil {
				return err
			}
			_, err = pm.Commit()
			return err
		}
	}
	lo, hi := in.lo, in.hi
	ulo, uhi := relocUpper(in, false)

	step("admission", 3)
	place("every block to the CPU", move(lo, hi, nn.CPU))
	place("every block back", move(lo, hi, a))
	place("the projection to the CPU", head(nn.CPU))
	place("the projection back", head(a))
	place("the upper half to the CPU, prepared", prepared(ulo, uhi, nn.CPU))
	place("the upper half back, prepared", prepared(ulo, uhi, a))
	place("a move to the CPU prepared and cancelled", func(in *Instance) error {
		pm, err := in.PrepareMove(lo, hi, nn.CPU)
		if err != nil {
			return err
		}
		pm.Cancel()
		return nil
	})

	// A session parked while its blocks go away and come back.
	p := seqs[0].sess
	var perr error
	in.As(p, func(st *Instance) { _, perr = st.Park() })
	if perr != nil {
		t.Fatalf("cycle %d: park: %v", c, perr)
	}
	if err := in.Place(func(in *Instance) {
		if _, perr = in.MoveBlocks(lo, hi, nn.CPU); perr == nil {
			_, perr = in.MoveBlocks(lo, hi, a)
		}
	}); err != nil || perr != nil {
		t.Fatalf("cycle %d: moving a parked session's blocks: %v %v", c, err, perr)
	}
	in.As(p, func(st *Instance) { _, perr = st.Resume() })
	if perr != nil {
		t.Fatalf("cycle %d: resume: %v", c, perr)
	}
	settle()
	step("a park and resume", 2)

	n := hi - lo
	place("the seam shrunk", func(in *Instance) error { in.SetGPULayers(n / 2); return nil })
	place("the seam grown", func(in *Instance) error {
		if got := in.SetGPULayers(n); got != n {
			return fmt.Errorf("the seam grew back to %d of %d blocks", got, n)
		}
		return nil
	})

	// The card's budget squeezed below its blocks, then given back: blocks
	// demoted to the CPU, and offered again. Half of what the card holds less
	// the rows' walks (Stats.OptionalBytes), which a squeezed card gives back
	// before it moves a block: with them counted the half is theirs alone.
	limit := g.Budgets()[0].Limit
	ds := g.DevStats()[0]
	outs, reoffers := ds.PageOuts, in.Reoffers()
	if _, err := g.SetBudget((ds.BudgetUsed - ds.OptionalBytes) / 2); err != nil {
		t.Fatalf("cycle %d: squeezing the budget: %v", c, err)
	}
	step("the budget squeezed", 3)
	demoted := n - len(in.placedOn(a))
	if paged := g.DevStats()[0].PageOuts - outs; demoted == 0 && paged == 0 {
		t.Fatalf("cycle %d: the budget squeezed to half of %d bytes less %d of walks demoted no block and paged none out: the squeeze moved nothing",
			c, ds.BudgetUsed, ds.OptionalBytes)
	} else {
		t.Logf("cycle %d: the squeeze to half of %d bytes less %d of walks demoted %d block(s) and paged %d out",
			c, ds.BudgetUsed, ds.OptionalBytes, demoted, paged)
	}
	if _, err := g.SetBudget(limit); err != nil {
		t.Fatalf("cycle %d: giving the budget back: %v", c, err)
	}
	step("the budget given back", 3)
	t.Logf("cycle %d: %d block(s) offered again", c, in.Reoffers()-reoffers)
	if got := in.placedOn(a); len(got) != n {
		place("the blocks the squeeze demoted, back", func(in *Instance) error {
			if got := in.SetGPULayers(n); got != n {
				return fmt.Errorf("%d of %d blocks back on %s", got, n, a)
			}
			return nil
		})
	}
	if in.headOn() != a {
		place("the projection the squeeze demoted, back", head(a))
	}

	if len(devs) == 2 {
		b := devs[1]
		place("every block to the other card", move(lo, hi, b))
		place("the projection to the other card", head(b))
		place("the projection back to the first", head(a))
		place("every block back to the first card", move(lo, hi, a))
		slo, shi := relocUpper(in, true)
		place("the upper half split onto the other card", move(slo, shi, b))
		place("the split half back", move(slo, shi, a))
		place("every block to the other card, prepared", prepared(lo, hi, b))
		place("every block back, prepared", prepared(lo, hi, a))
		place("a move to the other card prepared and cancelled", func(in *Instance) error {
			pm, err := in.PrepareMove(lo, hi, b)
			if err != nil {
				return err
			}
			pm.Cancel()
			return nil
		})
		relocLeakSecond(t, g, m, in, prompts[1], a, b, c)
		step("a second instance closed", 2)
	}
	stop = true
	for k := 0; !(seqs[0].Done && seqs[1].Done); k++ {
		if k > 64 {
			t.Fatalf("cycle %d: the sequences did not stop", c)
		}
		step("stopping", 1)
	}
}

// relocUpper is the upper half of the blocks, widened to the KV-sharing
// groups it reaches unless split, when it is the half as placed.
func relocUpper(in *Instance, split bool) (int, int) {
	lo, hi := in.lo+(in.hi-in.lo)/2, in.hi
	if split {
		return lo, hi
	}
	wlo, whi := lo, hi
	for li := lo; li < hi; li++ {
		glo, ghi := in.kvSpan(li)
		wlo, whi = min(wlo, glo), max(whi, ghi)
	}
	return wlo, whi
}

// relocLeakSecond is a second instance of the model, its upper half on the
// other card beside the first instance's copy, run and closed.
func relocLeakSecond(t *testing.T, g *gpu.GPU, m *model.Model, in *Instance, prompt []int32, a, b string, c int) {
	t.Helper()
	y, err := NewInstance(m, in.maxSeq, WithPlacement(Placement{Rest: &Place{On: a}, Head: &Place{On: a}}))
	if err != nil {
		t.Fatal(err)
	}
	defer y.Close()
	if err := y.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	ulo, uhi := relocUpper(y, false)
	lg, err := y.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	for k := 0; k < 4; k++ {
		if k == 1 {
			if _, err := y.MoveBlocks(ulo, uhi, b); err != nil {
				t.Fatalf("cycle %d: the second instance's upper half to %s: %v", c, b, err)
			}
		}
		if lg, err = y.Forward(Greedy(lg)); err != nil {
			t.Fatal(err)
		}
	}
}

// relocLeakPrefix runs a cached prompt on px whose prefix its cache names,
// its blocks to the CPU, to the other card and back, the seam to nothing and
// back, each between tokens.
func relocLeakPrefix(t *testing.T, px *Instance, prefix []int32, devs []string, c int, restores bool) {
	t.Helper()
	a := devs[0]
	px.Reset()
	prompt := append(append([]int32(nil), prefix...), 11, 23, 41)
	lg, err := px.PrefillCached(prompt)
	if err != nil {
		t.Fatalf("cycle %d: the cached prompt: %v", c, err)
	}
	t.Logf("cycle %d: the cached prompt restored %d positions", c, px.KVRestored())
	if restores && c > 0 && px.KVRestored() == 0 {
		t.Fatalf("cycle %d: the cached prompt restored nothing: the prefix's pages are not followed", c)
	}
	n := px.hi - px.lo
	next := func(what string, f func(in *Instance) error) {
		t.Helper()
		var err error
		if perr := px.Place(func(in *Instance) { err = f(in) }); perr != nil {
			err = perr
		}
		if err != nil {
			t.Fatalf("cycle %d: the cached prompt's %s: %v", c, what, err)
		}
		if lg, err = px.Forward(Greedy(lg)); err != nil {
			t.Fatalf("cycle %d: after the cached prompt's %s: %v", c, what, err)
		}
	}
	to := func(dev string) func(in *Instance) error {
		return func(in *Instance) error {
			_, err := in.MoveBlocks(in.lo, in.hi, dev)
			return err
		}
	}
	next("blocks to the CPU", to(nn.CPU))
	next("blocks back", to(a))
	if len(devs) == 2 {
		next("blocks to the other card", to(devs[1]))
		next("blocks back to the first card", to(a))
	}
	next("seam to nothing", func(in *Instance) error { in.SetGPULayers(0); return nil })
	next("seam back", func(in *Instance) error {
		if got := in.SetGPULayers(n); got != n {
			return fmt.Errorf("the seam grew back to %d of %d blocks", got, n)
		}
		return nil
	})
	px.Reset()
}

// relocLeakPictureInput moves the blocks a picture's rows cross between the card and the CPU,
// and between the cards, a picture encoded after each move.
func relocLeakPictureInput(t *testing.T, cards int) {
	const name = "synth-qwen2vl"
	relocLeakRounds(t, cards, nil, func(g *gpu.GPU, devs []string, sl relocSlack, watch relocWatch) {
		m, gold, opts := openQVLPictures(t, name)
		defer m.Close()
		watch("the model", goneOnce(m))
		img := rgbPicture(gold.Image.RGB, gold.Image.W, gold.Image.H)
		s, err := NewInstance(m, 64, opts...)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		s.SetDeviceFallback(false)
		if err := readyOf(s, jlm.FrontInputPixels); err != nil {
			t.Fatal(err)
		}
		rt := inputOf(s, jlm.FrontInputPixels)
		nb := len(pixelGraphs(m).Blocks)
		if err := placeRangeOn(s, jlm.FrontInputPixels, g, devName(devs[0]), nb); err != nil {
			t.Fatal(err)
		}
		if n := rangeOn(s, rt); n != nb {
			t.Fatalf("%d of the picture input's %d blocks placed: %s", n, nb, g.Err())
		}
		at, _ := s.DeviceOf(rt.frame.lo)
		encode := func(c int, where string) {
			t.Helper()
			if _, err := testEncodePicture(s, img); err != nil {
				t.Fatalf("cycle %d, %s: %v", c, where, err)
			}
		}
		move := func(c int, to, where string) {
			t.Helper()
			if _, err := s.MoveBlocks(rt.frame.lo, rt.frame.hi, to); err != nil {
				t.Fatalf("cycle %d, %s: %v", c, where, err)
			}
			encode(c, where)
		}
		var base relocMem
		for c := 0; c < relocLeakCycles; c++ {
			encode(c, "placed")
			move(c, nn.CPU, "the picture input to the CPU")
			move(c, at, "the picture input back")
			if len(devs) == 2 {
				other := devs[1]
				if other == at {
					other = devs[0]
				}
				move(c, other, "the picture input to the other card")
				move(c, at, "the picture input back to the first card")
			}
			if n := rangeOn(s, rt); n != nb {
				t.Fatalf("cycle %d ends with %d of the picture input's %d blocks on the card", c, n, nb)
			}
			relocLeakCheck(t, g, sl, &base, c)
		}
	})
}
