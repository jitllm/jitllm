package main

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"runtime"
	"slices"
	"strings"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/capabilities"
	"github.com/jitllm/jitllm/sched"
)

// `jitllm doctor [-json] [model.jlm]` says whether this machine and this build
// can run, and for a container whether this build reads it; for each thing
// missing it names the next action. It inspects only: it opens no model
// (jlm.Open reads the header and tables, no page), downloads nothing and runs
// no kernel. Logs go to stderr; stdout is the report.
//
// The exit code is the answer, so a script needs no parsing to branch:
const (
	doctorOK      = 0 // everything a run needs is here
	doctorError   = 1 // the inspection itself failed: bad arguments, an unreadable file
	doctorMissing = 2 // inspected, and something is missing; Problems names it and the next action
)

// doctorReport is what -json prints.
type doctorReport struct {
	// Status is "ok", "missing" or "error", matching the exit code.
	Status    string                 `json:"status"`
	Build     capabilities.BuildInfo `json:"build"`
	Host      doctorHost             `json:"host"`
	Memory    doctorMemory           `json:"memory"`
	Devices   []doctorDevice         `json:"devices"`
	Backends  []doctorBackend        `json:"backends"`
	Container *doctorContainer       `json:"container,omitempty"`
	Problems  []doctorProblem        `json:"problems"`
	// Notes are facts that need no action: no GPU is a CPU machine, not a
	// fault.
	Notes []string `json:"notes"`
	// Error is set with Status "error".
	Error *doctorProblem `json:"error,omitempty"`
}

type doctorHost struct {
	OS   string `json:"os"`
	Arch string `json:"arch"`
	CPU  string `json:"cpu"`
	// Form is how the composer forms this CPU's kernels (engine.CPUForm).
	Form string `json:"cpu_form"`
	// JIT is whether this build has a code generator for this host at all.
	JIT bool `json:"jit"`
}

type doctorMemory struct {
	// Total is the machine's RAM, 0 when unknown.
	Total uint64 `json:"total_bytes"`
	// Budget is what the engine sizes its page frames from: the smallest of
	// available memory, a cgroup limit and the bound NUMA nodes, less
	// headroom. 0 when unknown.
	Budget uint64 `json:"budget_bytes"`
	// KeepFree is the host memory -keep-free leaves free; Budget is
	// planned with it. KeepFreeAsked is the share asked ("10%"), where it
	// was one: KeepFree is that share of the total the engine reads.
	KeepFree      uint64 `json:"keep_free_bytes,omitempty"`
	KeepFreeAsked string `json:"keep_free_asked,omitempty"`
}

type doctorDevice struct {
	Backend string `json:"backend"`
	Name    string `json:"name"`
	// FreeBytes and TotalBytes are 0 when the device cannot say.
	FreeBytes  uint64 `json:"free_bytes"`
	TotalBytes uint64 `json:"total_bytes"`
	Unified    bool   `json:"unified_memory,omitempty"`
	// KeepFreeBytes is the memory -keep-free leaves free on it, and
	// BudgetBytes and BudgetWhy the budget the tier would open it with
	// and why; set where -keep-free names a floor for it. KeepFreeAsked
	// is the share of TotalBytes asked ("10%"), where it was one.
	KeepFreeBytes uint64 `json:"keep_free_bytes,omitempty"`
	KeepFreeAsked string `json:"keep_free_asked,omitempty"`
	BudgetBytes   uint64 `json:"budget_bytes,omitempty"`
	BudgetWhy     string `json:"budget_why,omitempty"`
}

type doctorBackend struct {
	Name   string `json:"name"`
	Usable bool   `json:"usable"`
	// Why is the reason when it is not usable.
	Why string `json:"why,omitempty"`
}

type doctorContainer struct {
	Path string `json:"path"`
	// Version is the file's container version, 0 when it is not a container.
	Version uint32 `json:"version"`
	// Reads is the version this build reads.
	Reads uint32 `json:"reads"`
	// Runs says whether this build opens it: the version matches and the
	// architecture is one it knows.
	Runs   bool `json:"runs"`
	Vision bool `json:"vision,omitempty"`
}

// doctorProblem is one missing requirement and what to do about it.
type doctorProblem struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	Next    string `json:"next"`
}

// doctorEnv is everything the doctor reads from the machine, so the tests
// can hand it a fake one.
type doctorEnv struct {
	version   string
	cpuName   string
	form      string
	jit       bool
	hostErr   error // cpu.Baseline
	totalRAM  uint64
	budget    uint64
	keepFree  uint64 // the host's -keep-free floor
	keepAsked string // the share it was asked as, "" for bytes
	devices   []doctorDevice
	hipAbsent string // backend.HIPMissing: why ROCm was not loaded, "" when it was
}

// realDoctorEnv probes this machine the way `jitllm hardware` does.
//
// keep is -keep-free's floors: the host budget and each device's are
// reported as they would be planned with them.
func realDoctorEnv(keep gpu.KeepFree) doctorEnv {
	env := doctorEnv{
		version: buildVersion(),
		cpuName: cpuBrand(),
		form:    engine.CPUForm(),
		jit:     composer.LowersCPU(uint64(cpu.Probe().ISA())),
		hostErr: cpu.New().Baseline(),
		budget:  gcPlan().BudgetLeaving(keep.Host()),
	}
	if h := keep.Host(); !h.Zero() {
		_, total := sched.HostFree()
		env.keepFree = h.Of(total)
		if h.Share() {
			env.keepAsked = h.String()
		}
	}
	if b, ok := totalRAM(); ok {
		env.totalRAM = b
	}
	hipCfg := backend.HIPConfig{Path: rocmDir()}
	env.hipAbsent = backend.HIPMissing(hipCfg)
	devs := backend.OpenWith(backend.Opts{HIP: hipCfg})
	for _, d := range devs {
		dd := doctorDevice{Backend: backendName(d.API()), Name: d.Name()}
		if free, total, err := d.Mem(); err == nil {
			dd.FreeBytes, dd.TotalBytes = free, total
		}
		if u, ok := d.(backend.Unified); ok {
			dd.Unified = u.UnifiedMemory()
		}
		if f := keep.For(gpu.DeviceRef(d)); !f.Zero() {
			dd.KeepFreeBytes = f.Of(dd.TotalBytes)
			if f.Share() {
				dd.KeepFreeAsked = f.String()
			}
			dd.BudgetBytes, dd.BudgetWhy = gpu.PlannedBudget(d, sched.Mem{}, f)
		}
		env.devices = append(env.devices, dd)
		d.Close()
	}
	return env
}

// askedText is ", 10% asked" for a share asked, "" for bytes.
func askedText(share string) string {
	if share == "" {
		return ""
	}
	return ", " + share + " asked"
}

// backendName is a device's backend as -devices spells it.
func backendName(api string) string {
	switch strings.ToLower(api) {
	case "ptx", "cuda":
		return "cuda"
	case "amdgcn", "hip":
		return "hip"
	case "spirv", "vulkan":
		return "vulkan"
	case "msl", "metal":
		return "metal"
	}
	return api
}

// diagnose builds the report. container is "" for none.
func diagnose(env doctorEnv, container string) (doctorReport, error) {
	r := doctorReport{
		Build:    capabilities.Identity(env.version),
		Host:     doctorHost{OS: runtime.GOOS, Arch: runtime.GOARCH, CPU: env.cpuName, Form: env.form, JIT: env.jit},
		Memory:   doctorMemory{Total: env.totalRAM, Budget: env.budget, KeepFree: env.keepFree, KeepFreeAsked: env.keepAsked},
		Devices:  env.devices,
		Problems: []doctorProblem{},
		Notes:    []string{},
	}
	if r.Devices == nil {
		r.Devices = []doctorDevice{}
	}
	if !env.jit {
		r.Problems = append(r.Problems, doctorProblem{Code: "no-code-generator",
			Message: fmt.Sprintf("this build has no code generator for %s/%s, and every op a token runs is generated code", runtime.GOOS, runtime.GOARCH),
			Next:    "run jitllm on linux, macOS or windows on amd64 or arm64"})
	} else if env.hostErr != nil {
		r.Problems = append(r.Problems, doctorProblem{Code: "cpu-below-baseline", Message: env.hostErr.Error(),
			Next: "run on a CPU with the extensions named (x86-64 needs SSE4.1 and SSSE3)"})
	}
	if env.keepFree > 0 && env.totalRAM > 0 && env.keepFree >= env.totalRAM {
		r.Problems = append(r.Problems, doctorProblem{Code: "keep-free-above-memory",
			Message: fmt.Sprintf("-keep-free leaves the host %s free and it has %s in all", gib(env.keepFree), gib(env.totalRAM)),
			Next:    "ask for a floor below the host's memory"})
	}
	for _, d := range env.devices {
		if d.KeepFreeAsked != "" && d.KeepFreeBytes == 0 {
			r.Problems = append(r.Problems, doctorProblem{Code: "keep-free-share-of-unknown",
				Message: fmt.Sprintf("-keep-free asks %s of %s, which reports no total memory", d.KeepFreeAsked, d.Name),
				Next:    "give that device's floor in bytes"})
		}
		if d.KeepFreeBytes > 0 && d.TotalBytes > 0 && d.KeepFreeBytes >= d.TotalBytes {
			r.Problems = append(r.Problems, doctorProblem{Code: "keep-free-above-memory",
				Message: fmt.Sprintf("-keep-free leaves %s %s free and it has %s in all", d.Name, gib(d.KeepFreeBytes), gib(d.TotalBytes)),
				Next:    "ask for a floor below the device's memory"})
		}
	}
	if env.budget == 0 {
		r.Notes = append(r.Notes, "the host memory budget is unknown on this platform; pass -maxmem to size the page frames")
	}

	have := map[string]bool{}
	for _, d := range env.devices {
		have[d.Backend] = true
	}
	for _, b := range []string{"cuda", "hip", "vulkan", "metal"} {
		db := doctorBackend{Name: b, Usable: have[b]}
		if !db.Usable {
			db.Why = "no device opened"
			if b == "hip" && env.hipAbsent != "" {
				db.Why = env.hipAbsent
			}
		}
		r.Backends = append(r.Backends, db)
	}
	if len(env.devices) == 0 {
		r.Notes = append(r.Notes, "no GPU backend opened a device: every block runs on the CPU, which is a supported configuration, not a fault")
	}

	if container != "" {
		c, problems, err := checkContainer(container)
		if err != nil {
			return r, err
		}
		r.Container = c
		r.Problems = append(r.Problems, problems...)
	}
	r.Status = "ok"
	if len(r.Problems) > 0 {
		r.Status = "missing"
	}
	return r, nil
}

// errNotInspectable marks a container path the doctor could not read at all,
// as distinct from one it read and found wanting.
const errNotInspectable inspectError = "doctor: cannot inspect"

type inspectError string

func (e inspectError) Error() string { return string(e) }

// checkContainer reads a container's version and, when this build reads that
// version, its architecture. A file that is absent or not a container is a
// problem with a next action; a file that cannot be read is an error.
func checkContainer(path string) (*doctorContainer, []doctorProblem, error) {
	c := &doctorContainer{Path: path, Reads: jlm.Version}
	if _, err := os.Stat(path); errors.Is(err, fs.ErrNotExist) {
		return c, []doctorProblem{{Code: "container-missing", Message: path + " does not exist",
			Next: "convert a model: jitllm convert <model.gguf|hf-dir|hf://owner/repo|NAME> " + path +
				" (`jitllm library` lists the names)"}}, nil
	} else if err != nil {
		return nil, nil, fmt.Errorf("%w %s: %v", errNotInspectable, path, err)
	}
	v, err := containerVersion(path)
	if err != nil {
		next := "convert the source model: jitllm convert <source> " + strings.TrimSuffix(path, ".gguf") + jlm.Ext
		return c, []doctorProblem{{Code: "not-a-container", Message: err.Error(), Next: next}}, nil
	}
	c.Version = v
	if v != jlm.Version {
		next := "re-run jitllm convert on the model this container was made from, with this build"
		if jlm.Upgradable(v) {
			next = "upgrade it in place: jitllm upgrade " + path
		}
		return c, []doctorProblem{{Code: "container-version",
			Message: fmt.Sprintf("%s is container version %d and this build reads %d", path, v, jlm.Version),
			Next:    next}}, nil
	}
	f, err := jlm.Open(path)
	if err != nil {
		return c, []doctorProblem{{Code: "container-unreadable", Message: err.Error(),
			Next: "re-run jitllm convert on the model this container was made from; the file is damaged or truncated"}}, nil
	}
	defer f.Close()
	c.Vision = f.H.NVisBlocks > 0
	c.Runs = true
	return c, nil, nil
}

// containerVersion reads the version from a container's first twelve bytes,
// which every version has kept: the magic, then the u32 version. It answers
// for a container of another version, which jlm.Open refuses.
func containerVersion(path string) (uint32, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	var b [12]byte
	if _, err := io.ReadFull(f, b[:]); err != nil {
		return 0, fmt.Errorf("%s is too short to be a container", path)
	}
	if string(b[:8]) != jlm.Magic {
		return 0, fmt.Errorf("%s is not a jlm container (magic %q)", path, b[:8])
	}
	return binary.LittleEndian.Uint32(b[8:]), nil
}

func doctorCmd(args []string) int {
	set := flag.NewFlagSet("doctor", flag.ContinueOnError)
	set.SetOutput(os.Stderr)
	asJSON := set.Bool("json", false, "print the report as JSON on stdout")
	keepFree := set.String("keep-free", "", "report the budgets as -keep-free's floors would plan them: one figure, or per device (cuda:0=2G,cpu=5%); a percent is of each device's total")
	if err := set.Parse(args); err != nil {
		// A parse failure leaves the flag unset; a -json among the arguments
		// still asks for a JSON error.
		return doctorFail(os.Stdout, slices.Contains(args, "-json") || slices.Contains(args, "--json"), "usage", err)
	}
	if set.NArg() > 1 {
		return doctorFail(os.Stdout, *asJSON, "usage", fmt.Errorf("jitllm doctor takes at most one container, got %d arguments", set.NArg()))
	}
	keep, err := gpu.ParseKeepFree(*keepFree)
	if err != nil {
		return doctorFail(os.Stdout, *asJSON, "usage", err)
	}
	r, err := diagnose(realDoctorEnv(keep), set.Arg(0))
	if err != nil {
		return doctorFail(os.Stdout, *asJSON, "inspect", err)
	}
	return doctorPrint(os.Stdout, *asJSON, r)
}

// doctorFail reports an error the doctor could not inspect past.
func doctorFail(w io.Writer, asJSON bool, code string, err error) int {
	if asJSON {
		writeDoctorJSON(w, doctorReport{Status: "error", Error: &doctorProblem{Code: code, Message: err.Error(),
			Next: "see `jitllm doctor -h`"}, Problems: []doctorProblem{}, Notes: []string{}, Devices: []doctorDevice{}})
	} else {
		fmt.Fprintln(os.Stderr, "jitllm doctor:", err)
	}
	return doctorError
}

func writeDoctorJSON(w io.Writer, r doctorReport) {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	enc.SetEscapeHTML(false)
	if err := enc.Encode(r); err != nil {
		fmt.Fprintln(os.Stderr, "jitllm doctor:", err)
	}
}

// doctorPrint writes the report and returns its exit code.
func doctorPrint(w io.Writer, asJSON bool, r doctorReport) int {
	code := doctorOK
	if r.Status == "missing" {
		code = doctorMissing
	}
	if asJSON {
		writeDoctorJSON(w, r)
		return code
	}
	rev := r.Build.Revision
	if r.Build.Modified {
		rev += "+dirty"
	}
	fmt.Fprintf(w, "build     %s (%s) %s\n", r.Build.Version, rev, r.Build.Go)
	fmt.Fprintf(w, "host      %s/%s  %s\n", r.Host.OS, r.Host.Arch, r.Host.CPU)
	fmt.Fprintf(w, "          composer %s; code generator %v\n", r.Host.Form, r.Host.JIT)
	fmt.Fprintf(w, "memory    %s total, budget %s\n", gib(r.Memory.Total), gib(r.Memory.Budget))
	if r.Memory.KeepFree > 0 {
		fmt.Fprintf(w, "          keeping %s of it free (-keep-free%s)\n", gib(r.Memory.KeepFree), askedText(r.Memory.KeepFreeAsked))
	}
	for _, d := range r.Devices {
		fmt.Fprintf(w, "device    %-6s %s  %s free of %s\n", d.Backend, d.Name, gib(d.FreeBytes), gib(d.TotalBytes))
		if d.KeepFreeBytes > 0 {
			fmt.Fprintf(w, "          keeping %s free%s: budget %s (%s)\n", gib(d.KeepFreeBytes), askedText(d.KeepFreeAsked), gib(d.BudgetBytes), d.BudgetWhy)
		}
	}
	for _, b := range r.Backends {
		if b.Usable {
			fmt.Fprintf(w, "backend   %-6s usable\n", b.Name)
		} else {
			fmt.Fprintf(w, "backend   %-6s not usable: %s\n", b.Name, b.Why)
		}
	}
	if c := r.Container; c != nil {
		fmt.Fprintf(w, "container %s: version %d (this build reads %d), runs %v\n", c.Path, c.Version, c.Reads, c.Runs)
	}
	for _, n := range r.Notes {
		fmt.Fprintf(w, "note      %s\n", n)
	}
	for _, p := range r.Problems {
		fmt.Fprintf(w, "MISSING   %s: %s\n          next: %s\n", p.Code, p.Message, p.Next)
	}
	fmt.Fprintf(w, "status    %s\n", r.Status)
	return code
}

func gib(b uint64) string {
	if b == 0 {
		return "unknown"
	}
	return fmt.Sprintf("%.1f GiB", float64(b)/(1<<30))
}
