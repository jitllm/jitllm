package main

import (
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/model"
)

// Index is a golden directory's record: the target the kernels were formed
// for, and each kernel's file and what the run launched of it.
type Index struct {
	Model   string   `json:"model"`
	API     string   `json:"api"`
	Arch    string   `json:"arch"`
	Units   int      `json:"units"`
	Prompt  int      `json:"prompt"`
	Tokens  int      `json:"tokens"`
	Kernels []Kernel `json:"kernels"`
}

// Kernel is one distinct kernel: its code's file, named by the kernel and
// its code, how often the engine compiled that code, and what the run
// launched of it while the device was placed, in the prompt, and in the
// tokens after it.
type Kernel struct {
	File     string `json:"file"`
	Name     string `json:"name"`
	Group    int    `json:"group"`
	Regs     int    `json:"regs,omitempty"`
	Shared   int    `json:"shared,omitempty"`
	Resident int    `json:"resident,omitempty"`
	Compiles int    `json:"compiles"`
	Placing  int    `json:"placing"`
	Prompt   int    `json:"prompt"`
	Decode   int    `json:"decode"`
	Groups   int    `json:"groups"`
}

func gen(args []string) error {
	fs := flag.NewFlagSet("gen", flag.ExitOnError)
	target := fs.String("target", "", "api:architecture, as backend/archs.json describes it (ptx:sm_120)")
	units := fs.Int("units", 0, "the part's units (multiprocessors)")
	l2 := fs.Int("l2", 0, "the part's L2, MiB (0: unstated, as a driver that will not say)")
	mem := fs.Float64("memory", 80, "the part's memory, GiB")
	ctx := fs.Int("ctx", 4096, "the instance's context")
	prompt := fs.Int("prompt", 64, "prompt tokens to run")
	tokens := fs.Int("tokens", 4, "decode tokens to run after it")
	out := fs.String("out", "", "golden directory to write")
	tool := fs.String("ptxas", "", "ptxas for the kernels' occupancy (default: from PATH or the toolkit)")
	device := fs.String("device", "", "run on this real device instead (cuda:0), writing only resources.json: the control the offline target is checked against (agree)")
	fs.Parse(args)
	if fs.NArg() != 1 || *out == "" {
		return fmt.Errorf("gen -target api:arch -units N -out DIR model.jlm, or gen -device SPEC -out DIR model.jlm (described: %v)", backend.Archs())
	}
	var tier *gpu.GPU
	var dev *backend.Offline
	api, arch, _ := strings.Cut(*target, ":")
	if *device != "" {
		g, err := gpu.OpenWith(gpu.WithDevices(*device), gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil {
			return err
		}
		tier = g
	} else {
		t := backend.Target{API: api, Arch: arch, Units: *units, L2: *l2 << 20, Memory: uint64(*mem * (1 << 30))}
		if api == "ptx" {
			p, err := toolkit("ptxas", *tool)
			if err != nil {
				return err
			}
			t.Usage = func(src, entry string) (backend.Usage, error) { return ptxasUsage(p, arch, src, entry) }
		}
		d, err := backend.OpenOffline(t, backend.Opts{})
		if err != nil {
			return err
		}
		g, err := gpu.New([]gpu.Slot{{Dev: d, Bytes: t.Memory, Name: "offline"}}, gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil {
			return err
		}
		tier, dev = g, d
	}
	defer tier.Close()
	m, err := model.Open(fs.Arg(0))
	if err != nil {
		return err
	}
	defer m.Close()
	in, err := engine.NewInstance(m, *ctx)
	if err != nil {
		return err
	}
	defer in.Close()
	if err := in.SetDevice(tier); err != nil {
		return err
	}
	if in.GPULayers() != m.Cfg.NLayer || !in.HeadOnDevice() {
		return fmt.Errorf("%s took %d of %d blocks, head %v: a golden is every block on the target",
			tier.Name(), in.GPULayers(), m.Cfg.NLayer, in.HeadOnDevice())
	}
	placing := launches(dev)
	ids := make([]int32, *prompt)
	for i := range ids {
		ids[i] = int32(1 + i%100)
	}
	if _, err := in.Prefill(ids); err != nil {
		return fmt.Errorf("prompt: %w", err)
	}
	prefilled := launches(dev)
	tok := ids[len(ids)-1]
	for range *tokens {
		if tok, err = in.ForwardGreedy(tok); err != nil {
			return fmt.Errorf("token: %w", err)
		}
	}
	decoded := launches(dev)
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	if err := writeJSON(filepath.Join(*out, "resources.json"), tier.KernelResources()); err != nil {
		return err
	}
	if dev == nil {
		fmt.Printf("resources of %s in %s\n", tier.Name(), *out)
		return nil
	}
	idx := Index{Model: filepath.Base(fs.Arg(0)), API: api, Arch: arch, Units: *units, Prompt: *prompt, Tokens: *tokens}
	byFile := map[string]*Kernel{}
	for _, c := range dev.Codes() {
		h := sha256.Sum256([]byte(c.Source))
		file := fmt.Sprintf("%s-%x.%s", c.Name, h[:6], api)
		k, ok := byFile[file]
		if !ok {
			k = &Kernel{File: file, Name: c.Name, Group: c.Group, Regs: c.Regs, Shared: c.Shared, Resident: c.Resident}
			byFile[file] = k
			if err := os.WriteFile(filepath.Join(*out, file), []byte(c.Source), 0o644); err != nil {
				return err
			}
		}
		k.Compiles++
		k.Placing += placing[c]
		k.Prompt += prefilled[c] - placing[c]
		k.Decode += decoded[c] - prefilled[c]
		k.Groups = max(k.Groups, c.Groups)
	}
	for _, f := range slices.Sorted(maps.Keys(byFile)) {
		idx.Kernels = append(idx.Kernels, *byFile[f])
	}
	fileOf := map[*backend.OfflineCode]string{}
	for _, c := range dev.Codes() {
		h := sha256.Sum256([]byte(c.Source))
		fileOf[c] = fmt.Sprintf("%s-%x.%s", c.Name, h[:6], api)
	}
	var forms []Form
	for _, fk := range tier.FormKernels() {
		f := Form{Asks: fk.Asks}
		for _, k := range fk.Kernels {
			c := dev.CodeOf(k)
			if c == nil {
				continue
			}
			f.Kernels = append(f.Kernels, fileOf[c])
			f.Launches += decoded[c]
		}
		forms = append(forms, f)
	}
	slices.SortFunc(forms, func(a, b Form) int { return strings.Compare(strings.Join(a.Asks, ";"), strings.Join(b.Asks, ";")) })
	if err := writeJSON(filepath.Join(*out, "forms.json"), forms); err != nil {
		return err
	}
	fmt.Printf("%d kernels for %s:%s (%d units) in %s\n", len(idx.Kernels), api, arch, *units, *out)
	return writeJSON(filepath.Join(*out, "index.json"), idx)
}

// Form is one form the device held after the run: the asks it served, its
// kernels' files, and how many launches its kernels made in all (a kernel
// shared by several forms counts in each).
type Form struct {
	Asks     []string `json:"asks"`
	Kernels  []string `json:"kernels"`
	Launches int      `json:"launches"`
}

func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}

// launches is each code's launches so far.
func launches(d *backend.Offline) map[*backend.OfflineCode]int {
	out := map[*backend.OfflineCode]int{}
	if d == nil {
		return out
	}
	for _, c := range d.Codes() {
		out[c] = c.Launches
	}
	return out
}
