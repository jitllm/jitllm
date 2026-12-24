package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine/device/gpu"
)

// agree holds an offline target's kernels to a real device's of its
// architecture: the same kernels compiled as often, to the same registers,
// stack, shared memory and occupancy. A row that differs is printed, and any
// is a failure: the offline device stood for a device it is not.
func agree(args []string) error {
	fs := flag.NewFlagSet("agree", flag.ExitOnError)
	fs.Parse(args)
	if fs.NArg() != 2 {
		return fmt.Errorf("agree OFFLINE_DIR DEVICE_DIR")
	}
	a, err := resources(fs.Arg(0))
	if err != nil {
		return err
	}
	b, err := resources(fs.Arg(1))
	if err != nil {
		return err
	}
	names := map[string]bool{}
	for n := range a {
		names[n] = true
	}
	for n := range b {
		names[n] = true
	}
	list := make([]string, 0, len(names))
	for n := range names {
		list = append(list, n)
	}
	slices.Sort(list)
	bad := 0
	for _, n := range list {
		x, inA := a[n]
		y, inB := b[n]
		switch {
		case !inA:
			fmt.Printf("only on the device:  %s (%d compiles)\n", n, y.Compiles)
		case !inB:
			fmt.Printf("only offline:        %s (%d compiles)\n", n, x.Compiles)
		case x.Compiles != y.Compiles || x.Group != y.Group || x.Regs != y.Regs || x.SpillBytes != y.SpillBytes ||
			x.SharedBytes != y.SharedBytes || x.Resident != y.Resident || x.MaxGroup != y.MaxGroup || x.Ran != y.Ran:
			fmt.Printf("differs:             %s\n  offline %+v\n  device  %+v\n", n, x, y)
		default:
			continue
		}
		bad++
	}
	fmt.Printf("%d kernels, %d agree, %d differ\n", len(list), len(list)-bad, bad)
	if bad > 0 {
		return fmt.Errorf("the offline target and the device compiled differently")
	}
	return nil
}

func resources(dir string) (map[string]backend.KernelResources, error) {
	b, err := os.ReadFile(filepath.Join(dir, "resources.json"))
	if err != nil {
		return nil, err
	}
	var ds []gpu.DeviceKernels
	if err := json.Unmarshal(b, &ds); err != nil {
		return nil, err
	}
	if len(ds) != 1 || !ds[0].Known {
		return nil, fmt.Errorf("%s: %d devices, the first reporting %v: agree reads one device's kernels", dir, len(ds), len(ds) > 0 && ds[0].Known)
	}
	out := map[string]backend.KernelResources{}
	for _, k := range ds[0].Kernels {
		out[k.Name] = k
	}
	return out, nil
}
