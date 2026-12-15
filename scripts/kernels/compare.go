package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"text/tabwriter"
)

// compare reads golden kernels and kernels from elsewhere at one
// architecture, the same way, and puts them side by side; where one of each
// is chosen, their machine instructions are diffed opcode by opcode.
func compare(args []string) error {
	fs := flag.NewFlagSet("compare", flag.ExitOnError)
	arch := fs.String("arch", "", "architecture both sides compile for (default: the goldens')")
	oursRE := fs.String("ours", "", "golden kernels whose name or file matches this")
	theirsRE := fs.String("theirs", "", "other kernels whose name matches this")
	nvcc := fs.String("nvcc", "", "flags nvcc compiles a .cu with (-I, -D, -std ...)")
	launchGroup := fs.Int("group", 0, "the workgroup the other kernels launch at, for their occupancy")
	fs.Parse(args)
	if fs.NArg() < 2 {
		return fmt.Errorf("compare [-arch sm_XX] [-ours RE] [-theirs RE] [-nvcc FLAGS] [-group N] DIR FILE...")
	}
	dir := fs.Arg(0)
	idx, err := loadIndex(dir)
	if err != nil {
		return err
	}
	if *arch == "" {
		*arch = idx.Arch
	}
	t, err := newTools(*arch, *nvcc)
	if err != nil {
		return err
	}
	ore, err := optRegexp(*oursRE)
	if err != nil {
		return err
	}
	tre, err := optRegexp(*theirsRE)
	if err != nil {
		return err
	}
	mine, err := ours(t, dir, ore)
	if err != nil {
		return err
	}
	var keep func(string) bool
	if tre != nil {
		keep = tre.MatchString
	}
	read, err := t.readAll(fs.Args()[1:], keep)
	if err != nil {
		return err
	}
	var theirs []Row
	for i, rs := range read {
		for _, r := range rs {
			theirs = append(theirs, Row{Reading: r, From: filepath.Base(fs.Arg(1 + i)), Group: *launchGroup})
		}
	}
	t.demangle(theirs)
	if len(mine) == 0 || len(theirs) == 0 {
		return fmt.Errorf("%d golden and %d other kernels matched: compare needs one of each side at least", len(mine), len(theirs))
	}
	order(mine, "decode")
	fmt.Printf("ours (%s, %s):\n", idx.Model, *arch)
	if err := table(os.Stdout, "ptx", *arch, mine); err != nil {
		return err
	}
	fmt.Printf("\ntheirs (%s):\n", *arch)
	if err := table(os.Stdout, "ptx", *arch, theirs); err != nil {
		return err
	}
	if len(mine) == 1 && len(theirs) == 1 {
		fmt.Println()
		diff(mine[0].Reading, theirs[0].Reading)
	}
	return nil
}

// diff is a's and b's machine instructions, opcode by opcode, the largest
// difference first.
func diff(a, b Reading) {
	ops := map[string]bool{}
	for op := range a.Ops {
		ops[op] = true
	}
	for op := range b.Ops {
		ops[op] = true
	}
	list := make([]string, 0, len(ops))
	for op := range ops {
		list = append(list, op)
	}
	sort.Slice(list, func(i, j int) bool {
		di, dj := abs(a.Ops[list[i]]-b.Ops[list[i]]), abs(a.Ops[list[j]]-b.Ops[list[j]])
		if di != dj {
			return di > dj
		}
		return list[i] < list[j]
	})
	tw := tabwriter.NewWriter(os.Stdout, 0, 0, 1, ' ', tabwriter.AlignRight)
	fmt.Fprintf(tw, "opcode\tclass\tours\ttheirs\t\n")
	for _, op := range list {
		fmt.Fprintf(tw, "%s\t%s\t%d\t%d\t\n", op, class(op), a.Ops[op], b.Ops[op])
	}
	fmt.Fprintf(tw, "total\t\t%d\t%d\t\n", a.Instrs, b.Instrs)
	tw.Flush()
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}
