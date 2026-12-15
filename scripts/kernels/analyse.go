package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"text/tabwriter"

	"github.com/jitllm/jitllm/backend"
)

// Row is one kernel read: its reading, and where it came from.
type Row struct {
	Reading
	From   string `json:"from"`
	Ours   bool   `json:"ours"`
	Group  int    `json:"group,omitempty"`
	Decode int    `json:"decode,omitempty"`
	Prompt int    `json:"prompt,omitempty"`
}

func loadIndex(dir string) (Index, error) {
	var idx Index
	b, err := os.ReadFile(filepath.Join(dir, "index.json"))
	if err != nil {
		return idx, err
	}
	return idx, json.Unmarshal(b, &idx)
}

// ours is every golden kernel in dir whose name matches re, read.
func ours(t *Tools, dir string, re *regexp.Regexp) ([]Row, error) {
	idx, err := loadIndex(dir)
	if err != nil {
		return nil, err
	}
	if idx.API != "ptx" {
		return nil, fmt.Errorf("%s: %s kernels are not read yet", dir, idx.API)
	}
	if t.Arch == "" {
		t.Arch = idx.Arch
	}
	var ks []Kernel
	var files []string
	for _, k := range idx.Kernels {
		if re == nil || re.MatchString(k.Name) || re.MatchString(k.File) {
			ks = append(ks, k)
			files = append(files, filepath.Join(dir, k.File))
		}
	}
	rs, err := t.readAll(files, nil)
	if err != nil {
		return nil, err
	}
	var out []Row
	for i, k := range ks {
		for _, r := range rs[i] {
			out = append(out, Row{Reading: r, From: k.File, Ours: true, Group: k.Group, Decode: k.Decode, Prompt: k.Prompt})
		}
	}
	return out, nil
}

func analyse(args []string) error {
	fs := flag.NewFlagSet("analyse", flag.ExitOnError)
	match := fs.String("match", "", "only kernels whose name or file matches this")
	by := fs.String("sort", "decode", "order: decode (launches a token), instrs, regs, name")
	fs.Parse(args)
	if fs.NArg() != 1 {
		return fmt.Errorf("analyse [-match RE] DIR")
	}
	re, err := optRegexp(*match)
	if err != nil {
		return err
	}
	idx, err := loadIndex(fs.Arg(0))
	if err != nil {
		return err
	}
	t, err := newTools(idx.Arch, "")
	if err != nil {
		return err
	}
	rows, err := ours(t, fs.Arg(0), re)
	if err != nil {
		return err
	}
	order(rows, *by)
	b, err := json.MarshalIndent(rows, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(fs.Arg(0), "analysis.json"), append(b, '\n'), 0o644); err != nil {
		return err
	}
	fmt.Printf("%s on %s:%s, %d units; %d-token prompt, %d tokens\n", idx.Model, idx.API, idx.Arch, idx.Units, idx.Prompt, idx.Tokens)
	return table(os.Stdout, idx.API, t.Arch, rows)
}

func optRegexp(s string) (*regexp.Regexp, error) {
	if s == "" {
		return nil, nil
	}
	return regexp.Compile(s)
}

func order(rows []Row, by string) {
	sort.SliceStable(rows, func(i, j int) bool {
		a, b := rows[i], rows[j]
		switch by {
		case "instrs":
			return a.Instrs > b.Instrs
		case "regs":
			return a.Regs > b.Regs
		case "name":
			return a.Name < b.Name
		}
		return a.Decode > b.Decode
	})
}

// table is rows as the reading each column states, with the occupancy the
// architecture's units give a workgroup of the row's width.
func table(w io.Writer, api, arch string, rows []Row) error {
	a, err := backend.ArchOf(api, arch)
	if err != nil {
		return err
	}
	tw := tabwriter.NewWriter(w, 0, 0, 1, ' ', tabwriter.AlignRight)
	fmt.Fprint(tw, "kernel\tfrom\tdecode\tgroup\tregs\tlocal\tshared\toccup\tinstrs\t")
	for _, c := range classes() {
		fmt.Fprintf(tw, "%s\t", c)
	}
	fmt.Fprintln(tw)
	for _, r := range rows {
		occ := "-"
		if r.Group > 0 {
			f := a.Fit(r.Regs, r.Shared, r.Group)
			occ = fmt.Sprintf("%.0f%%", 100*float64(f.Resident*r.Group)/float64(a.UnitThreads))
		}
		dec := "-"
		if r.Ours {
			dec = fmt.Sprint(r.Decode)
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%d\t%d\t%d\t%d\t%s\t%d\t", trim(r.Name, 40), trim(r.From, 24), dec, r.Group, r.Regs, r.Local, r.Shared, occ, r.Instrs)
		cl := r.classes()
		for _, c := range classes() {
			fmt.Fprintf(tw, "%d\t", cl[c])
		}
		fmt.Fprintln(tw)
	}
	return tw.Flush()
}

func trim(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n-1] + "~"
}
