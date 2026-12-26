package main

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/jitllm/jitllm/backend"
)

// toolkit is the CUDA toolkit's tool name: given, else on PATH, else in the
// newest /usr/local/cuda*/bin.
func toolkit(name, given string) (string, error) {
	if given != "" {
		return given, nil
	}
	if p, err := exec.LookPath(name); err == nil {
		return p, nil
	}
	dirs, _ := filepath.Glob("/usr/local/cuda*/bin")
	slices.Sort(dirs)
	for i := len(dirs) - 1; i >= 0; i-- {
		if p := filepath.Join(dirs[i], name); exists(p) {
			return p, nil
		}
	}
	return "", fmt.Errorf("no %s on PATH or under /usr/local/cuda*/bin: the CUDA toolkit compiles what is read", name)
}

func exists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

// ptxasUsage is ptxas's registers, static shared memory and stack frame for
// entry in src at arch.
func ptxasUsage(ptxas, arch, src, entry string) (backend.Usage, error) {
	var u backend.Usage
	dir, err := os.MkdirTemp("", "kernels-")
	if err != nil {
		return u, err
	}
	defer os.RemoveAll(dir)
	in := filepath.Join(dir, "k.ptx")
	if err := os.WriteFile(in, []byte(src), 0o644); err != nil {
		return u, err
	}
	out, err := exec.Command(ptxas, "-v", "--gpu-name", arch, "-o", filepath.Join(dir, "k.cubin"), in).CombinedOutput()
	if err != nil {
		return u, fmt.Errorf("ptxas: %v: %s", err, out)
	}
	for _, f := range []ptxasUsageRow{
		{regexp.MustCompile(`Used (\d+) registers`), &u.Regs},
		{regexp.MustCompile(`(\d+) bytes smem`), &u.Shared},
		{regexp.MustCompile(`(\d+) bytes stack frame`), &u.Local},
	} {
		if m := f.re.FindSubmatch(out); m != nil {
			*f.to, _ = strconv.Atoi(string(m[1]))
		}
	}
	return u, nil
}

type ptxasUsageRow struct {
	re *regexp.Regexp
	to *int
}

// Reading is one kernel as the toolkit compiled it.
type Reading struct {
	Name   string         `json:"name"`
	Regs   int            `json:"regs"`
	Stack  int            `json:"stack"`
	Shared int            `json:"shared"`
	Local  int            `json:"local"`
	Instrs int            `json:"instrs"`
	Ops    map[string]int `json:"ops"`
}

// Tools is the CUDA toolkit's tools and what to compile with.
type Tools struct {
	Arch                   string
	NVCC, PTXAS, CUObjDump string
	NVCCFlags              []string
}

func newTools(arch, nvccFlags string) (*Tools, error) {
	t := &Tools{Arch: arch, NVCCFlags: strings.Fields(nvccFlags)}
	var err error
	if t.PTXAS, err = toolkit("ptxas", ""); err != nil {
		return nil, err
	}
	if t.CUObjDump, err = toolkit("cuobjdump", ""); err != nil {
		return nil, err
	}
	t.NVCC, _ = toolkit("nvcc", "")
	return t, nil
}

// read compiles file (.cu, .ptx or .cubin) for the tools' architecture, or
// takes the architecture's code from a fat binary (a library or program
// built with the toolkit), and reads every kernel in it keep keeps.
func (t *Tools) read(file string, keep func(string) bool) ([]Reading, error) {
	dir, err := os.MkdirTemp("", "kernels-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	cubin := filepath.Join(dir, "k.cubin")
	var cmd *exec.Cmd
	var arch []string
	switch filepath.Ext(file) {
	case ".cubin":
		cubin = file
	case ".ptx":
		cmd = exec.Command(t.PTXAS, "--gpu-name", t.Arch, "-o", cubin, file)
	case ".cu":
		if t.NVCC == "" {
			return nil, fmt.Errorf("%s: no nvcc to compile it", file)
		}
		cmd = exec.Command(t.NVCC, append(append([]string{"-cubin", "-arch", t.Arch}, t.NVCCFlags...), "-o", cubin, file)...)
	default:
		cubin, arch = file, []string{"-arch", t.Arch}
	}
	if cmd != nil {
		if out, err := cmd.CombinedOutput(); err != nil {
			return nil, fmt.Errorf("%s: %v: %s", file, err, out)
		}
	}
	rs := newReadings(keep)
	for _, what := range []string{"-res-usage", "-sass"} {
		args := append([]string{}, arch...)
		if what == "-sass" && keep != nil {
			if len(rs.order) == 0 {
				break
			}
			// Only the kept functions' code: a library's whole is hundreds
			// of megabytes of text.
			args = append(args, "-fun", strings.Join(rs.order, ","))
		}
		c := exec.Command(t.CUObjDump, append(args, what, cubin)...)
		// cuobjdump disassembles through the nvdisasm on PATH: its own
		// toolkit's, which knows the architectures it does.
		c.Env = append(os.Environ(), "PATH="+filepath.Dir(t.CUObjDump)+string(os.PathListSeparator)+os.Getenv("PATH"))
		out, err := c.StdoutPipe()
		if err != nil {
			return nil, err
		}
		if err := c.Start(); err != nil {
			return nil, err
		}
		if what == "-sass" {
			rs.sass(out)
		} else {
			rs.res(out)
		}
		if err := c.Wait(); err != nil {
			return nil, fmt.Errorf("%s: cuobjdump %s: %v", file, what, err)
		}
	}
	if len(rs.order) == 0 && arch != nil {
		return nil, fmt.Errorf("%s: no %s code in it", file, t.Arch)
	}
	return rs.list(), nil
}

// readings is cuobjdump's resource usage and machine code of each function
// keep keeps.
type readings struct {
	keep  func(string) bool
	by    map[string]*Reading
	order []string

	resFunc, resField, sassFunc, sassOp *regexp.Regexp
}

func newReadings(keep func(string) bool) *readings {
	return &readings{keep: keep, by: map[string]*Reading{},
		resFunc:  regexp.MustCompile(`^\s*Function (\S+):\s*$`),
		resField: regexp.MustCompile(`(REG|STACK|SHARED|LOCAL):(\d+)`),
		sassFunc: regexp.MustCompile(`^\s*Function : (\S+)\s*$`),
		sassOp:   regexp.MustCompile(`^\s*/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)`),
	}
}

func (rs *readings) get(n string) *Reading {
	if rs.keep != nil && !rs.keep(n) {
		return nil
	}
	if r, ok := rs.by[n]; ok {
		return r
	}
	r := &Reading{Name: n, Ops: map[string]int{}}
	rs.by[n] = r
	rs.order = append(rs.order, n)
	return r
}

func (rs *readings) res(in io.Reader) {
	var cur *Reading
	sc := bufio.NewScanner(in)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		if m := rs.resFunc.FindStringSubmatch(sc.Text()); m != nil {
			cur = rs.get(m[1])
			continue
		}
		if cur == nil {
			continue
		}
		for _, f := range rs.resField.FindAllStringSubmatch(sc.Text(), -1) {
			n, _ := strconv.Atoi(f[2])
			switch f[1] {
			case "REG":
				cur.Regs = n
			case "STACK":
				cur.Stack = n
			case "SHARED":
				cur.Shared = n
			case "LOCAL":
				cur.Local = n
			}
		}
	}
}

func (rs *readings) sass(in io.Reader) {
	var cur *Reading
	sc := bufio.NewScanner(in)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		if m := rs.sassFunc.FindStringSubmatch(sc.Text()); m != nil {
			cur = rs.get(m[1])
			continue
		}
		if cur == nil {
			continue
		}
		if m := rs.sassOp.FindStringSubmatch(sc.Text()); m != nil {
			cur.Ops[m[1]]++
			cur.Instrs++
		}
	}
}

func (rs *readings) list() []Reading {
	out := make([]Reading, 0, len(rs.order))
	for _, n := range rs.order {
		out = append(out, *rs.by[n])
	}
	return out
}

// readAll reads files in parallel, in their order.
func (t *Tools) readAll(files []string, keep func(string) bool) ([][]Reading, error) {
	out := make([][]Reading, len(files))
	errs := make([]error, len(files))
	sem := make(chan struct{}, 6)
	var wg sync.WaitGroup
	for i, f := range files {
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			out[i], errs[i] = t.read(f, keep)
		}()
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// demangle names rows by their source's names, where the toolkit's
// cu++filt reads them; a row it cannot read keeps the name it has.
func (t *Tools) demangle(rows []Row) {
	filt, err := toolkit("cu++filt", "")
	if err != nil || len(rows) == 0 {
		return
	}
	names := make([]string, len(rows))
	for i, r := range rows {
		names[i] = r.Name
	}
	cmd := exec.Command(filt)
	cmd.Stdin = strings.NewReader(strings.Join(names, "\n") + "\n")
	out, err := cmd.Output()
	if err != nil {
		return
	}
	got := strings.Split(strings.TrimSuffix(string(out), "\n"), "\n")
	if len(got) != len(rows) {
		return
	}
	for i := range rows {
		rows[i].Name = got[i]
	}
}

// class is an instruction's family, by its opcode's stem.
func class(op string) string {
	stem, _, _ := strings.Cut(op, ".")
	switch stem {
	case "LDG":
		return "global ld"
	case "STG", "RED", "ATOM", "ATOMG":
		return "global st"
	case "LDS", "LDSM", "STS", "ATOMS":
		return "shared"
	case "LDL", "STL":
		return "local"
	case "HMMA", "IMMA", "DMMA", "HGMMA", "QGMMA", "UTCHMMA", "UTCQMMA", "OMMA":
		return "mma"
	case "FFMA", "FMUL", "FADD", "FMNMX", "FSEL", "FSETP", "FCHK", "FFMA2", "FADD2", "FMUL2":
		return "fp32"
	case "HFMA2", "HADD2", "HMUL2", "HMNMX2", "HSETP2":
		return "fp16x2"
	case "MUFU":
		return "mufu"
	case "F2F", "F2I", "I2F", "I2FP", "F2FP", "PRMT", "I2I":
		return "convert"
	case "SHFL", "VOTE", "REDUX", "MATCH":
		return "warp"
	case "BAR", "MEMBAR", "SYNCS", "WARPSYNC", "BSYNC", "BSSY":
		return "sync"
	case "BRA", "EXIT", "RET", "CALL", "JMP", "BRX", "BREAK":
		return "branch"
	}
	return "other"
}

// classes is the families class sorts an opcode into, in the order a
// table shows them.
func classes() []string {
	return []string{"global ld", "global st", "shared", "local", "mma", "fp32", "fp16x2", "mufu", "convert", "warp", "sync", "branch", "other"}
}

func (r Reading) classes() map[string]int {
	out := map[string]int{}
	for op, n := range r.Ops {
		out[class(op)] += n
	}
	return out
}
