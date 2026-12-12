//go:build linux

package sched

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"syscall"
)

// MemWatch reads the host's free memory as often as a caller asks, without
// allocating: the files are opened once and read into one buffer. Free is the
// least of what the machine has available (MemAvailable), what the cgroup
// still allows (its ceiling less memory.current) and what the bound NUMA
// nodes can hand out; total is the least of MemTotal, the cgroup's ceiling
// and the bound nodes' MemTotal. It is for one goroutine at a time.
type MemWatch struct {
	meminfo int
	cgCur   int
	cgLim   [2]int
	nodes   []int
	buf     [8192]byte
}

// NewMemWatch opens the files a MemWatch reads; a file that is not there is
// a limit that does not apply.
func NewMemWatch() *MemWatch { return host().memWatch() }

func (m machine) memWatch() *MemWatch {
	w := &MemWatch{meminfo: openRead(filepath.Join(m.proc, "meminfo")), cgCur: -1, cgLim: [2]int{-1, -1}}
	if b, err := os.ReadFile(filepath.Join(m.proc, "self/cgroup")); err == nil {
		for _, ln := range strings.Split(strings.TrimSpace(string(b)), "\n") {
			if rel, ok := strings.CutPrefix(ln, "0::"); ok {
				dir := filepath.Join(m.sys, "fs/cgroup", rel)
				w.cgCur = openRead(filepath.Join(dir, "memory.current"))
				w.cgLim = [2]int{openRead(filepath.Join(dir, "memory.high")), openRead(filepath.Join(dir, "memory.max"))}
			}
		}
	}
	for _, n := range m.boundNodes() {
		if fd := openRead(filepath.Join(m.sys, fmt.Sprintf("devices/system/node/node%d/meminfo", n))); fd >= 0 {
			w.nodes = append(w.nodes, fd)
		}
	}
	return w
}

func openRead(path string) int {
	fd, err := syscall.Open(path, syscall.O_RDONLY|syscall.O_CLOEXEC, 0)
	if err != nil {
		return -1
	}
	return fd
}

// Read is free and total now; see MemWatch.
func (w *MemWatch) Read() (free, total uint64) {
	if b := w.file(w.meminfo); b != nil {
		free = field(b, "MemAvailable:") << 10
		total = field(b, "MemTotal:") << 10
	}
	var lim uint64
	for _, fd := range w.cgLim {
		if b := w.file(fd); b != nil && !bytes.HasPrefix(b, []byte("max")) {
			if v := number(b); v > 0 && (lim == 0 || v < lim) {
				lim = v
			}
		}
	}
	if lim > 0 {
		var cur uint64
		if b := w.file(w.cgCur); b != nil {
			cur = number(b)
		}
		left := uint64(0)
		if lim > cur {
			left = lim - cur
		}
		free, total = minKnown(free, max(left, 1)), minKnown(total, lim)
	}
	if len(w.nodes) > 0 {
		var nt, na uint64
		for _, fd := range w.nodes {
			b := w.file(fd)
			if b == nil {
				continue
			}
			t := field(b, "MemTotal:") << 10
			a := (field(b, "MemFree:") + field(b, "Active(file):") + field(b, "Inactive(file):") + field(b, "SReclaimable:")) << 10
			nt, na = nt+t, na+min(a, t)
		}
		free, total = minKnown(free, max(na, 1)), minKnown(total, nt)
	}
	return free, total
}

// Close closes the files.
func (w *MemWatch) Close() {
	for _, fd := range append([]int{w.meminfo, w.cgCur, w.cgLim[0], w.cgLim[1]}, w.nodes...) {
		if fd >= 0 {
			syscall.Close(fd)
		}
	}
	w.meminfo, w.cgCur, w.cgLim, w.nodes = -1, -1, [2]int{-1, -1}, nil
}

// file is fd's contents from its start, or nil.
func (w *MemWatch) file(fd int) []byte {
	if fd < 0 {
		return nil
	}
	n, err := syscall.Pread(fd, w.buf[:], 0)
	if err != nil || n <= 0 {
		return nil
	}
	return w.buf[:n]
}

// field is the number after key in a meminfo-shaped file, 0 when absent.
func field(b []byte, key string) uint64 {
	i := bytes.Index(b, []byte(key))
	if i < 0 {
		return 0
	}
	return number(b[i+len(key):])
}

// number is the first run of digits in b.
func number(b []byte) uint64 {
	i := 0
	for i < len(b) && (b[i] < '0' || b[i] > '9') {
		if b[i] == '\n' {
			return 0
		}
		i++
	}
	var v uint64
	for ; i < len(b) && b[i] >= '0' && b[i] <= '9'; i++ {
		v = v*10 + uint64(b[i]-'0')
	}
	return v
}
