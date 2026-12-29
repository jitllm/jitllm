package bench

import (
	"errors"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/jitllm/jitllm/sched"
)

// coreTicks is what /proc/stat counts for the CPUs this process may run on,
// and what /proc/self/stat counts for the process, both in clock ticks.
type coreTicks struct{ total, busy, own uint64 }

// readCoreTicks fails where there is no /proc.
func readCoreTicks() (coreTicks, error) {
	stat, err := os.ReadFile("/proc/stat")
	if err != nil {
		return coreTicks{}, err
	}
	self, err := os.ReadFile("/proc/self/stat")
	if err != nil {
		return coreTicks{}, err
	}
	return parseCoreTicks(string(stat), string(self), slices.Concat(sched.PCores(), sched.ECores(), sched.SMTSiblings()))
}

// parseCoreTicks counts a CPU as scripts/corebusy.py does: every column, idle
// and iowait not busy.
func parseCoreTicks(stat, self string, cpus []int) (coreTicks, error) {
	var t coreTicks
	for line := range strings.Lines(stat) {
		f := strings.Fields(line)
		if len(f) < 6 {
			continue
		}
		n, ok := strings.CutPrefix(f[0], "cpu")
		if id, err := strconv.Atoi(n); !ok || err != nil || !slices.Contains(cpus, id) {
			continue
		}
		for i, v := range f[1:] {
			x, err := strconv.ParseUint(v, 10, 64)
			if err != nil {
				return coreTicks{}, err
			}
			t.total += x
			if i != 3 && i != 4 {
				t.busy += x
			}
		}
	}
	// The name in parentheses may hold spaces; utime and stime are the 12th
	// and 13th fields after it.
	f := strings.Fields(self[strings.LastIndexByte(self, ')')+1:])
	if t.total == 0 || len(f) < 13 {
		return coreTicks{}, errors.New("bench: no core times in /proc")
	}
	for _, v := range f[11:13] {
		x, err := strconv.ParseUint(v, 10, 64)
		if err != nil {
			return coreTicks{}, err
		}
		t.own += x
	}
	return t, nil
}

// foreign is the percentage of the CPUs' time since was that other processes
// took.
func (t coreTicks) foreign(was coreTicks) float64 {
	total := float64(t.total - was.total)
	if total <= 0 {
		return 0
	}
	return max(0, 100*(float64(t.busy-was.busy)-float64(t.own-was.own))/total)
}
