//go:build linux

package jlm

import (
	"fmt"
	"os"
	"strings"

	"github.com/jitllm/jitllm/internal/offheap"
	"github.com/jitllm/jitllm/sched"

	"syscall"
	"testing"
	"unsafe"
)

// TestPlacementIsPerFile is the server's case: two models in one process, one
// interleaved and on 4 KB pages, one on the defaults. Each frame must carry its
// own File's placement, asked of the kernel per address -- the memory policy,
// and the "hg" VmFlag MADV_HUGEPAGE sets on the mapping. The node list is
// {0, 0}, which passes the two-node floor on a one-node host, so the gate runs
// on every Linux host. Placement is per File, not a process-wide switch where
// the last setter wins for every model.
func TestPlacementIsPerFile(t *testing.T) {
	const size = 8 << 20
	spread := newFake(4, size, 0, Align)
	spread.SetPlacement(Placement{NoHugePages: true, Nodes: []int{0, 0}})
	plain := newFake(4, size, 0, Align)
	plain.SetPlacement(Placement{})
	if !spread.Interleaved() || plain.Interleaved() {
		t.Fatalf("Interleaved: spread %v, plain %v", spread.Interleaved(), plain.Interleaved())
	}
	for i := 0; i < 2; i++ { // alternate, so a shared setting would leak across
		spread.fakeIn(i, 1)
		plain.fakeIn(i, 1)
	}
	for i := 0; i < 2; i++ {
		if got := policyAt(t, spread.pages[i]); got != mpolInterleave {
			t.Errorf("spread frame %d: policy %d, want MPOL_INTERLEAVE (%d)", i, got, mpolInterleave)
		}
		if got := policyAt(t, plain.pages[i]); got != 0 {
			t.Errorf("plain frame %d: policy %d, want the default (0)", i, got)
		}
		if hugeAdvised(t, spread.pages[i]) {
			t.Errorf("spread frame %d is advised onto huge pages; its File said NoHugePages", i)
		}
		if !hugeAdvised(t, plain.pages[i]) {
			t.Errorf("plain frame %d is not advised onto huge pages", i)
		}
	}
}

// TestExpertPagesAreBoundBeforeTheyAreRead: on frames spread over nodes,
// every expert page's frame in the reservation is bound whole to its node
// when the reservation is made, before the page is read; a page given back
// and read again keeps the bind, with nothing set at the page-in. The node
// list is {0, 0}, so the gate runs on a one-node host too.
func TestExpertPagesAreBoundBeforeTheyAreRead(t *testing.T) {
	const pages, size = 4, 4 * Align
	f := newFake(0, Align, 0, Align)
	f.file.H.NExpPages, f.file.H.ExpPageSize = pages, size
	f.pages = make([][]byte, pages)
	f.holders = make([]uint64, pages)
	f.SetPlacement(Placement{NoHugePages: true, Nodes: []int{0, 0}})
	f.mu.Lock()
	b, err := f.expFrame(0, size)
	f.mu.Unlock()
	if err != nil || b == nil {
		t.Fatalf("expert page 0: frame %v, %v", b != nil, err)
	}
	defer f.unmapExp()
	for x := range pages {
		if got := policyAt(t, f.exp[x*size:(x+1)*size]); got != mpolBind {
			t.Errorf("expert page %d before its read: policy %d, want MPOL_BIND (%d)", x, got, mpolBind)
		}
	}
	f.mu.Lock()
	f.dropExp(b)
	b, err = f.expFrame(0, size)
	f.mu.Unlock()
	if err != nil || b == nil {
		t.Fatalf("expert page 0 again: frame %v, %v", b != nil, err)
	}
	b[0] = 1
	if got := policyAt(t, b); got != mpolBind {
		t.Errorf("expert page 0 read again: policy %d, want MPOL_BIND (%d)", got, mpolBind)
	}
}

func policyAt(t *testing.T, b []byte) int32 {
	t.Helper()
	var mode int32
	const mpolFAddr = 1 << 1
	if _, _, errno := syscall.Syscall6(syscall.SYS_GET_MEMPOLICY, uintptr(unsafe.Pointer(&mode)),
		0, 0, uintptr(unsafe.Pointer(&b[len(b)/2])), mpolFAddr, 0); errno != 0 {
		t.Fatalf("get_mempolicy: %v", errno)
	}
	return mode
}

// hugeAdvised reports whether the mapping holding b's middle byte carries
// MADV_HUGEPAGE ("hg" in /proc/self/smaps' VmFlags).
func hugeAdvised(t *testing.T, b []byte) bool {
	t.Helper()
	addr := uint64(uintptr(unsafe.Pointer(&b[len(b)/2])))
	raw, err := os.ReadFile("/proc/self/smaps")
	if err != nil {
		t.Fatal(err)
	}
	in := false
	for _, line := range strings.Split(string(raw), "\n") {
		var lo, hi uint64
		if n, _ := fmt.Sscanf(line, "%x-%x", &lo, &hi); n == 2 && strings.Contains(line, " ") {
			in = addr >= lo && addr < hi
			continue
		}
		if in && strings.HasPrefix(line, "VmFlags:") {
			return strings.Contains(line, " hg")
		}
	}
	t.Fatalf("no mapping holds %#x", addr)
	return false
}

// TestInterleaveFollowsThePageAddress is what NUMA stage 2 stands on: an
// interleaved frame puts page i on node (i + c) mod nodes, so a 1024-row block
// of a page-aligned word-line has one node for every word of a tensor whose row
// count is a multiple of 2048. Asked of the kernel, page by page, on a real
// two-node host; a one-node host has no second node to alternate with.
//
// The interleave names the node a page prefers. A node below its low watermark
// hands the page to the other (zone_reclaim_mode 0; numastat's numa_miss),
// which a box whose page cache fills both nodes does at random, so each attempt
// gives both nodes room first and a miss says how much room its node had. A
// frame without the policy, or with one node in its mask, misses at page 1 on
// every attempt.
func TestInterleaveFollowsThePageAddress(t *testing.T) {
	if _, err := os.Stat("/sys/devices/system/node/node1"); err != nil {
		t.Skip("one NUMA node: nothing to interleave over")
	}
	var misses []string
	for attempt := 1; attempt <= 5; attempt++ {
		c, miss := interleaveMiss(t)
		if miss == "" {
			t.Logf("4096 pages, node = (addr>>12 + %d) mod 2 on every one, attempt %d", c, attempt)
			return
		}
		misses = append(misses, miss)
	}
	t.Fatalf("every attempt put a page off its node:\n%s", strings.Join(misses, "\n"))
}

// interleaveMiss maps a frame as Frames.buf maps one, interleaves it over
// nodes 0 and 1, gives each node room (a mapping bound to it, touched and
// given back) and faults the frame in. It returns the offset c and, if a page
// is off node (addr>>12 + c) mod 2, which.
func interleaveMiss(t *testing.T) (int, string) {
	t.Helper()
	const pages = 4096
	b, mapped, err := offheap.MapOffHeap(pages * 4096)
	if err != nil || !mapped {
		t.Fatalf("MapOffHeap: mapped %v, %v", mapped, err)
	}
	defer offheap.UnmapOffHeap(b)
	placeMemory(b, true, []uint64{3})
	for node := range 2 {
		room, mapped, err := offheap.MapOffHeap(256 << 20)
		if err != nil || !mapped {
			t.Fatalf("MapOffHeap: mapped %v, %v", mapped, err)
		}
		bindNode(room, []uint64{1 << node})
		for i := 0; i < len(room); i += 4096 {
			room[i] = 1
		}
		offheap.UnmapOffHeap(room)
	}
	for i := 0; i < len(b); i += 4096 {
		b[i] = 1 // fault every page in under the policy
	}
	base := uintptr(unsafe.Pointer(&b[0])) >> 12
	c := -1
	for i := 0; i < pages; i++ {
		n := sched.NodeOf(unsafe.Pointer(&b[i*4096]))
		if n < 0 {
			t.Fatalf("page %d: the kernel reports no node", i)
		}
		want := (int(base) + i) % 2
		if c < 0 {
			c = n ^ want
		}
		if n != want^c {
			return c, fmt.Sprintf("page %d is on node %d; pages 0..%d alternated as (addr>>12 + %d) mod 2; node %d %s",
				i, n, i-1, c, n^1, zoneRoom(n^1))
		}
	}
	return c, ""
}

// zoneRoom is a node's Normal zone's free pages against its low watermark, as
// /proc/zoneinfo has them now.
func zoneRoom(node int) string {
	raw, err := os.ReadFile("/proc/zoneinfo")
	if err != nil {
		return err.Error()
	}
	in := false
	free, low := "?", "?"
	for _, line := range strings.Split(string(raw), "\n") {
		f := strings.Fields(line)
		switch {
		case len(f) == 4 && f[0] == "Node" && f[2] == "zone":
			in = f[1] == fmt.Sprintf("%d,", node) && f[3] == "Normal"
		case in && len(f) == 3 && f[0] == "pages" && f[1] == "free":
			free = f[2]
		case in && len(f) == 2 && f[0] == "low":
			low = f[1]
		}
	}
	return fmt.Sprintf("has %s free pages, low watermark %s", free, low)
}
