package offheap

import (
	"errors"
	"testing"
)

// TestAMappingPastTheHostIsNoMemory commits more than any host's commit
// limit, inside the 128 TiB user address space (past it VirtualAlloc states
// an invalid parameter, not a want of memory): a mapping, and a commit of a
// reservation, the arena's path here. Each refusal is ErrNoMemory, so a caller
// answers it as a limit rather than a fault. With hostErr returning err
// unmarked it fails.
//
// A reservation takes no commit but does take the process's page-table and
// address-descriptor room, which a host may refuse at 64 TiB; the commit arm
// halves its reservation until one is granted, down to 1 TiB, still past any
// commit limit this runs on.
func TestAMappingPastTheHostIsNoMemory(t *testing.T) {
	const n = 1 << 46
	wantNoMemory(t, "mapping", n, func() error {
		b, _, err := MapOffHeap(n)
		if err == nil {
			UnmapOffHeap(b)
		}
		return err
	})
	var (
		r   []byte
		err error
	)
	size := n
	for ; size >= 1<<40; size >>= 1 {
		if r, _, err = ReserveOffHeap(size); err == nil {
			break
		}
		if !errors.Is(err, ErrNoMemory) {
			t.Fatalf("a %d-byte reservation: %v, want a grant or ErrNoMemory", size, err)
		}
	}
	if err != nil {
		t.Fatalf("no reservation from %d down to %d bytes: %v", n, 1<<40, err)
	}
	defer UnmapOffHeap(r)
	t.Logf("committing a %d-byte reservation", size)
	wantNoMemory(t, "commit", size, func() error { return CommitOffHeap(r) })
}
