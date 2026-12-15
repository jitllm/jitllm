package cuda

import (
	"fmt"
	"unsafe"

	"github.com/jitllm/jitllm/backend/ffi"
)

// copyAttrs is CUmemcpyAttributes: the order a batch's sources are read in,
// the two location hints (for managed memory only) and the flags.
type copyAttrs struct {
	srcAccessOrder uint32
	srcLocType     uint32
	srcLocID       int32
	dstLocType     uint32
	dstLocID       int32
	flags          uint32
}

// srcAccessStream is CU_MEMCPY_SRC_ACCESS_ORDER_STREAM: the sources are read
// when the stream reaches the batch, as a single async copy's is.
const srcAccessStream = 1

// batchMax is how many copies a Batch holds before it must be sent.
const batchMax = 64

func (drv *Driver) loadBatch(lib *ffi.Lib) {
	if drv.cuMemcpyHtoDAsync == nil || !lib.Has("cuMemcpyBatchAsync_v2") {
		return
	}
	drv.cuMemcpyBatchAsync = ffi.Fn8[CUresult, *CUdevptr, *unsafe.Pointer, *uint64, uint64, *copyAttrs, *uint64, uint64, CUstream](lib, "cuMemcpyBatchAsync_v2")
}

// BatchAvailable reports whether this driver sends many host-to-device copies
// in one call (Batch).
func (drv *Driver) BatchAvailable() bool { return drv.cuMemcpyBatchAsync != nil }

// Batch is host-to-device copies sent to a stream in one driver call. The
// copies within a batch run in no particular order, so a copy that partly
// meets one the batch holds waits for the next batch (Overlaps). One to
// exactly the same place replaces the copy held there: nothing on the stream
// read that place between the two. The batch as a whole runs in stream order.
// Its arrays are sized once and reused.
type Batch struct {
	dsts  []CUdevptr
	srcs  []unsafe.Pointer
	sizes []uint64
	attrs copyAttrs
	idx   uint64
}

// Len is how many copies the batch holds.
func (bt *Batch) Len() int { return len(bt.dsts) }

// Full reports whether the batch has no room for another copy.
func (bt *Batch) Full() bool { return len(bt.dsts) == batchMax }

// Overlaps reports whether n bytes at off in b meet a copy the batch holds
// other than one to exactly those bytes.
func (bt *Batch) Overlaps(b *Buffer, off, n int) bool {
	lo, hi := b.p+CUdevptr(off), b.p+CUdevptr(off+n)
	for i, d := range bt.dsts {
		if d < hi && lo < d+CUdevptr(bt.sizes[i]) && (d != lo || bt.sizes[i] != uint64(n)) {
			return true
		}
	}
	return false
}

// Add holds a copy of n bytes from p into b at off, in place of a copy held to
// exactly those bytes. p must stay as it is until the stream reaches the
// batch: page-locked memory the caller does not reuse before then. The caller
// checks Full and Overlaps first.
func (bt *Batch) Add(b *Buffer, off int, p unsafe.Pointer, n int) error {
	if off < 0 || uint64(off)+uint64(n) > b.n {
		return fmt.Errorf("cuda: writing %d bytes at offset %d of a %d-byte buffer", n, off, b.n)
	}
	dst := b.p + CUdevptr(off)
	for i, d := range bt.dsts {
		if d == dst && bt.sizes[i] == uint64(n) {
			bt.srcs[i] = p
			return nil
		}
	}
	if bt.dsts == nil {
		bt.dsts, bt.srcs, bt.sizes = make([]CUdevptr, 0, batchMax), make([]unsafe.Pointer, 0, batchMax), make([]uint64, 0, batchMax)
	}
	bt.dsts = append(bt.dsts, dst)
	bt.srcs = append(bt.srcs, p)
	bt.sizes = append(bt.sizes, uint64(n))
	return nil
}

// Send issues the copies the batch holds on st, one call, and empties it. A
// batch of one goes as a plain copy: the batched call costs about 8 us of its
// own plus 1 us a copy on a V100, against 3.5 us for each copy alone.
func (bt *Batch) Send(st *Stream) error {
	n := len(bt.dsts)
	if n == 0 {
		return nil
	}
	if n == 1 {
		r := st.drv.cuMemcpyHtoDAsync(bt.dsts[0], bt.srcs[0], bt.sizes[0], st.s)
		bt.dsts, bt.srcs, bt.sizes = bt.dsts[:0], bt.srcs[:0], bt.sizes[:0]
		return st.drv.call(r, "cuMemcpyHtoDAsync")
	}
	bt.attrs = copyAttrs{srcAccessOrder: srcAccessStream}
	bt.idx = 0
	r := st.drv.cuMemcpyBatchAsync(&bt.dsts[0], &bt.srcs[0], &bt.sizes[0], uint64(n), &bt.attrs, &bt.idx, 1, st.s)
	bt.dsts, bt.srcs, bt.sizes = bt.dsts[:0], bt.srcs[:0], bt.sizes[:0]
	return st.drv.call(r, "cuMemcpyBatchAsync")
}
