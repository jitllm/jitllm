package main

import (
	"cmp"
	"fmt"
	"io"
	"maps"
	"slices"
	"time"

	"github.com/jitllm/jitllm/backend"
)

// kernelClock arms the CUDA kernel clock for a block of decoded tokens, then
// leaves it off for a block of the same length, alternating to the end of the
// decode. Two things come out of one pass that way.
//
// The first is the device's own timeline. Every timed launch sits between two
// events on one stream, so the kernel's time and the device idle BEFORE it are
// consecutive intervals that cannot overlap, and their sum is the span the
// launches covered. That is the term a wall may be set against: summed kernel
// time alone says nothing about what ran beside it, and subtracting it from a
// wall has already produced one wrong headline here.
//
// The second is the instrument's own cost. Event records are device work and
// event creation is host work, so an armed token is slower than the token it
// stands for; alternating measures that inside the same process, on the same
// instance, at the same depth, as a median of per-round ratios with its
// dispersion (RULE 2) rather than a figure carried in from another session.
// With -kernel-clock-aa the clock is never armed and both halves are the same
// arm: the self-control that says whether this harness can tell the two apart
// at all.
type kernelClock struct {
	ctr   *backend.Counters
	block int
	aa    bool
	armed bool

	cur  time.Duration
	curN int
	on   []float64 // us/token of each armed block
	off  []float64 // us/token of each unarmed block

	busyUS, gapUS   float64
	launches, gaps  int
	neg             int
	busyAt, gapAtUS map[string]float64
	launchAt        map[string]int
}

func newKernelClock(ctr *backend.Counters, block int, aa bool) *kernelClock {
	if block <= 0 || ctr == nil {
		return nil
	}
	return &kernelClock{ctr: ctr, block: block, aa: aa,
		busyAt: map[string]float64{}, gapAtUS: map[string]float64{}, launchAt: map[string]int{}}
}

// at is called before token i: at a block boundary it closes the block that
// ended, reads whatever the clock recorded, and arms or disarms for the next.
func (k *kernelClock) at(i int) {
	if k == nil || i%k.block != 0 {
		return
	}
	k.flush()
	k.armed = !k.armed
	if !k.aa {
		k.ctr.SetCUDAKernelTiming(k.armed)
	}
}

// token adds one decoded token's wall to the block being timed.
func (k *kernelClock) token(d time.Duration) {
	if k == nil {
		return
	}
	k.cur += d
	k.curN++
}

// flush closes the current block and, when it was armed, drains the device
// timeline it recorded. The held event is released at every boundary, so the
// first launch of the next armed block carries no gap spanning the gap between
// blocks.
func (k *kernelClock) flush() {
	if k == nil || k.curN == 0 {
		return
	}
	perTok := float64(k.cur.Microseconds()) / float64(k.curN)
	if k.armed {
		k.on = append(k.on, perTok)
		gapUS, gapN, neg := k.ctr.CUDAKernelGaps()
		us, n := k.ctr.CUDAKernelTimes()
		k.ctr.EndCUDAKernelTimeline()
		k.neg += neg
		for name, v := range us {
			k.busyUS += v
			k.busyAt[name] += v
			k.launches += n[name]
			k.launchAt[name] += n[name]
		}
		for name, v := range gapUS {
			k.gapUS += v
			k.gapAtUS[name] += v
			k.gaps += gapN[name]
		}
	} else {
		k.off = append(k.off, perTok)
	}
	k.cur, k.curN = 0, 0
}

// finish closes the last block and disarms.
func (k *kernelClock) finish() {
	if k == nil {
		return
	}
	k.flush()
	if k.armed && !k.aa {
		k.ctr.SetCUDAKernelTiming(false)
		k.armed = false
	}
}

// print is what the pass established: the device timeline of the armed tokens,
// the two halves' walls, and the instrument's own cost as the ratio between
// them.
func (k *kernelClock) print(w io.Writer, tokens int) {
	if k == nil || len(k.on) == 0 && len(k.off) == 0 {
		return
	}
	arm := "armed"
	if k.aa {
		arm = "armed (A/A: the clock was never armed, both halves are the same arm)"
	}
	fmt.Fprintf(w, "kernel clock: %d %s block(s) and %d unarmed, %d tokens each\n", len(k.on), arm, len(k.off), k.block)
	if n := len(k.on) * k.block; n > 0 && k.launches > 0 {
		per := func(x float64) float64 { return x / float64(n) }
		span := k.busyUS + k.gapUS
		fmt.Fprintf(w, "kernel clock: over the armed tokens %.1f timed launch(es) a token, their device time %.1f us, the device idle between them %.1f us "+
			"(a replayed graph between two timed launches is inside this idle, not beside it), "+
			"their span %.1f us a token against an armed wall of %.1f us (%.1f%% of it), %d gap(s) read, %d out of order\n",
			float64(k.launches)/float64(n), per(k.busyUS), per(k.gapUS), per(span), median(k.on),
			100*per(span)/max(median(k.on), 1e-9), k.gaps, k.neg)
		if k.neg > 0 {
			fmt.Fprintf(w, "kernel clock: ★ %d gap(s) came out of order, so these launches were not one stream's and the span above is not a timeline\n", k.neg)
		}
		// Where the device waited, by the launch that ended each wait: a gap
		// is named by what followed it, which is the boundary it sits at.
		names := slices.SortedFunc(maps.Keys(k.gapAtUS), func(a, b string) int { return cmp.Compare(k.gapAtUS[b], k.gapAtUS[a]) })
		for _, name := range names[:min(12, len(names))] {
			fmt.Fprintf(w, "  idle %8.1f us before %6.1f x %-40s (its own time %.1f us)\n",
				per(k.gapAtUS[name]), float64(k.launchAt[name])/float64(n), name, per(k.busyAt[name]))
		}
	}
	if len(k.on) == 0 || len(k.off) == 0 {
		return
	}
	// The per-round ratio, armed over unarmed, round by round in the order
	// they ran: a median with its dispersion, not two means.
	var r []float64
	for i := range min(len(k.on), len(k.off)) {
		r = append(r, k.on[i]/k.off[i])
	}
	m, iqr := median(r), iqrOf(r)
	fmt.Fprintf(w, "kernel clock: armed %.1f us/token, unarmed %.1f us/token, per-round ratio %.4f (IQR/median %.4f over %d round(s))%s\n",
		median(k.on), median(k.off), m, iqr/max(m, 1e-9), len(r), gateText(iqr/max(m, 1e-9)))
	if perTok := float64(k.launches) / float64(max(len(k.on)*k.block, 1)); perTok > 0 {
		fmt.Fprintf(w, "kernel clock: the instrument costs %.1f us a token, %.2f us a launch over %.1f launch(es)\n",
			median(k.on)-median(k.off), (median(k.on)-median(k.off))/perTok, perTok)
	}
}

// gateText says whether RULE 2's dispersion gate passed.
func gateText(rel float64) string {
	if rel > 0.10 {
		return " ★ REJECTED: IQR/median above 0.10"
	}
	return ""
}
