//go:build linux

package engine

import (
	"testing"

	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestThePageBudgetHoldsTheDenseRegion is the page quota as a bound on what
// the frames hold, the always-resident dense region among it.
//
// The embedding, the output projection and the norms are read whole at
// NewFrames and never paged (jlm.alwaysResident), and the quota reached only
// jlm.Frames.SetBudget, which bounded page frames: a quota of N held N bytes
// of pages BESIDE the region. On Llama-3.2-1B-Q4_K_M the region is 217.8 MB
// against 38.9 MB pages -- five and a half pages outside every budget -- and
// on a model with a large vocabulary and an f32 head it is 40% of a decode
// token's traffic. The keep-free watch can only move the quota, so a shrink
// under pressure could not touch it either.
//
// Two arms on a container whose region alone is more than three of its pages:
//
//   - a quota above the region and below it plus every page: the frames hold
//     at most the quota, region and pages together.
//   - two quotas below the region, a byte and the region less a byte: the
//     region takes the whole of either, so the pages are at the one-frame
//     floor jlm.Frames.makeRoom keeps under both and the two hold the same.
//     The difference between them was the quota landing on top of the region.
//
// The kernel's count of the process's [anon:jitllm] resident bytes is read
// beside the frames' own ledger (hostMemNow): a ledger agreeing with itself
// is not the claim. Resident rather than mapped, because a mixture's expert
// frames live in a reservation the size of its whole expert array, which is
// address space and not memory.
//
// The process page cache is off here. It is a pool of its own size that keeps
// pages no instance retains, and the quota counts its bytes as available
// (keepQuota), so what it holds is outside this bound by design.
func TestThePageBudgetHoldsTheDenseRegion(t *testing.T) {
	ran := 0
	for _, name := range []string{"Llama-3.2-1B-Instruct-Q4_K_M.gguf", "Qwen3-MOE-4x0.6B-Q4_K_M.gguf"} {
		p, ok := existingModel(testmodels.Path(name))
		if !ok {
			testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS) -- this gate proved nothing", name)
			continue
		}
		t.Run(name, func(t *testing.T) {
			if denseRegionIsInTheBudget(t, jlmOf(t, p)) {
				ran++
			}
		})
	}
	if ran == 0 {
		t.Fatal("no container's dense region was more than three of its pages: no quota told the two apart and this gate measured nothing")
	}
}

// denseRegionIsInTheBudget is TestThePageBudgetHoldsTheDenseRegion on one
// container, and reports whether its geometry let a quota discriminate.
func denseRegionIsInTheBudget(t *testing.T, src string) bool {
	m, err := model.Open(src)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	dense := m.Container.H.DenseLen
	var allPages, big uint64
	for i := 0; i < m.Container.NPages(); i++ {
		n := m.Container.PageBytes(i)
		allPages, big = allPages+n, max(big, n)
	}
	t.Logf("dense region %d bytes, %d pages, largest %d, every page %d",
		dense, m.Container.NPages(), big, allPages)
	if dense < 3*big || allPages < 8*big {
		t.Logf("the region is %.2f of the largest page and the pages are %.2f of it: no quota separates them here",
			float64(dense)/float64(big), float64(allPages)/float64(big))
		return false
	}
	// mapRound is what a mapping's rounding adds over the bytes asked
	// (offheap.MapOffHeap), the slack every off-heap ledger gate here allows.
	const mapRound = 1 << 16
	// hostOther is the off-heap memory of this process the quota does not
	// govern: the histories' arenas, the engine's store and the device's own
	// pools at this maxSeq. Each arm logs what it actually was, so a reader
	// sees the margin rather than trusting the figure.
	const hostOther = 32 << 20
	t.Run("above the region", func(t *testing.T) {
		quota := dense + allPages/2
		held, host := peakUnderAQuota(t, m, quota)
		if held > quota+mapRound {
			t.Fatalf("the frames hold %d bytes under a quota of %d: the %d-byte dense region is outside it",
				held, quota, dense)
		}
		if host > quota+hostOther {
			t.Fatalf("the process holds %d resident off-heap bytes more than before the instance, under a quota of %d: at most that and %d of arenas and pools",
				host, quota, uint64(hostOther))
		}
	})
	t.Run("below the region", func(t *testing.T) {
		// A one-byte quota is the tightest the reader has, and the region
		// less a byte the loosest that the region still takes whole.
		tight, wide := uint64(1), dense-1
		a, _ := peakUnderAQuota(t, m, tight)
		b, _ := peakUnderAQuota(t, m, wide)
		if b > a+2*big {
			t.Fatalf("a quota of %d held %d bytes and one of %d held %d: the %d-byte region takes the whole of either, "+
				"so the pages are at their floor under both and the %d-byte difference is the quota landing on top of the region",
				tight, a, wide, b, dense, b-a)
		}
		t.Logf("quotas of %d and %d, both inside the %d-byte region: the frames held %d and %d", tight, wide, dense, a, b)
	})
	return true
}

// peakUnderAQuota decodes m under a page quota and reports the most the
// frames held over the decode and the most the process held past what it
// held before the instance ([anon:jitllm] resident).
func peakUnderAQuota(t *testing.T, m *model.Model, quota uint64) (held, host uint64) {
	t.Helper()
	base := hostSettled(t)
	st := testInstance(t, m, 64,
		WithPageBudget(sched.Bytes(quota)),
		WithPageCache(NewPageCache(sched.Mem{})))
	defer st.Close()
	fr := st.fr
	if fr.MappedBytes() == 0 {
		t.Skip("this platform maps nothing off the heap -- this gate proved nothing")
	}
	lg, err := st.Prefill(m.Vocab.Encode("The capital of France is", true))
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 8; i++ {
		if lg, err = st.Forward(Greedy(lg)); err != nil {
			t.Fatal(err)
		}
		held = max(held, fr.MappedBytes())
		h := hostMemNow(t)
		host = max(host, h.resident-min(h.resident, base.resident))
	}
	if _, in, _ := m.PageStats(fr); in == 0 {
		t.Fatal("no page was read: the quota held every page, so this arm proved nothing")
	}
	if got, all := fr.Budget(), denseBytes(m)+allPageBytes(m); got == 0 || got >= all {
		t.Fatalf("the frames' budget is %d against %d of region and pages: the quota did not bind", got, all)
	}
	t.Logf("quota %d: the frames held at most %d (%d of it the dense region), the process %d resident off-heap bytes more than before the instance",
		quota, held, denseBytes(m), host)
	return held, host
}

// denseBytes and allPageBytes are the container's always-resident region and
// the bytes of every page it has.
func denseBytes(m *model.Model) uint64 { return m.Container.H.DenseLen }

func allPageBytes(m *model.Model) uint64 {
	var n uint64
	for i := 0; i < m.Container.NPages(); i++ {
		n += m.Container.PageBytes(i)
	}
	return n
}
