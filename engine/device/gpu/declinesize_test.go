package gpu

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device"
)

// TestDeclineSizeRefusesOnlyWhatNoDeviceHolds is the size check placement asks
// before reading a block: a block above every device's whole budget is refused
// by name, one any device could hold is not, and a device that streams the
// block (the whole tier, or this block by placement) never refuses here,
// because its bank is not kept resident.
func TestDeclineSizeRefusesOnlyWhatNoDeviceHolds(t *testing.T) {
	const gib = 1 << 30
	mk := func(lims ...uint64) *GPU {
		g := &GPU{Config: &Config{}}
		for _, l := range lims {
			g.devs = append(g.devs, newDevice(&devShared{Config: g.Config, limit: l}))
		}
		return g
	}
	g := mk(14*gib, 14*gib)
	if why := g.DeclineSize(3, 16*gib, 15*gib); !strings.Contains(why, "above every device's whole budget") {
		t.Fatalf("a 16 GiB block on two 14 GiB cards was not refused: %q", why)
	}
	if why := g.DeclineSize(3, 13*gib, 12*gib); why != "" {
		t.Fatalf("a 13 GiB block on a 14 GiB card was refused: %q", why)
	}
	if why := mk(4*gib, 14*gib).DeclineSize(3, 13*gib, 12*gib); why != "" {
		t.Fatalf("the second card holds it, and it was refused: %q", why)
	}
	g.StreamExperts = true
	if why := g.DeclineSize(3, 16*gib, 15*gib); why != "" {
		t.Fatalf("a streamed tier was refused a block it does not keep resident: %q", why)
	}
	g.StreamExperts = false
	g.Stream(3, true)
	if why := g.DeclineSize(3, 16*gib, 15*gib); why != "" {
		t.Fatalf("a block the placement streams was refused: %q", why)
	}
	if why := g.DeclineSize(4, 16*gib, 15*gib); why == "" {
		t.Fatal("marking block 3 streamed let block 4 through")
	}
	// A dense block (no routed bank) is refused for its size alone: the
	// reason names neither experts nor a streaming placement.
	dense := g.DeclineSize(4, 16*gib, 0)
	if !strings.Contains(dense, "above every device's whole budget") ||
		strings.Contains(dense, "expert") || strings.Contains(dense, "stream") {
		t.Fatalf("a dense block's reason: %q", dense)
	}
	if moe := g.DeclineSize(4, 16*gib, 15*gib); !strings.Contains(moe, "routed experts") {
		t.Fatalf("a mixture block's reason lost its experts: %q", moe)
	}
	if why := mk().DeclineSize(0, 16*gib, 0); why != "" {
		t.Fatalf("a tier with no devices refused: %q", why)
	}
}

// TestAMixturesPagesAreItsBaseAndItsExperts: a block's offer says whether
// its experts page apart from its base (device.LayerPlan.PageExperts), and the
// tier holds it: a mixture's experts page where the offer says so or the
// tier pages every mixture's, a dense block or one whose every expert a
// token selects never does, and no card pages a mixture whole unless a
// placement marks it streamed whole.
func TestAMixturesPagesAreItsBaseAndItsExperts(t *testing.T) {
	g := &GPU{Config: &Config{}}
	for range 2 {
		g.devs = append(g.devs, newDevice(&devShared{Config: g.Config, limit: 1 << 30}))
	}
	moe := &device.LayerPlan{NExpert: 64, NExpertUsed: 4}
	if g.pagesExperts(moe) {
		t.Fatal("a mixture offered whole pages its experts")
	}
	moe.PageExperts = true
	if !g.pagesExperts(moe) {
		t.Fatal("a mixture offered with its experts paged does not page them")
	}
	for _, p := range []*device.LayerPlan{{PageExperts: true}, {NExpert: 4, NExpertUsed: 4, PageExperts: true}} {
		if g.pagesExperts(p) {
			t.Fatalf("a block of %d experts, %d a token, pages its experts", p.NExpert, p.NExpertUsed)
		}
	}
	g.StreamExperts = true
	if !g.pagesExperts(&device.LayerPlan{NExpert: 64, NExpertUsed: 4}) {
		t.Fatal("a tier paging every mixture's experts held one whole")
	}
	g.StreamExperts = false
	if !g.mixturePages(5, moe) || g.mixturePages(5, &device.LayerPlan{}) {
		t.Fatal("a mixture's pages are not its base and its experts, or a dense block's are")
	}
	g.Stream(5, true)
	if g.mixturePages(5, moe) {
		t.Fatal("a mixture a placement streams whole is still refused whole")
	}
}
