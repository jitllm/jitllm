package oracle

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestVipsResizeMatchesLibvips holds VipsResize to pyvips' own resize
// (scripts/vipsgold.py, libvips 8.18) byte for byte over its sweep of
// sizes: every branch -- box shrinks, the residual reduce, the affine on one
// axis and on both. Where libvips' sink cuts its regions other than the rule
// the engine steps a reduce's sample position by (composer.VipsRowBand), a
// row takes a neighbouring phase: there the golden holds the rule's own
// bytes, the generator's model of it, and their distance from libvips',
// which is held to 2 levels in at most 1% of the cases. The violation is the
// box made a rounded mean, which libvips' is for a box of a power of two
// samples and is not for any other: a case boxing by any other must see it.
func TestVipsResizeMatchesLibvips(t *testing.T) {
	b, err := os.ReadFile(testmodels.Ref(t, "internal/oracle/testdata/vips.json"))
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		Libvips int
		Cases   []struct {
			W, H, OW, OH int
			OutW         int    `json:"out_w"`
			OutH         int    `json:"out_h"`
			Sha256       string `json:"sha256"`
			RuleSha256   string `json:"rule_sha256"`
			RuleWorst    int    `json:"rule_worst"`
			RuleRows     int    `json:"rule_rows"`
		}
	}
	if err := json.Unmarshal(b, &g); err != nil {
		t.Fatal(err)
	}
	if len(g.Cases) < 600 {
		t.Fatalf("the golden holds %d cases", len(g.Cases))
	}
	boxed, parted, exact := 0, 0, 0
	for _, c := range g.Cases {
		rgb := PILPattern(c.W, c.H)
		out, w, h := VipsResize(rgb, c.W, c.H, c.OW, c.OH)
		sum := sha256.Sum256(out)
		got := hex.EncodeToString(sum[:])
		switch {
		case w != c.OutW || h != c.OutH:
			t.Errorf("%dx%d to %dx%d: %dx%d, libvips' %dx%d", c.W, c.H, c.OW, c.OH, w, h, c.OutW, c.OutH)
		case got == c.Sha256:
			exact++
		case got == c.RuleSha256 && c.RuleWorst <= 2:
			parted++
		default:
			t.Errorf("%dx%d to %dx%d: sha256 %s; libvips' %s, the rule's %q", c.W, c.H, c.OW, c.OH, got, c.Sha256, c.RuleSha256)
		}
		if odd(boxOf(c.W, c.OW)) || odd(boxOf(c.H, c.OH)) {
			boxed++
			bad, _, _ := vipsResize(rgb, c.W, c.H, c.OW, c.OH, true)
			if s := sha256.Sum256(bad); hex.EncodeToString(s[:]) == got {
				t.Errorf("%dx%d to %dx%d: the box as a rounded mean writes the same bytes", c.W, c.H, c.OW, c.OH)
			}
		}
	}
	if boxed == 0 {
		t.Fatal("no case box-shrinks by other than a power of two")
	}
	if parted*100 > len(g.Cases) {
		t.Errorf("%d of %d cases part from libvips' bytes, past 1%%", parted, len(g.Cases))
	}
	t.Logf("%d of %d cases libvips' bytes (%d), %d its regions move a row of by at most 2 levels; %d box-shrunk by other than a power of two, each parting from a rounded mean", exact, len(g.Cases), g.Libvips, parted, boxed)
}

// boxOf is the box a side of n samples resized to o shrinks by first: the
// whole part of its shrink over the gap, 1 for none.
func boxOf(n, o int) int {
	if o >= n {
		return 1
	}
	shrink := 1 / (float64(o) / float64(n))
	out := int(float64(n)/shrink + 0.5)
	return max(1, int(math.Floor(float64(n)/float64(out)/2)))
}

// odd says a box shrinks by other than a power of two.
func odd(n int) bool { return n > 1 && n&(n-1) != 0 }
