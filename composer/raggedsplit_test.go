package composer

import (
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/graph"
)

// TestRaggedSplitIsABandOfTwoRows forms a split attention for a card at a
// step of a sequence a row (Step.Seqs 0) of 512 rows. Formed at its
// capacity, its partitions run in order (RunningSplit); the band of calls
// of at most two rows (Device.SplitRows) takes the partitions two rows fill
// the card with, none in order, its partial sized for two rows and no
// larger than the capacity's. The request's codes run the band at two rows
// and the capacity's form past them, and bind no wider partial than the
// capacity's form alone.
func TestRaggedSplitIsABandOfTwoRows(t *testing.T) {
	r := Default()
	dev := Device{Kind: DeviceGPU, GroupShared: 48 << 10, Slots: 80 * 2048, Lanes: 32, Units: 80}
	b := graph.New()
	n := b.KVAppend(b.In("k", 8*128), b.In("v", 8*128), 0)
	b.Out(b.Attend(b.In("q", 32*128), n, graph.Attrs{NHead: 32, NKVHead: 8, HeadDim: 128, Scale: 0.1}))
	req := func(rows, split int) Request {
		d := dev
		d.SplitRows = split
		return Request{Graph: b.G, Step: Step{Rows: rows, Page: 128, Keys: 4096, ActWindow: 32}, Device: d,
			History: History{Keys: Pool{ByDim: true}, Values: Pool{Half: true}}}
	}
	prof := r.Profile(DeviceGPU).on(dev)
	i := slices.IndexFunc(prof.Passes, func(p Pass) bool { return p.Name() == SplitRange{}.Name() })
	if i < 0 {
		t.Fatal("the card's profile runs no SplitRange")
	}
	prof.Passes = prof.Passes[:i+1]
	split := func(q Request) (parts int, running bool, partial int) {
		ks, err := r.formWith(q, prof, nil)
		if err != nil {
			t.Fatalf("%d rows: %v", q.Step.Rows, err)
		}
		for _, k := range ks {
			p := k.Positions
			if !slices.Contains(k.Passes, SplitRange{}.Name()) || p == nil {
				continue
			}
			switch {
			case p.Axis > 0:
				parts = max(parts, k.Space[p.Axis-1])
			case p.Loop >= 0:
				parts = max(parts, k.Space[len(k.Space)-1])
			}
			running = running || k.Running != nil
			for _, bf := range k.Bufs {
				if strings.HasSuffix(bf.Operand.Name, ".part") {
					partial = max(partial, bf.Extent)
				}
			}
		}
		return parts, running, partial
	}
	wide, wideRun, widePart := split(req(512, 0))
	band, bandRun, bandPart := split(req(512, raggedRows))
	two, _, _ := split(req(2, 0))
	t.Logf("512 rows: %d partitions (in order %v, partial %d); its band of two: %d (in order %v, partial %d); two rows: %d",
		wide, wideRun, widePart, band, bandRun, bandPart, two)
	if !wideRun {
		t.Fatalf("512 rows took %d partitions out of order: the band has nothing to change", wide)
	}
	if band != two || band < 2 || bandRun {
		t.Fatalf("the band of two rows took %d partitions (in order %v), two rows %d: a joint step of two sessions cannot fill the card", band, bandRun, two)
	}
	if bandPart > widePart {
		t.Fatalf("the band's partial is %d words, the capacity's %d: the band grew the card's scratch", bandPart, widePart)
	}
	_, codes, err := r.Form(req(512, 0))
	if err != nil {
		t.Fatal(err)
	}
	var upto, past int
	most := int64(0)
	for _, c := range codes {
		if c.Band.Upto == raggedRows {
			upto++
		}
		if c.Band.Past == raggedRows {
			past++
		}
		for _, bd := range c.Binds {
			if strings.HasSuffix(bd.Operand.Name, ".part") {
				most = max(most, bd.Bytes)
			}
		}
	}
	if upto == 0 || past == 0 {
		t.Fatalf("the request's codes hold %d codes at most two rows and %d past them: no band", upto, past)
	}
	if most > int64(4*widePart) {
		t.Fatalf("the request's codes bind a partial of %d bytes, the capacity's form %d", most, 4*widePart)
	}
}
