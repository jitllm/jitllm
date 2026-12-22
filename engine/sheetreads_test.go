package engine

import (
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestASheetReadsItsBankAlone walks a block's expert banks one at a time --
// which is how a resident bank's upload assembles one (gpu.residentSheets) --
// and checks the Weight a card is handed reads each page once per bank at
// that bank's sheet, not the page whole.
//
// An expert page carries every bank's sheet for that expert, so over a
// staging too small to keep the page the whole-page hold read every page
// again for every bank: on Qwen4-35B-A3B over four V100s that was 38.73 GiB
// of the 58.08 GiB the cards copied out of the host's frames at placement.
// The violation arm is that whole-page hold.
func TestASheetReadsItsBankAlone(t *testing.T) {
	path, ok := existingModel(testmodels.Path("kimik3/Kimi-K3-0.40B.Q8_0.gguf"))
	if !ok {
		testmodels.Missing(t, "MODEL MISSING: kimik3/Kimi-K3-0.40B.Q8_0.gguf -- this gate proved nothing")
	}
	jlmPath := jlmOf(t, path)

	// read walks every bank of the first block whose experts are paged, each
	// bank over all its sheets, and reports the bytes the file served and the
	// sheets it handed back. whole takes the page rather than the sheet.
	read := func(whole bool) (served uint64, planes [][]byte, page, sheet uint64) {
		m, err := model.Open(jlmPath)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		c := m.Container
		li := -1
		for i := range m.Layers {
			if e := m.Layers[i].ExpBank().E; e != nil && c.ExpertPaged(e) {
				li = i
				break
			}
		}
		if li < 0 {
			t.Fatal("no block keeps its experts in expert pages: this gate proved nothing")
		}
		l := &m.Layers[li]
		banks := []model.Tensor{l.Gate, l.Up, l.Down}
		var es []*jlm.Entry
		for _, b := range banks {
			if b.E != nil && c.ExpertPaged(b.E) {
				es = append(es, b.E)
			}
		}
		if len(es) < 2 {
			t.Fatalf("block %d keeps %d bank(s) in expert pages; one bank a page cannot show a second read", li, len(es))
		}
		_, page = c.PageBounds(c.ExpertPage(es[0], 0))
		for _, r := range c.SheetRanges(es[0], 0, nil) {
			sheet += r.N
		}
		if sheet == 0 || sheet >= page {
			t.Fatalf("a bank's sheet is %d bytes of a %d-byte expert page: this gate proved nothing", sheet, page)
		}
		fr := testFrames(t, m)
		fr.SetBudget(page) // one page at a time, so each bank's walk meets it cold
		before := c.PagedBytes()
		for bi, b := range banks {
			if b.E == nil || !c.ExpertPaged(b.E) {
				continue
			}
			w := m.BankWeight(fr, b)
			if w.Packed == nil || w.Packed.Sheet == nil {
				t.Fatalf("bank %d hands no Sheet: this gate proved nothing", bi)
			}
			for x := range w.Packed.Sheets {
				if whole {
					p := c.ExpertPage(b.E, x)
					off, size := c.PageBounds(p)
					lease, err := fr.Hold(p, []jlm.Range{{Off: off, N: size}})
					if err != nil {
						t.Fatalf("bank %d sheet %d: %v", bi, x, err)
					}
					qs, d, sc := fr.Sheet(b.E, x)
					planes = append(planes, clone(qs), clone(d), clone(sc))
					lease.Release()
					continue
				}
				sp, release, err := w.Packed.Sheet(x)
				if err != nil {
					t.Fatalf("bank %d sheet %d: %v", bi, x, err)
				}
				planes = append(planes, clone(sp.QS), clone(sp.D), clone(sp.SC))
				release()
			}
		}
		return c.PagedBytes() - before, planes, page, sheet
	}
	narrow, sheetsNarrow, page, sheet := read(false)
	wide, sheetsWide, _, _ := read(true)

	// A narrower read is only a win if it still read what the device copies.
	if len(sheetsNarrow) != len(sheetsWide) {
		t.Fatalf("%d sheet planes against %d", len(sheetsNarrow), len(sheetsWide))
	}
	for i := range sheetsNarrow {
		if string(sheetsNarrow[i]) != string(sheetsWide[i]) {
			t.Fatalf("sheet plane %d differs between a sheet-wide and a page-wide hold", i)
		}
	}
	if narrow == 0 || wide == 0 {
		t.Fatalf("the walks read %d and %d bytes: nothing was read", narrow, wide)
	}
	t.Logf("a %d-byte expert page, a bank's sheet %d of it: the banks' walk read %d bytes holding each sheet, %d holding the page",
		page, sheet, narrow, wide)
	if narrow >= wide {
		t.Fatalf("holding each bank's sheet read %d bytes and holding the page whole %d; the sheet must read less",
			narrow, wide)
	}
}

func clone(b []byte) []byte { return append([]byte(nil), b...) }
