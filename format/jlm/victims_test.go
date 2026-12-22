package jlm

import (
	"encoding/binary"
	"fmt"
	"math/rand/v2"
	"path/filepath"
	"testing"
)

// victimMoE writes a mixture of nLayer blocks, each a small attention tensor
// and two banks of nExp experts: nLayer block pages and 2*nLayer*nExp...
// expert pages, one per (block, expert).
func victimMoE(t *testing.T, nLayer, nExp int) string {
	const k, rows = 256, 16
	rng := rand.New(rand.NewPCG(3, 5))
	quant := func(n, block int) []byte {
		b := make([]byte, n*k/32*block)
		for i := 0; i < len(b); i += block {
			binary.LittleEndian.PutUint16(b[i:], 0x3000+uint16(rng.IntN(0x800)))
		}
		return b
	}
	var ts []Tensor
	add := func(role Role, block int32, dims []uint64, b []byte) {
		e := Tensor{Role: role, Block: block, Index: -1, Type: TypeQ4, NDim: uint8(len(dims)), Data: b, Name: role.String()}
		copy(e.Dims[:], dims)
		ts = append(ts, e)
	}
	add(RoleTokenEmbd, DenseBlock, []uint64{k, 8}, quant(8, 18))
	for b := int32(0); b < int32(nLayer); b++ {
		add(RoleAttnQ, b, []uint64{k, k}, quant(k, 18))
		for _, role := range []Role{RoleExpGateBank, RoleExpDownBank} {
			add(role, b, []uint64{k, rows, uint64(nExp)}, quant(rows*nExp, 18))
		}
	}
	src := &Source{
		Config: &Config{NLayer: uint32(nLayer), NEmbd: k, NHead: 1, NKVHead: 1,
			HeadDim: k, NRot: k, NFFN: k, NVocab: 8, NCtx: 128, RMSEps: 1e-5, RopeBase: 10000,
			EmbdScale: 1, AttnFactor: 1, NExpert: uint32(nExp), NExpertUsed: 8},
		Vocab: &Vocab{Kind: VocabBPE, Tokens: []string{"a", "b", "c", "d", "e", "f", "g", "h"},
			Kinds: make([]TokenKind, 8), BOS: -1, EOS: -1, Unk: -1, Pad: -1, Sep: -1, Mask: -1},
		Tensors: ts,
	}
	dst := filepath.Join(t.TempDir(), "m.jlm")
	if _, err := Write(dst, src, Fingerprint{Host: "t"}); err != nil {
		t.Fatal(err)
	}
	return dst
}

// scanVictim is the expert victim by reading every page, the order
// EvictsBefore states: what vict.first is held to. Callers hold f.mu.
func scanVictim(f *Frames) int {
	victim := -1
	var best Evictable
	for i := f.nBlockPages(); i < len(f.pages); i++ {
		if !f.retains(i) || f.pinned(i) {
			continue
		}
		c := Evictable{Expert: true, Used: f.used[i], ID: i}
		if victim < 0 || EvictsBefore(c, best) {
			victim, best = i, c
		}
	}
	return victim
}

// TestAFaultReadsItsVictimsNotTheFile: a paged mixture's expert faults take
// the victim EvictsBefore names -- checked against a scan of every page
// before each read, with pages held across reads and through a page cache
// -- and a fault's victim search reads a few pages however many the file
// has. Through a page cache, the cache's coldest is held to a scan of every
// page it holds at every step, with expert heat rising and halved, and the
// cache scans its experts once per halving and once per coldK it lets go.
// The violations, a scan of every page per fault or per coldest, read the
// file's pages (2k and 12k here) on every one.
func TestAFaultReadsItsVictimsNotTheFile(t *testing.T) {
	for _, nExp := range []int{32, 256} {
		for _, cached := range []bool{false, true} {
			t.Run(fmt.Sprintf("experts%d/cache%v", nExp, cached), func(t *testing.T) {
				const nl = 48
				c, err := Open(victimMoE(t, nl, nExp))
				if err != nil {
					t.Fatal(err)
				}
				defer c.Close()
				e0 := c.FirstExpertPage(0)
				nexp := c.NPages() - e0
				probe, err := NewFrames(c)
				if err != nil {
					t.Fatal(err)
				}
				if err := probe.EnsurePage(e0); err != nil {
					t.Fatal(err)
				}
				pg := uint64(len(probe.Page(e0)))
				probe.Close()
				budget := uint64(nl)*(64<<10) + pg*uint64(nexp)/4
				var f *Frames
				var pc *PageCache
				if cached {
					pc = NewPageCache(pg * uint64(nexp) / 4)
					defer pc.Close()
					pc.SetCeiling(1<<40, 0)
					cv, err := pc.Frames(c, func(o ...FramesOption) (*Frames, error) { return NewFrames(c, o...) })
					if err != nil {
						t.Fatal(err)
					}
					if f, err = cv.View(budget); err != nil {
						t.Fatal(err)
					}
					defer f.Release()
				} else {
					if f, err = NewFrames(c); err != nil {
						t.Fatal(err)
					}
					defer f.Close()
					f.SetBudget(budget)
				}
				rng := rand.New(rand.NewPCG(1, 2))
				var held []Lease
				checked, cold, halves := 0, 0, 0
				for tok := range 48 {
					if pc != nil && tok%8 == 7 {
						pc.Halve()
						halves++
					}
					for li := range nl {
						for range 8 {
							p := e0 + li*(nexp/nl) + rng.IntN(nexp/nl)
							f.mu.Lock()
							want, got := scanVictim(f), f.vict.first(f)
							f.mu.Unlock()
							if got != want {
								t.Fatalf("token %d: the victims name page %d, the scan %d", tok, got, want)
							}
							if pc != nil {
								f.UseExpertN(p, uint32(1+rng.IntN(3)))
								pc.mu.Lock()
								wk, wi, _, wok := scanColdest(pc)
								gk, gi, _, gok := pc.coldest(nil, -1)
								pc.mu.Unlock()
								if wok != gok || wk != gk || wi != gi {
									t.Fatalf("token %d: the cache's coldest is page %d (%v), the scan's %d (%v)", tok, gi, gok, wi, wok)
								}
								if wok && wi >= e0 {
									cold++
								}
							}
							if want >= 0 {
								checked++
							}
							if rng.IntN(16) == 0 {
								l, err := f.Hold(p, nil)
								if err != nil {
									t.Fatal(err)
								}
								held = append(held, l)
							} else if err := f.EnsurePage(p); err != nil {
								t.Fatal(err)
							}
							if len(held) > 6 {
								held[0].Release()
								held = held[1:]
							}
						}
					}
				}
				for i := range held {
					held[i].Release()
				}
				_, out := f.Faults()
				if checked == 0 || out == 0 {
					t.Fatalf("%d victims checked over %d evictions: the budget never pressed", checked, out)
				}
				per := f.Visited() / out
				if per > int64(nl)+64 {
					t.Fatalf("%d evictions read %d pages each of %d", out, per, c.NPages())
				}
				if pc != nil {
					st := pc.Stats()
					if cold == 0 {
						t.Fatal("the cache never held an expert page to let go: its coldest was never checked")
					}
					// A scan for each halving, and one each coldK the cache lets go.
					if most := int64(halves) + st.Evicted/coldK*2 + 4; st.ColdScans > most {
						t.Fatalf("the cache scanned every expert page %d times over %d choices, %d evictions and %d halvings", st.ColdScans, cold, st.Evicted, halves)
					}
					pc.mu.Lock()
					widest := pc.cold.widest
					pc.mu.Unlock()
					if widest > 2*coldK+1 {
						t.Fatalf("a choice read %d pages of the cold set, past %d", widest, 2*coldK+1)
					}
					t.Logf("the cache's coldest held to the scan %d times; %d scans over %d evictions; a choice read at most %d", cold, st.ColdScans, st.Evicted, widest)
				}
				t.Logf("%d pages: %d evictions read %d pages each, %d victims held to the scan", c.NPages(), out, per, checked)
			})
		}
	}
}

// scanColdest is the cache's coldest by reading every page it holds, the
// order coldest states: what coldSet is held to. Callers hold c.mu.
func scanColdest(c *PageCache) (k *frameCore, i int, heat uint64, ok bool) {
	var best Evictable
	for _, o := range c.cores {
		for p, in := range o.inCache {
			if !in || o.cLeaving[p] {
				continue
			}
			h := o.heatOf(p)
			e := Evictable{Expert: o.class[p] == classExpert, ID: p}
			if e.Expert {
				e.Used = o.cUsed[p]
			} else {
				e.Far = int(o.cUsed[p])
			}
			if !ok || h < heat || h == heat && EvictsBefore(e, best) {
				k, i, heat, best, ok = o, p, h, e, true
			}
		}
	}
	return k, i, heat, ok
}
