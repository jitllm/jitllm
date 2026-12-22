package gpu

import (
	"sync"
	"testing"
	"time"

	"github.com/jitllm/jitllm/backend"
)

// peerFake is a fake card that copies card to card.
type peerFake struct{ *fakeDev }

func (peerFake) CopyPeer(dst backend.Buf, dstOff int, from backend.Device, src backend.Buf, srcOff, n int) (bool, error) {
	return true, nil
}

func (peerFake) PeerAccess(backend.Device) bool { return true }

// peerCards is n fake cards of one tier, each card's link to another
// stated faster than the host's.
func peerCards(n int) []*devTier {
	cfg := &Config{
		links: newLinkTable(func(from, to int) float64 {
			if from == FromHost {
				return 1e9
			}
			return 1e12
		}),
		cards: &cardList{},
	}
	var ds []*devTier
	for i := range n {
		sh := &devShared{Config: cfg, dev: peerFake{&fakeDev{}}, ord: i}
		cfg.cards.devs = append(cfg.cards.devs, sh)
		ds = append(ds, newDevice(sh))
	}
	return ds
}

// TestABusyHolderIsPassedOverAtOnce: a card missing a page another card
// holds takes it from that card only while the holder's lock is free, and
// passes a holder whose lock is held over at once (Stats.PeerBusy), without
// asking it for the page: the lock is held across a step on that card, and
// that step may be asking for this card's. Two cards each holding their own
// lock and missing on the other's pages, as two steps of a pipelined prompt
// do, both go to the host at once.
//
// A peer read cannot race the holder's eviction: the holder's slots change
// hands (expSpace.take, drop) and its blocks go only under its lock, which
// the read holds from the check to the copy (fastestHolder's return), and
// the copy waits for the holder's queued work (backend.PeerCopier).
//
// VIOLATION SIGNATURE. A holder waited for (the bounded wait this replaced,
// 40 sleeps of 50 us) reads TPeerLock of 2 ms and more a busy holder, every
// miss of the mutual arm too; a busy holder asked for the page reads asked
// set; a free holder passed over reads nil from the free arm.
func TestABusyHolderIsPassedOverAtOnce(t *testing.T) {
	const asks = 100
	// A TryLock takes nanoseconds; a wait of any length for a holder's lock
	// is a millisecond or more a ask (time.Sleep's granularity), 100 ms over
	// the asks.
	const bound = 20 * time.Millisecond
	t.Run("busy", func(t *testing.T) {
		ds := peerCards(2)
		a, b := ds[0], ds[1]
		b.mu.Lock()
		asked := false
		for range asks {
			if p := a.fastestHolder(func(*devShared) bool { asked = true; return true }); p != nil {
				t.Fatalf("a holder whose lock is held came back as the page's source")
			}
		}
		b.mu.Unlock()
		if asked || a.PeerBusy != asks || a.TPeerLock > bound {
			t.Fatalf("over %d misses on a busy holder: asked %v, %d passed over, %v asking for its lock (bound %v)",
				asks, asked, a.PeerBusy, a.TPeerLock, bound)
		}
	})
	t.Run("free", func(t *testing.T) {
		ds := peerCards(2)
		a, b := ds[0], ds[1]
		p := a.fastestHolder(func(p *devShared) bool { return p == b.devShared })
		if p != b.devShared {
			t.Fatalf("a free holder of the page was passed over: %v", p)
		}
		if b.mu.TryLock() {
			t.Fatal("the holder came back without its lock held for the copy")
		}
		p.mu.Unlock()
		if a.PeerBusy != 0 {
			t.Fatalf("a free holder counted busy %d time(s)", a.PeerBusy)
		}
		if p := a.fastestHolder(func(*devShared) bool { return false }); p != nil || !b.mu.TryLock() {
			t.Fatal("a free card not holding the page came back, or kept its lock")
		}
		b.mu.Unlock()
	})
	t.Run("mutual", func(t *testing.T) {
		ds := peerCards(2)
		var wg, start, asked sync.WaitGroup
		start.Add(len(ds))
		asked.Add(len(ds))
		for _, d := range ds {
			wg.Add(1)
			go func() {
				defer wg.Done()
				d.mu.Lock()
				defer d.mu.Unlock()
				start.Done()
				start.Wait()
				defer asked.Wait()
				defer asked.Done()
				for range asks {
					if p := d.fastestHolder(func(*devShared) bool { return true }); p != nil {
						p.mu.Unlock()
						t.Errorf("card %d took the other card's lock while that card held it", d.ord)
					}
				}
			}()
		}
		wg.Wait()
		for _, d := range ds {
			if d.PeerBusy != asks || d.TPeerLock > bound {
				t.Fatalf("card %d, each card holding its own lock and missing on the other's pages: %d of %d passed over, %v asking (bound %v)",
					d.ord, d.PeerBusy, asks, d.TPeerLock, bound)
			}
		}
	})
}
