package engine

import (
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestTheLastInstanceGivesTheCardBack closes the one instance of a model on a
// card whose prefix the card names for the store its sessions share, and
// requires the card to hold nothing of the model afterwards -- its blocks,
// head, scratch and pool gone, by the backend's own count -- with the named
// pages handed to the store as they went (GPU.CloseModel): a second
// instance of the model restores the prefix from the store, uploading it to
// the card, and continues as a cold run does.
//
// VIOLATION SIGNATURE: a last release that keeps the model for its named
// pages leaves the whole model on the card after Close ("N bytes left on
// cuda:0"), and a release that drops them without homing restores nothing.
func TestTheLastInstanceGivesTheCardBack(t *testing.T) {
	dev := stepDevices()[0]
	g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, dev, err)
	}
	defer g.Close()
	m, err := model.Open(jlmOf(t, testmodels.Path("tinyllama-1.1b-q3_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	const page = 256
	prompt := make([]int32, 0, 2*page+3)
	for j := 0; j < 2*page; j++ {
		prompt = append(prompt, int32((300+j*7)%m.Cfg.NVocab))
	}
	prompt = append(prompt, 11, 23, 41)
	store := NewSharedStore()
	open := func(share bool) *Instance {
		t.Helper()
		s, err := NewInstance(m, 4*page)
		if err != nil {
			t.Fatal(err)
		}
		if err := s.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		if n := s.GPULayers(); n != m.Cfg.NLayer {
			t.Fatalf("%s took %d of %d blocks: %s", dev, n, m.Cfg.NLayer, g.Err())
		}
		if share {
			mustKey(t, s, "last-instance")
			if err := s.ShareKV(store); err != nil {
				t.Fatal(err)
			}
		}
		return s
	}
	cold := open(false)
	want, err := cold.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	want = append([]float32(nil), want...)
	cold.Close()

	a := open(true)
	if _, err := a.PrefillCached(prompt); err != nil {
		t.Fatal(err)
	}
	was := g.Stats()
	homed := was.KVPagesHomed + was.KVPagesHomeHeld
	a.Close()
	st := g.Stats()
	t.Logf("closed: %d named pages homed, the store holds %d bytes; the card %d bytes by the backend's count, %d charged",
		st.KVPagesHomed+st.KVPagesHomeHeld-homed, store.Bytes(), st.Allocated, st.BudgetUsed)
	if st.Allocated != 0 || st.HeadBytes != 0 || st.KVPoolBytes != 0 {
		t.Fatalf("%d bytes left on %s after the model's last instance closed (head %d, KV pool %d)",
			st.Allocated, dev, st.HeadBytes, st.KVPoolBytes)
	}
	if st.KVPagesHomed+st.KVPagesHomeHeld == homed {
		t.Fatal("the last release homed no named page: the gate cannot see the prefix go home")
	}

	b := open(true)
	defer b.Close()
	up := g.Stats().KVPagesUploaded
	got, err := b.PrefillCached(prompt)
	if err != nil {
		t.Fatal(err)
	}
	if b.KVRestored() == 0 || g.Stats().KVPagesUploaded == up {
		t.Fatalf("the next instance restored %d positions and uploaded %d pages: the prefix did not survive the close",
			b.KVRestored(), g.Stats().KVPagesUploaded-up)
	}
	if e, ok := coherentWithTheHost(want, got); !ok {
		t.Fatalf("restored from the store, the logits sit at NMSE %.3e from a cold run's", e)
	}
	t.Logf("the next instance restored %d positions, %d pages uploaded", b.KVRestored(), g.Stats().KVPagesUploaded-up)
}

// TestAPageTheHostHoldsGoesHomeUnread runs an instance whose prefix the
// card names with its last block on the CPU, moves that block onto the card
// after the prompt and back home again, and requires the card to hand the
// block's named pages home without reading them back (nn.HomeHolder): the
// history came home with the block, and the host's copy becomes the
// store's. A second instance restores the prefix from the store and
// continues as a cold run does.
//
// VIOLATION SIGNATURE: a release that reads back what the host holds hands
// no page home unread ("no named page went home unread"); one that skips the
// read and does not hand the page home restores nothing.
func TestAPageTheHostHoldsGoesHomeUnread(t *testing.T) {
	dev := stepDevices()[0]
	g, err := openGPU(t, gpu.WithDevices(dev), gpu.WithDeviceTune(gpu.TuneOff))
	if err != nil || g == nil {
		noDevice(t, dev, err)
	}
	defer g.Close()
	m, err := model.Open(jlmOf(t, testmodels.Path("tinyllama-1.1b-q3_K_M.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	const page = 256
	prompt := make([]int32, 0, 2*page+3)
	for j := 0; j < 2*page; j++ {
		prompt = append(prompt, int32((300+j*7)%m.Cfg.NVocab))
	}
	prompt = append(prompt, 11, 23, 41)
	store := NewSharedStore()
	nl, last := m.Cfg.NLayer, m.Cfg.NLayer-1
	open := func(share bool) *Instance {
		t.Helper()
		s, err := NewInstance(m, 4*page)
		if err != nil {
			t.Fatal(err)
		}
		if err := s.SetDevice(g); err != nil {
			t.Fatal(err)
		}
		if n := s.GPULayers(); n != nl {
			t.Fatalf("%s took %d of %d blocks: %s", dev, n, nl, g.Err())
		}
		if share {
			mustKey(t, s, "held-home")
			if err := s.ShareKV(store); err != nil {
				t.Fatal(err)
			}
		}
		return s
	}
	cold := open(false)
	want, err := cold.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	want = append([]float32(nil), want...)
	cold.Close()

	a := open(true)
	seam := func(n int) {
		t.Helper()
		if got := a.SetGPULayers(n); got != n {
			t.Fatalf("asked for %d blocks on %s, got %d: %s", n, dev, got, g.Err())
		}
	}
	seam(last)
	if _, err := a.PrefillCached(prompt); err != nil {
		t.Fatal(err)
	}
	seam(nl)
	if pg := &a.kv.layers[last]; pg.p > 0 {
		for n := 0; (n+1)*pg.p <= a.pos; n++ {
			t.Logf("block %d page %d on %s: resident %v, shared %v, the home holds it %v", last, n, dev,
				pg.resident(n), pg.isShared(n), a.holdsKV(last, n, a.kv.pageKey(last, n)))
		}
	}
	was := g.Stats()
	seam(last)
	st := g.Stats()
	read, held := st.KVPagesHomed-was.KVPagesHomed, st.KVPagesHomeHeld-was.KVPagesHomeHeld
	t.Logf("block %d home again: %d named pages handed home unread, %d read back", last, held, read)
	if held == 0 {
		t.Fatal("no named page went home unread: the gate cannot see the host's copy taken")
	}
	a.Close()

	b := open(true)
	defer b.Close()
	got, err := b.PrefillCached(prompt)
	if err != nil {
		t.Fatal(err)
	}
	if b.KVRestored() == 0 {
		t.Fatal("the next instance restored nothing: the pages handed home unread reached no store")
	}
	if e, ok := coherentWithTheHost(want, got); !ok {
		t.Fatalf("restored from the store, the logits sit at NMSE %.3e from a cold run's", e)
	}
	t.Logf("the next instance restored %d positions", b.KVRestored())
}
