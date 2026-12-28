package engine

import (
	"slices"
	"testing"
)

// TestAReclaimedPageWaitsInTheStore is the store's half of a card's reclaim
// for room (nn.StoreHome): a page homed by several names is held once,
// answers to each, is counted in the store's bytes once, is handed only to
// its own namespace, and goes at a Trim below it.
func TestAReclaimedPageWaitsInTheStore(t *testing.T) {
	m := NewSharedStore()
	k, v := make([]float32, 64), make([]float32, 64)
	m.HomeKV(3, 0, []string{"a/whole", "a/chunk"}, k, v)
	m.HomeKV(7, 1, []string{"b/whole"}, k, v)
	if !m.HeldKV(3, 0, "a/chunk") || !m.HeldKV(3, 0, "a/whole") || m.HeldKV(3, 1, "a/whole") || m.HeldKV(7, 1, "a/whole") {
		t.Fatal("a homed page does not answer to exactly its names")
	}
	if got, want := m.Bytes(), uint64(2*4*(len(k)+len(v))); got != want {
		t.Fatalf("two homed pages count %d bytes, want %d", got, want)
	}
	m.HomeKV(3, 0, []string{"a/whole"}, k, v)
	if got, want := m.Bytes(), uint64(2*4*(len(k)+len(v))); got != want {
		t.Fatalf("a page homed again counts %d bytes, want %d", got, want)
	}
	got := m.takeHomed("a/")
	if len(got) != 1 || got[0].li != 3 || !slices.Equal(got[0].keys, []string{"a/whole", "a/chunk"}) {
		t.Fatalf("namespace a took %+v", got)
	}
	if m.HeldKV(3, 0, "a/whole") || !m.HeldKV(7, 1, "b/whole") {
		t.Fatal("taking a's pages moved b's or left a's")
	}
	m.Trim(0)
	if m.HeldKV(7, 1, "b/whole") || m.Bytes() != 0 {
		t.Fatalf("a Trim to 0 left %d bytes", m.Bytes())
	}
}
