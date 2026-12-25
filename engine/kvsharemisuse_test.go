package engine

import "testing"

func TestSharedStoreReportsAReleaseItDoesNotHold(t *testing.T) {
	st := NewSharedStore()
	if err := st.Misuse(); err != nil {
		t.Fatalf("a fresh store reports %v", err)
	}
	st.release(make([]float32, 4))
	if st.Misuse() == nil {
		t.Fatal("a release of a page the store does not hold was not reported")
	}
}

func TestSharedStoreReportsAnUnpinItDoesNotHold(t *testing.T) {
	st := NewSharedStore()
	st.unpin(&sharedPage{})
	if st.Misuse() == nil {
		t.Fatal("an unpin of a page never pinned was not reported")
	}
}
