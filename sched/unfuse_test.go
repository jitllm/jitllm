package sched

import "testing"

func TestUnfuseWithoutFuseClosesNothing(t *testing.T) {
	p := Shared([]int{0, 1, 2})
	defer p.Close()
	if p.Unfuse() {
		t.Fatal("Unfuse reported a region closed that was never opened")
	}
}
