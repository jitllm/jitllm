package main

import (
	"fmt"
	"slices"
	"testing"
)

// TestDealSpreadsTheSlowTests holds deal to its contract: with times, no
// part holds much more than the longest test or an even share; without
// them, every test is dealt once.
//
// VIOLATION SIGNATURE: dealing round-robin with times put both slow tests in
// one part, "part 1 holds 2080 s".
func TestDealSpreadsTheSlowTests(t *testing.T) {
	var names []string
	times := map[string]float64{}
	for i := range 30 {
		n := fmt.Sprintf("Test%02d", i)
		names = append(names, n)
		times["/p "+n] = 10
	}
	// Both slow tests fall in one round-robin part.
	times["/p Test01"], times["/p Test04"] = 1000, 1000
	delete(times, "/p Test29")
	parts := deal(names, 3, "/p", times)
	secs := func(p []string) (s float64) {
		for _, n := range p {
			if x, ok := times["/p "+n]; ok {
				s += x
			} else {
				s += 10 + 2000.0/29
			}
		}
		return s
	}
	var all []string
	for i, p := range parts {
		all = append(all, p...)
		if s := secs(p); s > 1100 {
			t.Errorf("part %d holds %.0f s: %v", i, s, p)
		}
	}
	slices.Sort(all)
	if !slices.Equal(all, names) {
		t.Fatalf("dealt %v, want every test once", all)
	}
	parts = deal(names, 3, "/p", nil)
	all = slices.Concat(parts...)
	slices.Sort(all)
	if !slices.Equal(all, names) || len(parts[0]) != 10 {
		t.Fatalf("without times dealt %v", parts)
	}
}
